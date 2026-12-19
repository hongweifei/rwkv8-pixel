"""两阶段生成：从描述词到细网格成图。

阶段一在粗网格上生成整图；阶段二以粗图为条件逐块细化。块与块互相独立，可以汇成
一批一次生成。按两个偏移起点各拼一张、在 RGB 空间取平均，可以磨平接缝。
设备与精度沿用 device 模块的选择，CUDA、ROCm、XPU、MPS 与 CPU 走同一条路径。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .device import describe_device, resolve_device
from .metrics import to_rgb
from .palette import PaletteMapper
from .runs import decode_rows, parse_rows
from .sample import (
    Condition,
    build_prefix,
    build_prefix_stage_two,
    grid_to_rgba,
    sample_codes,
)
from .sampling import encode_prompt, load_model, pick_tier
from .tiers import TIERS
from .twostage import (
    StageTwoSample,
    assemble,
    block_origins,
    coarse_region,
    encode_grid,
    strip_origins,
    strip_region,
)
from .visual import grid_image


def decode_grid(sequence, layout, height: int, width: int) -> np.ndarray:
    """把一条图像段的 token 序列解成 height×width 的网格。"""
    parsed = parse_rows(sequence, layout.n_color, layout.max_run, layout.width_start)
    grid = decode_rows(parsed[:height], width)
    if grid.shape != (height, width):
        grid = np.pad(
            grid, ((0, height - grid.shape[0]), (0, width - grid.shape[1])), mode="constant"
        )
    return grid


def refine(
    model,
    layout,
    device,
    mapper,
    palette,
    tiers,
    conditions,
    coarses,
    margin: int,
    overlap: bool,
    seed: int = 0,
    temperature: float = 0.9,
    top_k: int = 64,
    chunk: int = 64,
    unit: str = "block",
) -> list[np.ndarray]:
    """把一批图的全部目标汇成一次生成，按起点各拼一张后取平均。

    ``unit`` 为 ``"block"`` 时目标是逐块做重叠平均；为 ``"strip"`` 时目标是整行条带，
    条带之间互相独立、不重叠加权。
    """
    origins = [(0, 0)]
    if overlap and unit == "block":
        origins.append((tiers[0].block // 2, tiers[0].block // 2))

    rendered: list[list[np.ndarray]] = []
    for origin in origins:
        blocks: list[tuple[int, StageTwoSample]] = []
        for position, tier in enumerate(tiers):
            if unit == "strip":
                slots = [(0, left) for left in strip_origins(tier.width, tier.block)]
            else:
                slots = block_origins(tier.height, tier.width, tier.block, origin)
            for top, left in slots:
                if unit == "strip":
                    region = strip_region(
                        coarses[position], left, tier.block, tier.ratio, margin
                    )
                else:
                    region = coarse_region(
                        coarses[position], top, left, tier.block, tier.ratio, margin
                    )
                blocks.append(
                    (
                        position,
                        StageTwoSample(
                            coarse=region,
                            fine=np.zeros((0, 0), dtype=np.int64),
                            origin=(top, left),
                        ),
                    )
                )

        finished: list[StageTwoSample] = []
        for offset in range(0, len(blocks), chunk):
            piece_list = blocks[offset : offset + chunk]
            prefixes, sizes = [], []
            for position, item in piece_list:
                tier = tiers[position]
                prefixes.append(
                    build_prefix_stage_two(
                        layout, conditions[position], encode_grid(layout, item.coarse)
                    )
                )
                if unit == "strip":
                    sizes.append(
                        (tier.height, min(tier.block, tier.width - item.origin[1]))
                    )
                else:
                    sizes.append(
                        (
                            min(tier.block, tier.height - item.origin[0]),
                            min(tier.block, tier.width - item.origin[1]),
                        )
                    )
            width = max(len(item) for item in prefixes)
            batch = torch.full((len(prefixes), width), layout.pad, dtype=torch.long)
            for row, item in enumerate(prefixes):
                batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))
            produced = sample_codes(
                model,
                batch.to(device),
                device,
                temperature=temperature,
                top_k=top_k,
                max_tokens=6 * max(rows * cols for rows, cols in sizes),
                use_amp=True,
                generator=torch.Generator().manual_seed(seed),
                height=[rows for rows, _ in sizes],
                width=[cols for _, cols in sizes],
            )
            for (_, item), piece, (rows, cols) in zip(piece_list, produced, sizes, strict=True):
                finished.append(
                    StageTwoSample(
                        coarse=item.coarse,
                        fine=decode_grid(piece, layout, rows, cols),
                        origin=item.origin,
                    )
                )

        images = []
        cursor = 0
        for position, tier in enumerate(tiers):
            if unit == "strip":
                count = len(strip_origins(tier.width, tier.block))
            else:
                count = len(block_origins(tier.height, tier.width, tier.block, origin))
            images.append(assemble(tier.height, tier.width, finished[cursor : cursor + count]))
            cursor += count
        rendered.append(images)

    if len(rendered) == 1:
        return rendered[0]

    blended: list[np.ndarray] = []
    for first, second in zip(rendered[0], rendered[1], strict=True):
        left = to_rgb(first, palette)
        right = to_rgb(second, palette)
        average = ((left + right) / 2.0).round().clip(0, 255).astype(np.uint8)
        codes = mapper(average.reshape(-1, 3)).reshape(average.shape[:2]) + 1
        codes[first == 0] = 0
        blended.append(codes.astype(np.int64))
    return blended


def generate(
    stage1_model,
    stage2_model,
    layout,
    device,
    mapper,
    palette,
    conditions: list[Condition],
    tiers,
    margin: int,
    seed: int = 0,
    temperature: float = 0.9,
    top_k: int = 64,
    overlap: bool = False,
    unit: str = "block",
) -> list[np.ndarray]:
    """从条件生成细网格成图：先出粗图，再逐块细化并拼回整图。"""
    prefixes = [build_prefix(layout, condition) for condition in conditions]
    width = max(len(item) for item in prefixes)
    batch = torch.full((len(prefixes), width), layout.pad, dtype=torch.long)
    for row, item in enumerate(prefixes):
        batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))
    sequences = sample_codes(
        stage1_model,
        batch.to(device),
        device,
        temperature=temperature,
        top_k=top_k,
        max_tokens=4 * max(tier.coarse_height * tier.coarse_width for tier in tiers),
        use_amp=True,
        generator=torch.Generator().manual_seed(seed),
        height=[tier.coarse_height for tier in tiers],
        width=[tier.coarse_width for tier in tiers],
    )
    coarses = [
        decode_grid(piece, layout, tier.coarse_height, tier.coarse_width)
        for piece, tier in zip(sequences, tiers, strict=True)
    ]
    return refine(
        stage2_model,
        layout,
        device,
        mapper,
        palette,
        tiers,
        conditions,
        coarses,
        margin,
        overlap,
        seed=seed,
        temperature=temperature,
        top_k=top_k,
        unit=unit,
    )


def load_bundle(data_root: Path, meta: dict):
    """读词表、调色板与映射器，返回三者与边距。"""
    vocab = json.loads((data_root / "vocab.json").read_text(encoding="utf-8"))
    palette = np.load(data_root / "palette.npy").astype(np.uint8)
    mapper = PaletteMapper(palette, meta["n_exact"], meta["uniform_bits"])
    margin = int(meta.get("stage_two_margin", 0))
    return vocab, palette, mapper, margin


def run_imagine(
    config: dict,
    stage1_checkpoint: Path,
    stage2_checkpoint: Path,
    prompt: str,
    num: int = 4,
    length: int = 256,
    aspect: str = "3:4",
    temperature: float = 0.9,
    top_k: int = 64,
    seed: int = 0,
    overlap: bool = False,
    output: Path = Path("out/imagine.png"),
) -> None:
    """按描述跑完整的两阶段管线并写出拼图。"""
    device = resolve_device(config.get("device", "auto"))
    data_root = Path(config["data"])
    stage1_model, layout, meta, _ = load_model(stage1_checkpoint, device)
    stage2_model, _, _, _ = load_model(stage2_checkpoint, device)
    vocab, palette, mapper, margin = load_bundle(data_root, meta)
    unit = str(meta.get("stage_two_unit", "block"))
    tier = TIERS[pick_tier(length, aspect)]
    words = encode_prompt(prompt, vocab, meta["max_tags"])
    conditions = [Condition(words=words, tier=tier.index) for _ in range(num)]
    tiers = [tier] * num
    print(
        f"设备: {describe_device(device)}，{num} 张，档位 {length} {aspect}"
        f"（粗 {tier.coarse_height}×{tier.coarse_width}，细 {tier.height}×{tier.width}），"
        f"边距 {margin}，重叠平均 {'开' if overlap else '关'}"
    )
    images = generate(
        stage1_model,
        stage2_model,
        layout,
        device,
        mapper,
        palette,
        conditions,
        tiers,
        margin,
        seed=seed,
        temperature=temperature,
        top_k=top_k,
        overlap=overlap,
        unit=unit,
    )
    rendered = []
    for grid in images:
        scale = max(1, 192 // min(grid.shape))
        rendered.append(grid_to_rgba(grid, palette, scale=scale))
    grid_image(rendered, output, columns=min(4, num))
    print(f"已写出 {output}")
