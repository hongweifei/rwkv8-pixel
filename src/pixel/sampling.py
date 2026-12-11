"""采样：从描述生成像素画，以及把数据集的游程编码解回像素图做对照。

生成按档位进行。每个档位由分辨率与宽高比共同决定，尺寸写在条件段的档位标记里。
阶段一只生成粗网格整图；阶段二以粗图为条件细化细块，两者共用这里的原语。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .data.dataset import build_layout
from .data.prepare import tokenize
from .device import describe_device, resolve_device
from .rwkv8 import ModelConfig, PixelLM
from .sample import Condition, build_prefix, grid_to_rgba, sample_codes, sequence_to_grid
from .tiers import TIERS
from .tokens import TokenLayout
from .visual import grid_image


def load_model(
    checkpoint: Path, device: torch.device
) -> tuple[PixelLM, TokenLayout, dict, list[int]]:
    """从检查点恢复模型、布局、数据元信息与验证集划分。"""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    arch, meta = state["arch"], state["meta"]
    layout = build_layout(meta)
    model = PixelLM(
        ModelConfig(
            layout=layout,
            d_model=arch["d_model"],
            n_layer=arch["n_layer"],
            n_head=arch["n_head"],
            ffn_ratio=arch["ffn_ratio"],
            deepembed=arch["deepembed"],
            head_dim=arch["head_dim"],
            chunk=arch["chunk"],
            grad_checkpoint=False,
            rosa=arch["rosa"],
            length_weight=arch.get("length_weight", 0.3),
        )
    )
    model.load_state_dict(state["model"])
    model.to(device).eval()
    val_indices = state.get("val_indices")
    if not val_indices:
        raise SystemExit(f"{checkpoint} 里没有验证集划分，无法只取未见过的样本")
    return model, layout, meta, val_indices


def encode_prompt(prompt: str, vocab: list[str], max_tags: int) -> list[int]:
    """描述按词表切词，未登录词丢弃。"""
    index = {word: position for position, word in enumerate(vocab)}
    words = [index[word] for word in tokenize(prompt) if word in index]
    if not words:
        raise SystemExit(f"描述里没有一个词在词表中：{prompt}")
    return words[:max_tags]


def pick_tier(length: int, aspect: str) -> int:
    """按目标边长与宽高比取档位下标。"""
    for tier in TIERS:
        if max(tier.height, tier.width) == length and tier.aspect == aspect:
            return tier.index
    options = sorted({f"{max(tier.height, tier.width)} {tier.aspect}" for tier in TIERS})
    raise SystemExit(f"没有 {length} {aspect} 这一档，可选：{'、'.join(options)}")


def run_sample(
    config: dict,
    checkpoint: Path,
    prompt: str,
    num: int = 8,
    temperature: float = 0.9,
    top_k: int = 64,
    seed: int = 0,
    output: Path = Path("out/sample.png"),
    length: int = 256,
    aspect: str = "1:1",
    stage: int = 1,
) -> None:
    """按描述生成像素画。

    阶段一生成整张粗网格图；阶段二需要粗图条件，由调用方通过 ``coarse`` 提供，
    因此这里只处理阶段一。
    """
    if stage != 1:
        raise SystemExit("按描述生成目前只覆盖阶段一；阶段二需要粗图条件")
    device = resolve_device(config.get("device", "auto"))
    data_root = Path(config["data"])
    model, layout, meta, _ = load_model(checkpoint, device)
    vocab = json.loads((data_root / "vocab.json").read_text(encoding="utf-8"))
    palette = np.load(data_root / "palette.npy")

    tier = TIERS[pick_tier(length, aspect)]
    words = encode_prompt(prompt, vocab, meta["max_tags"])
    prefix = build_prefix(layout, Condition(words=words, tier=tier.index))
    batch = torch.from_numpy(np.repeat(prefix[None, :], num, axis=0)).to(device)

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    print(
        f"设备: {describe_device(device)}，{num} 张，"
        f"档位 {length} {aspect}（粗网格 {tier.coarse_height}×{tier.coarse_width}），"
        f"温度 {temperature}，top-k {top_k}"
    )
    sequences = sample_codes(
        model,
        batch,
        device,
        temperature=temperature,
        top_k=top_k,
        max_tokens=tier.coarse_height * tier.coarse_width * 4,
        use_amp=bool(config.get("bf16", True)),
        generator=generator,
        height=[tier.coarse_height] * num,
        width=[tier.coarse_width] * num,
    )

    height, width = tier.coarse_height, tier.coarse_width
    images = []
    for sequence in sequences:
        codes, rows = sequence_to_grid(sequence, layout, height, width)
        scale = max(1, 192 // min(height, width))
        images.append(grid_to_rgba(codes, palette, scale=scale))
        print(f"  完成 {rows}/{height} 行")
    grid_image(images, output, columns=min(4, num))
    print(f"已写出 {output}")


def run_reconstruct(
    config: dict, count: int = 8, seed: int = 0, output: Path = Path("out/reconstruct.png")
) -> None:
    """把数据集的游程编码解回像素图，检验编码是否无损。"""
    from .data.dataset import TokenDataset
    from .runs import encode_image

    data_root = Path(config["data"])
    dataset = TokenDataset(data_root, stage=1)
    layout = dataset.layout
    palette = np.load(data_root / "palette.npy")

    picks = np.random.default_rng(seed).choice(len(dataset), size=count, replace=False)
    images = []
    for index in picks:
        sequence = dataset.sequence(int(index))
        tier = TIERS[int(sequence[1]) - layout.grid_start]
        height, width = tier.coarse_height, tier.coarse_width
        codes, rows = sequence_to_grid(sequence, layout, height, width)

        start = int(np.flatnonzero(sequence == layout.img_start)[-1])
        stop = int(np.flatnonzero(sequence == layout.img_end)[-1])
        stream = [
            token
            for token in sequence[start + 1 : stop]
            if token < layout.width_start + layout.max_run
        ]
        reencoded: list[int] = []
        for line in encode_image(codes, layout.n_color, layout.max_run, layout.width_start):
            reencoded.extend(line)
            reencoded.append(layout.row_end)
        same = reencoded == stream
        rebuilt = grid_to_rgba(codes, palette, scale=max(1, 192 // min(height, width)))
        images.append(rebuilt)
        opaque = int((codes > 0).sum())
        print(
            f"样本 {int(index)}: 档位 {tier.index}，{rows} 行，"
            f"不透明像素 {opaque}，重编码一致={same}"
        )

    grid_image(images, output, columns=min(4, count))
    print(f"已写出 {output}")
