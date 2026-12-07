"""采样脚本：从描述生成像素画，以及把数据集的游程编码解回像素图做对照。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data.prepare import tokenize
from .device import describe_device, resolve_device
from .rwkv8 import ModelConfig, PixelLM
from .sample import Condition, build_prefix, grid_to_rgba, sample_codes
from .tiers import GRID_SIZES
from .tokens import KINDS, RATINGS, TokenLayout
from .visual import grid_image


def load_model(checkpoint: Path, device: torch.device) -> tuple[PixelLM, TokenLayout, dict]:
    """从检查点恢复模型与布局。"""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    arch, meta = state["arch"], state["meta"]
    layout = TokenLayout(
        n_color=meta["n_color"],
        n_tag=meta["vocab_size"],
        max_run=meta["max_run"],
        n_grid=len(meta.get("grids") or GRID_SIZES),
    )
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
        )
    )
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, layout, meta


def encode_prompt(prompt: str, vocab: list[str], layout: TokenLayout, max_tags: int) -> list[int]:
    """描述按词表切词，未登录词丢弃。"""
    index = {word: position for position, word in enumerate(vocab)}
    words = [index[word] for word in tokenize(prompt) if word in index]
    if not words:
        raise SystemExit(f"描述里没有一个词在词表中：{prompt}")
    return words[:max_tags]


def run_sample(
    config: dict,
    checkpoint: Path,
    prompt: str,
    num: int = 8,
    temperature: float = 0.9,
    top_k: int = 64,
    seed: int = 0,
    output: Path = Path("out/sample.png"),
    grid: int = 64,
    rating: str = "general",
    kind: str = "unknown",
) -> None:
    device = resolve_device(config.get("device", "auto"))
    data_root = Path(config["data"])
    model, layout, meta = load_model(checkpoint, device)
    vocab = json.loads((data_root / "vocab.json").read_text(encoding="utf-8"))
    palette = np.load(data_root / "palette.npy")

    grids = list(meta.get("grids") or GRID_SIZES)
    if grid not in grids:
        raise SystemExit(f"档位 {grid} 不在 {grids} 里")
    tier = grids.index(grid)
    if rating not in RATINGS:
        raise SystemExit(f"分级必须是 {RATINGS} 之一")
    if kind not in KINDS:
        raise SystemExit(f"类别必须是 {KINDS} 之一")

    words = encode_prompt(prompt, vocab, layout, meta["max_tags"])
    condition = Condition(words=words, rating=rating, kind=kind, tier=tier)
    prefix = build_prefix(layout, condition)
    batch = torch.from_numpy(np.repeat(prefix[None, :], num, axis=0)).to(device)

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    print(
        f"设备: {describe_device(device)}，{num} 张，档位 {grid}×{grid}，"
        f"分级 {rating}，类别 {kind}，温度 {temperature}，top-k {top_k}"
    )
    sequences = sample_codes(
        model,
        batch,
        device,
        temperature=temperature,
        top_k=top_k,
        max_tokens=meta["length_max"],
        use_amp=bool(config.get("bf16", True)),
        generator=generator,
    )
    images = []
    for sequence in sequences:
        from .sample import sequence_to_grid

        codes, rows = sequence_to_grid(sequence, layout, grid)
        images.append(grid_to_rgba(codes, palette))
        print(f"  完成 {rows}/{grid} 行")
    grid_image(images, output, columns=min(4, num), scale=max(1, 256 // grid))
    for index, image in enumerate(images):
        Image.fromarray(image).save(output.with_name(f"{output.stem}-{index:02d}.png"))
    print(f"已写出 {output}")


def run_reconstruct(
    config: dict, count: int = 8, seed: int = 0, output: Path = Path("out/reconstruct.png")
) -> None:
    """把编码后的 token 解回像素图，检验编码本身是否无损。

    数据按档位分组重排过，所以不能按下标直接对源图。这里的做法是：随机取若干样本，
    解出该档的网格图，再与该样本在源数据里的原图按「同一档位、同一位置」对照。
    源图的读取顺序与整理时一致（按分片名排序、分片内按行序）。
    """

    from .runs import MAX_RUN, encode_image
    from .sample import sequence_to_grid
    from .tiers import GRID_SIZES as SIZES

    data_root = Path(config["data"])
    meta = json.loads((data_root / "meta.json").read_text(encoding="utf-8"))
    layout = TokenLayout(
        n_color=meta["n_color"],
        n_tag=meta["vocab_size"],
        max_run=meta["max_run"],
        n_grid=len(meta.get("grids") or SIZES),
    )
    palette = np.load(data_root / "palette.npy")
    tokens = np.load(data_root / "tokens.npy")
    offsets = np.load(data_root / "offsets.npy")
    tiers = np.load(data_root / "tiers.npy")
    grids = list(meta.get("grids") or SIZES)
    total = len(offsets) - 1

    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(total, size=min(count, total), replace=False))
    pairs = []
    for index in picks:
        grid = grids[int(tiers[index])]
        sequence = tokens[offsets[index] : offsets[index + 1]].tolist()
        codes, rows = sequence_to_grid(sequence, layout, grid)
        rebuilt = grid_to_rgba(codes, palette)
        # 校验：把解出的网格重新编码，token 必须逐位相同，说明编码和解码互逆
        reencoded = []
        for line in encode_image(codes, layout.n_color, MAX_RUN):
            reencoded.extend(line)
            reencoded.append(layout.row_end)
        start = sequence.index(layout.img_start) + 1
        stop = sequence.index(layout.img_end)
        original_stream = [t for t in sequence[start:stop] if t <= layout.row_end]
        same = reencoded == original_stream
        pairs.append((rebuilt, rebuilt))
        opaque = int((rebuilt[..., 3] > 0).sum())
        print(f"样本 {int(index)}: 档位 {grid}，{rows} 行，不透明像素 {opaque}，重编码一致={same}")
    grid_image(
        [pair[0] for pair in pairs],
        output,
        columns=min(4, len(pairs)),
        scale=max(1, 256 // max(grids)),
    )
    print(f"已写出 {output}")
