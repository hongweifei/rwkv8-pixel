"""刻画阶段一粗图相对真值的误差，并标定一组等效的合成劣化。

自由生成时阶段二拿到的是阶段一生成的粗图，而训练时见的是真值。若二者距离很大，
就需要在训练里按同量级的劣化混入条件。真实预测代价高，先看能否用块平均加颜色
抖动复现同样的误差量级。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402
from pixel.palette import PaletteMapper  # noqa: E402
from pixel.runs import decode_rows, parse_rows  # noqa: E402
from pixel.sample import sample_codes  # noqa: E402
from pixel.sampling import load_model  # noqa: E402
from pixel.tiers import TIERS  # noqa: E402


def block_average(codes: np.ndarray, palette: np.ndarray, mapper, factor: int) -> np.ndarray:
    """把网格按块平均颜色后再映回调色板，模拟降采样再放大。"""
    height, width = codes.shape
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    opaque = codes > 0
    rgb[opaque] = palette[codes[opaque] - 1].astype(np.float32)

    small_h = -(-height // factor)
    small_w = -(-width // factor)
    padded = np.pad(
        rgb,
        ((0, small_h * factor - height), (0, small_w * factor - width), (0, 0)),
        mode="edge",
    )
    averaged = padded.reshape(small_h, factor, small_w, factor, 3).mean(axis=(1, 3))
    spread = np.repeat(np.repeat(averaged, factor, axis=0), factor, axis=1)[:height, :width]

    out = np.zeros((height, width), dtype=np.int64)
    if opaque.any():
        out[opaque] = mapper(spread[opaque].astype(np.uint8)) + 1
    return out


def add_jitter(
    codes: np.ndarray, palette: np.ndarray, radius: float, seed: int = 0
) -> np.ndarray:
    """把每个码值随机换成调色板里距离不超过 ``radius`` 的另一个颜色。"""
    rng = np.random.default_rng(seed)
    values = palette.astype(np.float32)
    out = codes.copy()
    for row, column in np.argwhere(codes > 0):
        centre = values[codes[row, column] - 1]
        near = np.flatnonzero(np.linalg.norm(values - centre, axis=1) <= radius)
        out[row, column] = int(rng.choice(near)) + 1
    return out


def distance(first: np.ndarray, second: np.ndarray, palette: np.ndarray) -> float:
    keep = (first > 0) & (second > 0)
    if not keep.any():
        return float("nan")
    left = palette[first[keep] - 1].astype(np.float32)
    right = palette[second[keep] - 1].astype(np.float32)
    return float(np.linalg.norm(left - right, axis=1).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--checkpoint", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, layout, meta, val_indices = load_model(args.checkpoint, device)
    palette = np.load(args.data / "palette.npy")
    mapper = PaletteMapper(palette, meta["n_exact"], meta["uniform_bits"])
    dataset = TokenDataset(args.data, stage=1, indices=np.asarray(val_indices))
    picks = np.random.default_rng(1).choice(len(dataset), size=args.count, replace=False)

    prefixes, tiers, truths = [], [], []
    for index in picks:
        sequence = dataset.sequence(int(index))
        stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
        tier = TIERS[int(sequence[1]) - layout.grid_start]
        prefixes.append(sequence[: stop + 1])
        tiers.append(tier)
        truths.append(
            decode_rows(
                parse_rows(
                    sequence[stop + 1 :].tolist(), layout.n_color, layout.max_run, layout.width_start
                ),
                tier.coarse_width,
            )
        )

    width = max(len(item) for item in prefixes)
    batch = torch.full((len(prefixes), width), layout.pad, dtype=torch.long)
    for row, item in enumerate(prefixes):
        batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))
    generated = sample_codes(
        model,
        batch.to(device),
        device,
        temperature=0.9,
        top_k=64,
        max_tokens=4 * max(tier.coarse_height * tier.coarse_width for tier in tiers),
        use_amp=True,
        generator=torch.Generator().manual_seed(1),
        height=[tier.coarse_height for tier in tiers],
        width=[tier.coarse_width for tier in tiers],
    )

    actual = [
        distance(truth, decode_rows(parse_rows(piece, layout.n_color, layout.max_run, layout.width_start), tier.coarse_width), palette)
        for piece, truth, tier in zip(generated, truths, tiers, strict=True)
    ]
    target = float(np.mean(actual))
    print(f"样本 {len(actual)} 条")
    print(f"真值 与 阶段一生成：均值 {target:.1f}")

    print("\n合成劣化的误差标定：")
    print(f"{'块平均':>6} {'抖动':>6} {'平均距离':>10}")
    best: tuple[float, int, float] | None = None
    for factor in (2, 3, 4, 6):
        for jitter in (0, 24, 48, 72):
            values = []
            for truth in truths:
                degraded = block_average(truth, palette, mapper, factor)
                if jitter:
                    degraded = add_jitter(degraded, palette, jitter)
                values.append(distance(truth, degraded, palette))
            mean = float(np.mean(values))
            print(f"{factor:>6} {jitter:>6} {mean:>10.1f}")
            if best is None or abs(mean - target) < abs(best[0] - target):
                best = (mean, factor, jitter)
    if best is not None:
        print(f"\n最接近的组合：块平均 {best[1]}×{best[1]}，抖动 {best[2]}，距离 {best[0]:.1f}")


if __name__ == "__main__":
    main()
