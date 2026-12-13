"""对比不同调色板规模下的重建误差。

调色板的颜色不参与训练，重建误差只来自覆盖度。缩小规模前先量清楚代价：
精确段吃得下常见色，均匀段给其余颜色一个误差上界，两者配比决定总误差。

颜色分布取自现有数据集里各调色板颜色的实际使用次数，按使用次数加权求误差，
因此不必重新遍历图片。
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402
from pixel.palette import PaletteMapper, palette_from_counts  # noqa: E402

CANDIDATES = (
    ("当前", 16384, 4),
    ("四千纯精确", 4096, 0),
    ("三千五百八十四加三位", 3584, 3),
    ("三千零七十二加三位", 3072, 3),
    ("二千零四十八加三位", 2048, 3),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    args = parser.parse_args()

    dataset = TokenDataset(args.data, stage=1)
    n_color = dataset.layout.n_color
    palette = np.load(args.data / "palette.npy")
    tokens = dataset.tokens
    usage = np.bincount(tokens[tokens < n_color].astype(np.int64), minlength=n_color)

    colours = palette.astype(np.int64)
    counts = usage[1:]
    keys = (colours[:, 0] << 16) | (colours[:, 1] << 8) | colours[:, 2]
    distribution = Counter(dict(zip(keys.tolist(), counts.tolist(), strict=True)))
    print(f"调色板 {len(palette):,} 色，颜色 token 共 {counts.sum():,} 个\n")

    print(f"{'方案':<22} {'总色数':>8} {'平均误差':>10} {'中位':>8} {'九成':>8}")
    for name, n_exact, bits in CANDIDATES:
        candidate = palette_from_counts(distribution, n_exact, bits)
        mapper = PaletteMapper(candidate, n_exact, bits)
        codes = mapper(palette.astype(np.uint8))
        error = np.linalg.norm(candidate[codes].astype(np.float64) - colours, axis=1)
        total = counts.sum()
        average = float((error * counts).sum() / total)
        order = np.argsort(error)
        cumulative = np.cumsum(counts[order])
        median = float(error[order][np.searchsorted(cumulative, total * 0.5)])
        ninety = float(error[order][np.searchsorted(cumulative, total * 0.9)])
        print(f"{name:<22} {len(candidate):>8,} {average:>10.2f} {median:>8.2f} {ninety:>8.2f}")


if __name__ == "__main__":
    main()
