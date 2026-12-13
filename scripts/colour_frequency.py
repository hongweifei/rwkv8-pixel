"""统计颜色 token 的出现频次，导出按稀有度加权的损失权重。

权重取频次的负幂次并归一到整体尺度不变，作为逐 token 的损失权重使用。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.3, help="频次的负幂次强度")
    args = parser.parse_args()

    dataset = TokenDataset(args.data, stage=args.stage)
    n_color = dataset.layout.n_color
    tokens = dataset.tokens
    counts = np.bincount(tokens[tokens < n_color].astype(np.int64), minlength=n_color)

    # 只统计真正出现过的颜色，零号色不在生成候选内
    counts[0] = 0
    total = counts.sum()
    frequency = counts / total
    print(f"颜色 token 共 {total:,} 个，涉及 {int((counts > 0).sum()):,} 个取值")
    order = np.argsort(counts)[::-1]
    for rank in range(8):
        index = int(order[rank])
        print(f"  第 {rank + 1:2d} 位 取值 {index:5d}: {counts[index]:>12,} 次，占比 {frequency[index]:.4f}")

    # 归一化只在出现过的颜色上做，保证整体损失尺度不变
    seen = counts > 0
    weight = np.ones(n_color, dtype=np.float64)
    weight[seen] = frequency[seen] ** (-args.alpha)
    weight[seen] /= float((frequency[seen] * weight[seen]).sum())

    nonzero = weight[seen]
    print(f"\n权重分布（alpha={args.alpha}）：最小 {nonzero.min():.3f}，"
          f"中位 {np.median(nonzero):.3f}，最大 {nonzero.max():.3f}")
    for rank in range(5):
        index = int(order[rank])
        print(f"  第 {rank + 1:2d} 位 取值 {index:5d}: 权重 {weight[index]:.3f}")

    target = args.data / f"colour-weight-stage{args.stage}.npy"
    np.save(target, weight.astype(np.float32))
    print(f"\n已写出 {target}")


if __name__ == "__main__":
    main()
