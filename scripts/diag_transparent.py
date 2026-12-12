"""统计粗网格里的透明像素比例。

若训练数据几乎没有透明像素，生成时却大量输出零号色，就是一类可以就地约束掉的失败模式。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402
from pixel.runs import decode_rows, parse_rows  # noqa: E402
from pixel.tiers import TIERS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--count", type=int, default=3000)
    args = parser.parse_args()

    dataset = TokenDataset(args.data, stage=1)
    layout = dataset.layout
    picks = np.linspace(0, len(dataset) - 1, args.count).astype(int)

    zero = 0
    total = 0
    per_tier: dict[int, list[float]] = {}
    full_transparent = 0
    for index in picks:
        sequence = dataset.sequence(int(index))
        tier = TIERS[int(sequence[1]) - layout.grid_start]
        stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
        grid = decode_rows(
            parse_rows(
                sequence[stop + 1 :].tolist(), layout.n_color, layout.max_run, layout.width_start
            ),
            tier.coarse_width,
        )[: tier.coarse_height]
        empty = int((grid == 0).sum())
        zero += empty
        total += grid.size
        if empty == grid.size:
            full_transparent += 1
        per_tier.setdefault(tier.index, []).append(empty / max(1, grid.size))

    print(f"样本 {len(picks):,} 条，粗网格像素 {total:,} 个")
    print(f"透明像素占比 {zero / total:.4f}")
    print(f"整张全透明的样本 {full_transparent} 条")
    for tier_index in sorted(per_tier):
        values = per_tier[tier_index]
        print(f"  档位 {tier_index:2d}: 平均透明占比 {float(np.mean(values)):.4f}，样本 {len(values)}")


if __name__ == "__main__":
    main()
