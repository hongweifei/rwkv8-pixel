"""核对阶段二样本与块位置的对应关系。

取一条阶段二样本，解出它的真值区域，在真值粗图里搜出这块的实际位置，
与「按等距抽样顺序推算的位置」对照。两者不一致说明按顺序推算的做法有问题。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402
from pixel.data.prepare import _spread  # noqa: E402
from pixel.runs import decode_rows, parse_rows  # noqa: E402
from pixel.tiers import TIERS  # noqa: E402
from pixel.twostage import block_count  # noqa: E402


def decode_rows_of(sequence, layout) -> np.ndarray:
    return decode_rows(
        parse_rows(sequence, layout.n_color, layout.max_run, layout.width_start), 0
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k-4096"))
    parser.add_argument("--groups", type=int, default=6)
    args = parser.parse_args()

    stage_one = TokenDataset(args.data, stage=1)
    stage_two = TokenDataset(args.data, stage=2)
    layout = stage_one.layout

    for group in range(3):
        one = stage_one.sequence(group)
        tier = TIERS[int(one[1]) - layout.grid_start]
        stop = int(np.flatnonzero(one == layout.img_start)[-1])
        coarse = decode_rows_of(one[stop + 1 :].tolist(), layout)[: tier.coarse_height]
        total = block_count(tier.height, tier.width, tier.block)
        columns = -(-tier.width // tier.block)
        picked = [int(index) for index in _spread(list(range(total)), args.groups)]
        print(f"组 {group}：档位 {tier.index}，粗图 {coarse.shape}，块 {tier.block}，"
              f"共 {total} 块，每行列 {columns}，抽样 {picked}")

        for position in range(args.groups):
            sample = stage_two.sequence(group * args.groups + position)
            start = int(np.flatnonzero(sample == layout.coarse_start)[0])
            end = int(np.flatnonzero(sample == layout.coarse_end)[0])
            region = decode_rows_of(sample[start + 1 : end].tolist(), layout)
            height, width = region.shape

            found = []
            for top in range(0, coarse.shape[0] - height + 1):
                for left in range(0, coarse.shape[1] - width + 1):
                    if np.array_equal(coarse[top : top + height, left : left + width], region):
                        found.append((top, left))
            expected = picked[position]
            row, column = divmod(expected, columns)
            guess = (row * tier.block, column * tier.block)
            print(
                f"  第 {position} 条：区域 {height}×{width}，推算位置 {guess}，"
                f"实际匹配 {found[:4]}{' …' if len(found) > 4 else ''}"
            )


if __name__ == "__main__":
    main()
