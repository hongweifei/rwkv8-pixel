"""把整张粗图的预测切成阶段二样本需要的条件区域。

阶段二每个样本的条件是它那一块对应的粗图区域，平均三十九个 token，而此前拼进去的
是整张粗图，平均一千五百个，格式与推理时不一致。这里按块的切分规则从整张粗图里
取出各自区域，逐条阶段二样本存放。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402
from pixel.data.prepare import _spread  # noqa: E402
from pixel.runs import decode_rows, parse_rows  # noqa: E402
from pixel.tiers import TIERS  # noqa: E402
from pixel.twostage import block_count, coarse_region, encode_grid  # noqa: E402


def decode_grid(sequence, layout, height: int, width: int) -> np.ndarray:
    rows = parse_rows(sequence, layout.n_color, layout.max_run, layout.width_start)
    grid = decode_rows(rows, width)
    if grid.shape != (height, width):
        grid = np.pad(
            grid,
            ((0, height - grid.shape[0]), (0, width - grid.shape[1])),
            mode="constant",
        )
    return grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k-4096"))
    parser.add_argument("--source", type=Path, default=None, help="整张粗图的预测文件")
    args = parser.parse_args()

    directory = args.data / "stage2"
    source = args.source or (directory / "predicted-grid.npy")
    offsets = np.load(source.with_name(source.stem + "-offsets.npy"))
    if not source.exists():
        raise FileNotFoundError(f"找不到整张粗图的预测：{source}")
    tokens = np.load(source)

    stage_one = TokenDataset(args.data, stage=1)
    stage_two = TokenDataset(args.data, stage=2)
    layout = stage_one.layout
    groups = len(stage_two) // len(stage_one)
    print(f"阶段一 {len(stage_one):,} 条，阶段二 {len(stage_two):,} 条，每组 {groups} 条")

    regions: dict[int, np.ndarray] = {}
    for group in range(len(stage_one)):
        begin, stop = int(offsets[group]), int(offsets[group + 1])
        if stop == begin:
            continue
        sequence = stage_one.sequence(group)
        tier = TIERS[int(sequence[1]) - layout.grid_start]
        predicted = decode_grid(
            tokens[begin:stop].tolist(), layout, tier.coarse_height, tier.coarse_width
        )

        # 阶段二样本按块的等距抽样顺序排列，重建这份顺序
        total = block_count(tier.height, tier.width, tier.block)
        columns = -(-tier.width // tier.block)
        for position, block_index in enumerate(
            _spread(list(range(total)), groups)
        ):
            row, column = divmod(int(block_index), columns)
            region = coarse_region(
                predicted, row * tier.block, column * tier.block, tier.block, tier.ratio
            )
            regions[group * groups + position] = np.asarray(
                encode_grid(layout, region), dtype=np.int32
            )

    spans = np.zeros(len(stage_two) + 1, dtype=np.int64)
    cursor = 0
    for index in range(len(stage_two)):
        piece = regions.get(index)
        if piece is not None:
            cursor += len(piece)
        spans[index + 1] = cursor
    merged = (
        np.concatenate([regions[index] for index in sorted(regions)])
        if regions
        else np.zeros(0, dtype=np.int32)
    )

    np.save(directory / "predicted.npy", merged)
    np.save(directory / "predicted-offsets.npy", spans)
    (directory / "predicted.json").write_text(
        json.dumps(
            {"groups": groups, "count": len(stage_two), "predicted": len(regions)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lengths = np.diff(spans)
    filled = lengths[lengths > 0]
    print(f"覆盖 {len(regions):,} 条阶段二样本，共 {len(merged):,} 个 token")
    print(f"每条长度均值 {filled.mean():.0f}，中位 {np.median(filled):.0f}，最大 {filled.max()}")
    print(f"已写出 {directory}")


if __name__ == "__main__":
    main()
