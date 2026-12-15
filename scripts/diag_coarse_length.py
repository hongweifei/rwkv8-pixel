"""量两件事：预测粗图段的长度分布，以及阶段二样本里条件段占多少。

阶段二只在细块段计算损失，条件段是输入。若条件段比细块段长很多，训练的时间
就大半花在输入上；而预测粗图是否比真值粗图长，直接决定替换后的序列长度。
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
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k-4096"))
    parser.add_argument("--count", type=int, default=4000)
    args = parser.parse_args()

    stage2 = TokenDataset(args.data, stage=2)
    layout = stage2.layout
    picks = np.linspace(0, len(stage2) - 1, args.count).astype(int)

    coarse_lengths, fine_lengths, totals = [], [], []
    for index in picks:
        sequence = stage2.sequence(int(index))
        begin = int(np.flatnonzero(sequence == layout.coarse_start)[0])
        end = int(np.flatnonzero(sequence == layout.coarse_end)[0])
        stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
        coarse_lengths.append(end - begin - 1)
        fine_lengths.append(len(sequence) - stop - 1)
        totals.append(len(sequence))

    coarse = np.asarray(coarse_lengths)
    fine = np.asarray(fine_lengths)
    print(f"阶段二样本 {len(picks)} 条")
    print(f"  条件段（真值粗图）均值 {coarse.mean():.0f}，中位 {np.median(coarse):.0f}")
    print(f"  细块段（计算损失）均值 {fine.mean():.0f}，中位 {np.median(fine):.0f}")
    print(f"  整条均值 {np.asarray(totals).mean():.0f}")
    print(f"  条件段占整条的比例 {coarse.sum() / np.asarray(totals).sum():.1%}")

    predicted = args.data / "stage2" / "predicted-offsets.npy"
    if predicted.exists():
        offsets = np.load(predicted)
        lengths = np.diff(offsets)
        filled = lengths[lengths > 0]
        print(f"\n预测粗图 {len(filled):,} 段")
        print(f"  均值 {filled.mean():.0f}，中位 {np.median(filled):.0f}，最大 {filled.max()}")
        print(f"  相对真值粗图的条件段长度倍数：{filled.mean() / coarse.mean():.1f}")


if __name__ == "__main__":
    main()
