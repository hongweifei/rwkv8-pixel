"""检查两件事：预测区域与真值区域是否落在同一个块上，以及生成粗图的碎片化程度。

区域若映射错位，条件与目标就对不上，训练出来的模型会无视条件、输出乱块。
碎片化用整张粗图的游程 token 数衡量：真值粗图行内游程长，生成结果若短很多，
说明输出的每个像素都在换色。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402
from pixel.runs import decode_rows, parse_rows  # noqa: E402
from pixel.sample import sample_codes  # noqa: E402
from pixel.sampling import load_model  # noqa: E402
from pixel.tiers import TIERS  # noqa: E402
from pixel.twostage import encode_grid  # noqa: E402


def decode_grid(sequence, layout, height: int, width: int) -> np.ndarray:
    rows = parse_rows(sequence, layout.n_color, layout.max_run, layout.width_start)
    grid = decode_rows(rows, width)
    if grid.shape != (height, width):
        grid = np.pad(
            grid, ((0, height - grid.shape[0]), (0, width - grid.shape[1])), mode="constant"
        )
    return grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k-4096"))
    parser.add_argument("--checkpoint", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, layout, meta, val_indices = load_model(args.checkpoint, device)
    palette = np.load(args.data / "palette.npy").astype(np.float32)
    stage_one = TokenDataset(args.data, stage=1)
    stage_two = TokenDataset(args.data, stage=2, coarse_mix=0.0)
    predicted = np.load(args.data / "stage2" / "predicted.npy")
    offsets = np.load(args.data / "stage2" / "predicted-offsets.npy")

    picks = np.random.default_rng(7).choice(20000, size=args.count, replace=False)
    region_distance: list[float] = []
    for index in picks:
        begin, stop = int(offsets[index]), int(offsets[index + 1])
        if stop == begin:
            continue
        sequence = stage_two.sequence(int(index))
        start = int(np.flatnonzero(sequence == layout.coarse_start)[0])
        end = int(np.flatnonzero(sequence == layout.coarse_end)[0])
        truth = decode_rows(
            parse_rows(
                sequence[start + 1 : end].tolist(),
                layout.n_color,
                layout.max_run,
                layout.width_start,
            ),
            0,
        )
        made = decode_grid(predicted[begin:stop].tolist(), layout, truth.shape[0], truth.shape[1])
        keep = (truth > 0) & (made[: truth.shape[0], : truth.shape[1]] > 0)
        if not keep.any():
            continue
        left = palette[truth[keep] - 1]
        right = palette[made[: truth.shape[0], : truth.shape[1]][keep] - 1]
        region_distance.append(float(np.linalg.norm(left - right, axis=1).mean()))

    print(f"预测区域与真值区域的平均色距：{np.mean(region_distance):.1f}（样本 {len(region_distance)} 条）")

    # 整张粗图的碎片化：真值与生成各编码一次，比 token 数
    buckets = np.random.default_rng(9).choice(len(stage_one), size=args.count, replace=False)
    true_counts, made_counts = [], []
    for group in buckets:
        sequence = stage_one.sequence(int(group))
        tier = TIERS[int(sequence[1]) - layout.grid_start]
        stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
        truth = decode_grid(sequence[stop + 1 :].tolist(), layout, tier.coarse_height, tier.coarse_width)
        true_counts.append(len(encode_grid(layout, truth)))

    prefixes = []
    for group in buckets:
        sequence = stage_one.sequence(int(group))
        stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
        prefixes.append(sequence[: stop + 1])
    width = max(len(item) for item in prefixes)
    batch = torch.full((len(prefixes), width), layout.pad, dtype=torch.long)
    for row, item in enumerate(prefixes):
        batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))
    sizes = [TIERS[int(stage_one.sequence(int(group))[1]) - layout.grid_start] for group in buckets]
    generated = sample_codes(
        model,
        batch.to(device),
        device,
        temperature=0.9,
        top_k=64,
        max_tokens=4 * max(tier.coarse_height * tier.coarse_width for tier in sizes),
        use_amp=True,
        generator=torch.Generator().manual_seed(0),
        height=[tier.coarse_height for tier in sizes],
        width=[tier.coarse_width for tier in sizes],
    )
    for piece, tier in zip(generated, sizes, strict=True):
        grid = decode_grid(piece, layout, tier.coarse_height, tier.coarse_width)
        made_counts.append(len(encode_grid(layout, grid)))

    print(f"真值粗图的游程 token 均值：{np.mean(true_counts):.0f}")
    print(f"生成粗图的游程 token 均值：{np.mean(made_counts):.0f}")
    print(f"碎片化倍数：{np.mean(made_counts) / np.mean(true_counts):.1f}")


if __name__ == "__main__":
    main()
