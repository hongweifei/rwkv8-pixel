"""对照档位统计自由生成的行数、行宽与色数，判断结构是否学会。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from pixel.data import TokenDataset
from pixel.runs import parse_rows
from pixel.sample import sample_codes
from pixel.sampling import load_model
from pixel.tiers import TIERS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--checkpoint", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument(
        "--constrain",
        action="store_true",
        help="按格式约束解码；默认不约束，用于衡量模型自身对行数列数的把握",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    model, layout, meta, val_indices = load_model(args.checkpoint, device)
    dataset = TokenDataset(args.data, stage=1, indices=np.asarray(val_indices))
    picks = np.random.default_rng(0).choice(len(dataset), size=args.count, replace=False)

    prefixes, tiers = [], []
    for index in picks:
        sequence = dataset.sequence(int(index))
        stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
        prefixes.append(sequence[: stop + 1])
        tiers.append(TIERS[int(sequence[1]) - layout.grid_start])

    width = max(len(item) for item in prefixes)
    batch = torch.full((len(prefixes), width), layout.pad, dtype=torch.long)
    for row, item in enumerate(prefixes):
        batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))

    generated = sample_codes(
        model,
        batch.to(device),
        device,
        temperature=args.temperature,
        top_k=args.top_k,
        max_tokens=8192,
        use_amp=True,
        generator=torch.Generator().manual_seed(0),
        height=[tier.coarse_height for tier in tiers] if args.constrain else None,
        width=[tier.coarse_width for tier in tiers] if args.constrain else None,
    )

    print(f"{'档位':>10} {'应为行':>6} {'实际行':>6} {'应为宽':>6} {'宽度命中':>8} {'色数':>5}")
    row_errors = []
    width_hits = 0
    width_total = 0
    for sequence, tier in zip(generated, tiers, strict=True):
        rows = parse_rows(
            [token for token in sequence if token <= layout.row_end],
            layout.n_color,
            layout.max_run,
            layout.width_start,
        )
        widths = [row.width for row in rows]
        hit = sum(1 for value in widths if value == tier.coarse_width)
        width_hits += hit
        width_total += len(widths)
        row_errors.append(abs(len(rows) - tier.coarse_height) / tier.coarse_height)
        colours = len({colour for row in rows for colour, _ in row.runs})
        print(
            f"{tier.coarse_height:4d}x{tier.coarse_width:<5d} {tier.coarse_height:6d} "
            f"{len(rows):6d} {tier.coarse_width:6d} {hit / max(1, len(widths)):8.2f} {colours:5d}"
        )

    print(
        f"\n行数相对误差均值 {np.mean(row_errors):.2f}，"
        f"宽度命中率 {width_hits / max(1, width_total):.3f}"
    )


if __name__ == "__main__":
    main()
