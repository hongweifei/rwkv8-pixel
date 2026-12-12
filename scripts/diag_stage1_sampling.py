"""扫描阶段一的采样参数，看生成粗图与真值的距离能压到多小。

若降低温度就能让距离显著下降，管线的质量就不必靠重训来换。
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
    batch = batch.to(device)
    budget = 4 * max(tier.coarse_height * tier.coarse_width for tier in tiers)

    print(f"{'温度':>6} {'候选':>6} {'平均距离':>10} {'完全命中':>10} {'每图色数':>8}")
    for temperature in (0.2, 0.4, 0.6, 0.9):
        for top_k in (1, 16, 64, 256):
            generated = sample_codes(
                model,
                batch,
                device,
                temperature=temperature,
                top_k=top_k,
                max_tokens=budget,
                use_amp=True,
                generator=torch.Generator().manual_seed(1),
                height=[tier.coarse_height for tier in tiers],
                width=[tier.coarse_width for tier in tiers],
            )
            distances: list[float] = []
            exact = 0
            kept = 0
            colours = 0
            for piece, truth, tier in zip(generated, truths, tiers, strict=True):
                made = decode_rows(
                    parse_rows(piece, layout.n_color, layout.max_run, layout.width_start),
                    tier.coarse_width,
                )
                distances.append(distance(truth, made, palette))
                keep = (truth > 0) & (made > 0)
                exact += int((truth[keep] == made[keep]).sum())
                kept += int(keep.sum())
                colours += len(np.unique(made))
            print(
                f"{temperature:>6.1f} {top_k:>6} {float(np.mean(distances)):>10.1f} "
                f"{exact / max(1, kept):>10.3f} {colours / len(truths):>8.1f}"
            )


if __name__ == "__main__":
    main()
