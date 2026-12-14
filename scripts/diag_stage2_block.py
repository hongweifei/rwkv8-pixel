"""检验阶段二在训练同款条件下能否复现目标块。

从数据集里直接取阶段二样本：前缀是真实条件，目标块已知。用同一前缀生成后
与目标块比对，可以分清「细化本身不行」与「条件不匹配导致的漂移」。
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
from pixel.sample import colour_candidates, sample_codes  # noqa: E402
from pixel.sampling import load_model  # noqa: E402


def distance(first: np.ndarray, second: np.ndarray, palette: np.ndarray) -> float:
    keep = (first > 0) & (second > 0)
    if not keep.any():
        return float("nan")
    left = palette[first[keep] - 1].astype(np.float32)
    right = palette[second[keep] - 1].astype(np.float32)
    return float(np.linalg.norm(left - right, axis=1).mean())


def mean_colour(grid: np.ndarray, palette: np.ndarray) -> np.ndarray:
    keep = grid > 0
    if not keep.any():
        return np.zeros(3, dtype=np.float32)
    return palette[grid[keep] - 1].astype(np.float32).mean(axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k-4096"))
    parser.add_argument("--checkpoint", type=Path, default=Path("out/stage2/best.pt"))
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument(
        "--radius", type=float, nargs="+", default=[0.0], help="候选色限制半径，可给多个"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, layout, meta, val_indices = load_model(args.checkpoint, device)
    palette = np.load(args.data / "palette.npy")
    dataset = TokenDataset(args.data, stage=2, indices=np.asarray(val_indices))
    picks = np.random.default_rng(3).choice(len(dataset), size=args.count, replace=False)

    prefixes, shapes, targets, coarse_means, coarse_grids = [], [], [], [], []
    for pick in picks:
        sequence = dataset.sequence(int(pick))
        stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
        start = int(np.flatnonzero(sequence == layout.coarse_start)[0])
        end = int(np.flatnonzero(sequence == layout.coarse_end)[0])

        target = decode_rows(
            parse_rows(sequence[stop + 1 :].tolist(), layout.n_color, layout.max_run, layout.width_start),
            0,
        )
        coarse = decode_rows(
            parse_rows(sequence[start + 1 : end].tolist(), layout.n_color, layout.max_run, layout.width_start),
            0,
        )
        shapes.append(target.shape)
        prefixes.append(sequence[: stop + 1])
        targets.append(target)
        coarse_means.append(mean_colour(coarse, palette))
        coarse_grids.append(coarse)

    width = max(len(item) for item in prefixes)
    batch = torch.full((len(prefixes), width), layout.pad, dtype=torch.long)
    for row, item in enumerate(prefixes):
        batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))

    budget = 6 * max(shape[0] * shape[1] for shape in shapes)
    print(f"样本 {len(shapes)} 条，目标块均值色与粗图条件之差为参照")
    print(f"{'半径':>6}{'与目标块色距':>14}{'与粗图条件色距':>16}")
    reference: float | None = None
    for radius in args.radius:
        candidates = (
            [colour_candidates(palette, mean, radius) for mean in coarse_grids]
            if radius > 0
            else None
        )
        generated = sample_codes(
            model,
            batch.to(device),
            device,
            temperature=0.9,
            top_k=64,
            max_tokens=budget,
            use_amp=True,
            generator=torch.Generator().manual_seed(0),
            height=[shape[0] for shape in shapes],
            width=[shape[1] for shape in shapes],
            colour_ids=candidates,
        )

        to_target: list[float] = []
        to_coarse: list[float] = []
        for piece, shape, target, coarse_mean in zip(
            generated, shapes, targets, coarse_means, strict=True
        ):
            made = decode_rows(
                parse_rows(piece, layout.n_color, layout.max_run, layout.width_start), shape[1]
            )
            made = made[: shape[0], :]
            target = target[: shape[0], : made.shape[1]]
            to_target.append(distance(made, target, palette))
            to_coarse.append(float(np.linalg.norm(mean_colour(made, palette) - coarse_mean)))
            if reference is None:
                reference = float(
                    np.linalg.norm(mean_colour(target, palette) - coarse_mean)
                )
        print(
            f"{radius:>6.0f}{np.nanmean(to_target):>14.1f}{np.nanmean(to_coarse):>16.1f}"
        )
    if reference is not None:
        print(f"\n真实块与粗图条件的色距参照：{reference:.1f}")


if __name__ == "__main__":
    main()
