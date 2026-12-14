"""用阶段一的权重跑出粗图预测，存成阶段二可以直接当作条件的形式。

自由生成时阶段二拿到的是模型自己的粗图，而训练时拿到的是真值，两者分布不同，
误差会沿条件段累积。按比例混入这些预测，阶段二才能学会在不完美的条件下细化。
"""

from __future__ import annotations

import argparse
import json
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--checkpoint", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--count", type=int, default=20000, help="预测多少条阶段一样本")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, layout, meta, val_indices = load_model(args.checkpoint, device)
    # 只在训练集上预测：验证集要留作未见过的对照
    reserved = set(int(value) for value in val_indices)
    stage_one = TokenDataset(args.data, stage=1)
    indices = np.array([index for index in range(len(stage_one)) if index not in reserved])
    indices = indices[: args.count]

    groups = len(TokenDataset(args.data, stage=2)) // len(stage_one)
    print(f"阶段一 {len(stage_one):,} 条，阶段二每组 {groups} 条，预测其中 {len(indices):,} 条")

    segments: dict[int, np.ndarray] = {}
    for offset in range(0, len(indices), args.batch):
        chunk = indices[offset : offset + args.batch]
        prefixes, sizes = [], []
        for value in chunk:
            sequence = stage_one.sequence(int(value))
            stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
            prefixes.append(sequence[: stop + 1])
            tier = TIERS[int(sequence[1]) - layout.grid_start]
            sizes.append((tier.coarse_height, tier.coarse_width))

        width = max(len(item) for item in prefixes)
        batch = torch.full((len(prefixes), width), layout.pad, dtype=torch.long)
        for row, item in enumerate(prefixes):
            batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))

        generated = sample_codes(
            model,
            batch.to(device),
            device,
            temperature=args.temperature,
            top_k=64,
            max_tokens=4 * max(height * columns for height, columns in sizes),
            use_amp=True,
            generator=torch.Generator().manual_seed(args.seed),
            height=[height for height, _ in sizes],
            width=[columns for _, columns in sizes],
        )
        for value, sequence, (height, columns) in zip(chunk, generated, sizes, strict=True):
            parsed = parse_rows(sequence, layout.n_color, layout.max_run, layout.width_start)
            grid = decode_rows(parsed[:height], columns)
            if grid.shape != (height, columns):
                grid = np.pad(
                    grid,
                    ((0, height - grid.shape[0]), (0, columns - grid.shape[1])),
                    mode="constant",
                )
            segments[int(value)] = np.asarray(encode_grid(layout, grid), dtype=np.int32)
        if (offset // args.batch) % 20 == 0:
            print(f"  {offset + len(chunk):,} / {len(indices):,}", flush=True)

    # 按下标对齐存放：未预测的位置留空段，数据集据此判断某条样本有没有预测可用
    offsets = np.zeros(len(stage_one) + 1, dtype=np.int64)
    cursor = 0
    for index in range(len(stage_one)):
        piece = segments.get(index)
        if piece is not None:
            cursor += len(piece)
        offsets[index + 1] = cursor
    merged = (
        np.concatenate([segments[index] for index in sorted(segments)])
        if segments
        else np.zeros(0, dtype=np.int32)
    )

    directory = args.data / "stage2"
    np.save(directory / "predicted.npy", merged)
    np.save(directory / "predicted-offsets.npy", offsets)
    (directory / "predicted.json").write_text(
        json.dumps(
            {
                "groups": groups,
                "count": len(stage_one),
                "predicted": len(segments),
                "source": str(args.checkpoint),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"已写出 {directory}，共 {len(segments):,} 段，{len(merged):,} 个 token")


if __name__ == "__main__":
    main()
