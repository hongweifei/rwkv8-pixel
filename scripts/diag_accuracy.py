"""按 token 类别统计教师强制下的准确率，并按颜色频次分组。

宽度标记的命中率说明档位信息是否被使用，颜色准确率说明图像内容是否学得会。
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from pixel.data import LengthBucketSampler, TokenDataset, make_collate
from pixel.sampling import load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--checkpoint", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batches", type=int, default=40)
    args = parser.parse_args()

    device = torch.device(args.device)
    model, layout, meta, val_indices = load_model(args.checkpoint, device)
    indices = np.asarray(val_indices)
    full = TokenDataset(args.data, stage=1)
    dataset = TokenDataset(args.data, stage=1, indices=indices)
    sampler = LengthBucketSampler(
        dataset.lengths[indices], 32768, shuffle=False, drop_last=False, max_batch=8
    )
    collate_fn = make_collate(layout.pad)

    totals: Counter = Counter()
    hits: Counter = Counter()
    ranks: dict[str, list[int]] = {"前 64": [0, 0], "前 512": [0, 0], "前 4096": [0, 0], "其余": [0, 0]}

    # 用训练集估计颜色频次，避免在验证集上统计后再评估验证集
    train_indices = np.setdiff1d(np.arange(len(full)), indices)
    frequencies: Counter = Counter()
    for index in np.random.default_rng(0).choice(train_indices, size=1000, replace=False):
        sequence = full.sequence(int(index))
        frequencies.update(int(value) for value in sequence if value < layout.n_color)
    rank_of = {code: position for position, (code, _) in enumerate(frequencies.most_common())}

    with torch.no_grad():
        for step, indices_batch in enumerate(sampler):
            if step >= args.batches:
                break
            rows = [dataset[int(index)] for index in indices_batch]
            batch = collate_fn(rows)
            sequences = batch["input_ids"].to(device)
            targets = batch["targets"].to(device)
            mask = batch["loss_mask"].to(device)
            guess = model(sequences).argmax(dim=-1)

            valid = mask > 0
            flat_target = targets[valid]
            flat_guess = guess[valid]
            classes = {
                "颜色": flat_target < layout.n_color,
                "游程长度": (flat_target >= layout.n_color) & (flat_target < layout.width_start),
                "宽度标记": (flat_target >= layout.width_start) & (flat_target <= layout.row_end - 1),
                "行尾": flat_target == layout.row_end,
                "收尾": flat_target == layout.img_end,
            }
            for name, selector in classes.items():
                totals[name] += int(selector.sum())
                hits[name] += int((flat_guess[selector] == flat_target[selector]).sum())

            colour = (flat_target > 0) & (flat_target < layout.n_color)
            for target, predicted in zip(
                flat_target[colour].tolist(), flat_guess[colour].tolist(), strict=True
            ):
                position = rank_of.get(target)
                if position is None:
                    continue
                key = (
                    "前 64"
                    if position < 64
                    else "前 512"
                    if position < 512
                    else "前 4096"
                    if position < 4096
                    else "其余"
                )
                ranks[key][1] += 1
                ranks[key][0] += int(target == predicted)

    for name in ("颜色", "游程长度", "宽度标记", "行尾", "收尾"):
        total = max(1, totals[name])
        print(f"{name:<6} {hits[name]:9d} / {totals[name]:9d} = {hits[name] / total:.3f}")

    print("\n按颜色频次分组：")
    total_colour = sum(value[1] for value in ranks.values())
    for name, (hit, count) in ranks.items():
        print(
            f"  {name:<8} {hit:8d} / {count:8d} = {hit / max(1, count):.3f}"
            f"   占 {count / max(1, total_colour):.3f}"
        )


if __name__ == "__main__":
    main()
