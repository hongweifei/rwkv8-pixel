"""在固定评测集上跑完整管线，输出逐张指标与汇总。

阶段一按批生成粗图；阶段二把一批图的所有块汇成一次生成，按两个起点各拼一张，
在 RGB 空间取平均后映回调色板，这一步就是重叠平均。逐张指标与真值配对，
分布层面的距离由固定的随机投影特征估计。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")

from pixel.metrics import (  # noqa: E402
    block_condition_distance,
    feature_distance,
    histogram_distance,
    mean_colour_distance,
    projection_features,
    seam_ratio,
    summarise,
    to_rgb,
)
from pixel.palette import PaletteMapper  # noqa: E402
from pixel.pipeline import decode_grid as decode  # noqa: E402
from pixel.pipeline import refine  # noqa: E402
from pixel.sample import (  # noqa: E402
    Condition,
    build_prefix,
    sample_codes,
)
from pixel.sampling import load_model  # noqa: E402
from pixel.tiers import TIERS  # noqa: E402


def unpack(values: np.ndarray, offsets: np.ndarray, index: int, shape) -> np.ndarray:
    begin, stop = int(offsets[index]), int(offsets[index + 1])
    return values[begin:stop].reshape(int(shape[0]), int(shape[1])).astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k-mj"))
    parser.add_argument("--eval-set", type=Path, default=Path("data/eval-set.npz"))
    parser.add_argument("--stage1", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--stage2", type=Path, default=Path("out/stage2/best.pt"))
    parser.add_argument("--count", type=int, default=None, help="只评测前多少条")
    parser.add_argument("--batch", type=int, default=4, help="每批处理多少张图")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overlap", type=int, default=0, help="是否做两起点重叠平均")
    parser.add_argument("--output", type=Path, default=None, help="把汇总写成 JSON")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    coarse_model, layout, meta, _ = load_model(args.stage1, device)
    fine_model, _, fine_meta, _ = load_model(args.stage2, device)
    palette = np.load(args.data / "palette.npy").astype(np.uint8)
    mapper = PaletteMapper(palette, meta["n_exact"], meta["uniform_bits"])
    margin = int(fine_meta.get("stage_two_margin", meta.get("stage_two_margin", 0)))
    unit = str(fine_meta.get("stage_two_unit", "block"))
    vocab = json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    word_index = {word: index for index, word in enumerate(vocab)}

    bundle = np.load(args.eval_set, allow_pickle=False)
    total = len(bundle["tiers"]) if args.count is None else min(args.count, len(bundle["tiers"]))
    print(f"评测 {total} 条，批 {args.batch}，边距 {margin}，重叠平均 {'开' if args.overlap else '关'}")

    metrics: dict[str, list[float]] = {
        "colour": [],
        "seam_v": [],
        "seam_h": [],
        "block_mean": [],
        "histogram": [],
    }
    produced_features: list[np.ndarray] = []
    reference_features: list[np.ndarray] = []

    for start in range(0, total, args.batch):
        stop = min(start + args.batch, total)
        prefixes, conditions, tiers, references = [], [], [], []
        for index in range(start, stop):
            tier = TIERS[int(bundle["tiers"][index])]
            words = [
                word_index[word]
                for word in str(bundle["tags"][index]).split()
                if word in word_index
            ]
            condition = Condition(words=words, tier=tier.index)
            prefixes.append(build_prefix(layout, condition))
            conditions.append(condition)
            tiers.append(tier)
            references.append(
                unpack(bundle["fine"], bundle["fine_offsets"], index, bundle["shapes"][index])
            )

        width = max(len(item) for item in prefixes)
        batch = torch.full((len(prefixes), width), layout.pad, dtype=torch.long)
        for row, item in enumerate(prefixes):
            batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))
        generated = sample_codes(
            coarse_model,
            batch.to(device),
            device,
            temperature=0.9,
            top_k=64,
            max_tokens=4 * max(tier.coarse_height * tier.coarse_width for tier in tiers),
            use_amp=True,
            generator=torch.Generator().manual_seed(args.seed),
            height=[tier.coarse_height for tier in tiers],
            width=[tier.coarse_width for tier in tiers],
        )
        coarses = [
            decode(piece, layout, tier.coarse_height, tier.coarse_width)
            for piece, tier in zip(generated, tiers, strict=True)
        ]

        images = refine(
            fine_model,
            layout,
            device,
            mapper,
            palette,
            tiers,
            conditions,
            coarses,
            margin,
            bool(args.overlap),
            args.seed,
            unit=unit,
        )

        for position, image in enumerate(images):
            reference = references[position][: image.shape[0], : image.shape[1]]
            metrics["colour"].append(mean_colour_distance(reference, image, palette))
            vertical, horizontal = seam_ratio(image, palette, tiers[position].block)
            metrics["seam_v"].append(vertical)
            metrics["seam_h"].append(horizontal)
            metrics["block_mean"].append(
                block_condition_distance(
                    image,
                    coarses[position],
                    tiers[position].block,
                    tiers[position].ratio,
                    palette,
                )
            )
            metrics["histogram"].append(histogram_distance(reference, image, palette))
            reference_features.append(to_rgb(reference, palette).ravel())
            produced_features.append(to_rgb(image, palette).ravel())

        print(f"  已评测 {stop}/{total}", flush=True)

    report = {name: summarise(values) for name, values in metrics.items()}
    if produced_features:
        height = min(item.shape[0] for item in produced_features)
        produced = np.stack([item[:height] for item in produced_features])
        reference = np.stack([item[:height] for item in reference_features])
        report["feature_distance"] = {
            "mean": feature_distance(
                projection_features(produced, seed=args.seed),
                projection_features(reference, seed=args.seed),
            )
        }

    print("\n指标")
    for name, values in report.items():
        if "median" in values:
            print(
                f"  {name:<16} 均值 {values['mean']:8.2f}  中位 {values['median']:8.2f}"
                f"  标准差 {values['std']:6.2f}  样本 {values['count']}"
            )
        else:
            print(f"  {name:<16} {values['mean']:.2f}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写出 {args.output}")


if __name__ == "__main__":
    main()
