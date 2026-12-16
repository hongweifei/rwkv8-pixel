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
from pixel.runs import decode_rows, parse_rows  # noqa: E402
from pixel.sample import (  # noqa: E402
    Condition,
    build_prefix,
    build_prefix_stage_two,
    sample_codes,
)
from pixel.sampling import load_model  # noqa: E402
from pixel.tiers import TIERS  # noqa: E402
from pixel.twostage import (  # noqa: E402
    StageTwoSample,
    assemble,
    block_origins,
    coarse_region,
    encode_grid,
)


def decode(sequence, layout, height: int, width: int) -> np.ndarray:
    parsed = parse_rows(sequence, layout.n_color, layout.max_run, layout.width_start)
    grid = decode_rows(parsed[:height], width)
    if grid.shape != (height, width):
        grid = np.pad(
            grid, ((0, height - grid.shape[0]), (0, width - grid.shape[1])), mode="constant"
        )
    return grid


def unpack(values: np.ndarray, offsets: np.ndarray, index: int, shape) -> np.ndarray:
    begin, stop = int(offsets[index]), int(offsets[index + 1])
    return values[begin:stop].reshape(int(shape[0]), int(shape[1])).astype(np.int64)


def refine(
    model,
    layout,
    device,
    mapper,
    palette,
    tiers,
    conditions,
    coarses,
    margin,
    overlap: bool,
    seed: int,
    chunk: int = 64,
) -> list[np.ndarray]:
    """把一批图的全部块汇成一次生成，按起点各拼一张后取平均。"""
    origins = [(0, 0)]
    if overlap:
        origins.append((tiers[0].block // 2, tiers[0].block // 2))

    rendered: list[list[np.ndarray]] = []
    for origin in origins:
        blocks: list[tuple[int, StageTwoSample]] = []
        for position, tier in enumerate(tiers):
            for top, left in block_origins(tier.height, tier.width, tier.block, origin):
                region = coarse_region(
                    coarses[position], top, left, tier.block, tier.ratio, margin
                )
                blocks.append(
                    (
                        position,
                        StageTwoSample(
                            coarse=region,
                            fine=np.zeros((0, 0), dtype=np.int64),
                            origin=(top, left),
                        ),
                    )
                )

        finished: list[StageTwoSample] = []
        for offset in range(0, len(blocks), chunk):
            piece_list = blocks[offset : offset + chunk]
            prefixes, sizes = [], []
            for position, item in piece_list:
                tier = tiers[position]
                prefixes.append(
                    build_prefix_stage_two(
                        layout, conditions[position], encode_grid(layout, item.coarse)
                    )
                )
                sizes.append(
                    (
                        min(tier.block, tier.height - item.origin[0]),
                        min(tier.block, tier.width - item.origin[1]),
                    )
                )
            width = max(len(item) for item in prefixes)
            batch = torch.full((len(prefixes), width), layout.pad, dtype=torch.long)
            for row, item in enumerate(prefixes):
                batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))
            produced = sample_codes(
                model,
                batch.to(device),
                device,
                temperature=0.9,
                top_k=64,
                max_tokens=6 * max(rows * cols for rows, cols in sizes),
                use_amp=True,
                generator=torch.Generator().manual_seed(seed),
                height=[rows for rows, _ in sizes],
                width=[cols for _, cols in sizes],
            )
            for (_, item), piece, (rows, cols) in zip(piece_list, produced, sizes, strict=True):
                finished.append(
                    StageTwoSample(
                        coarse=item.coarse,
                        fine=decode(piece, layout, rows, cols),
                        origin=item.origin,
                    )
                )

        images = []
        cursor = 0
        for position, tier in enumerate(tiers):
            count = len(block_origins(tier.height, tier.width, tier.block, origin))
            images.append(assemble(tier.height, tier.width, finished[cursor : cursor + count]))
            cursor += count
        rendered.append(images)

    if len(rendered) == 1:
        return rendered[0]

    # 重叠平均在 RGB 空间做，再映回最近的调色板颜色
    blended: list[np.ndarray] = []
    for first, second in zip(rendered[0], rendered[1], strict=True):
        left = to_rgb(first, palette)
        right = to_rgb(second, palette)
        average = ((left + right) / 2.0).round().clip(0, 255).astype(np.uint8)
        codes = mapper(average.reshape(-1, 3)).reshape(average.shape[:2]) + 1
        codes[first == 0] = 0
        blended.append(codes.astype(np.int64))
    return blended


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k-mj"))
    parser.add_argument("--eval-set", type=Path, default=Path("data/eval-set.npz"))
    parser.add_argument("--stage1", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--stage2", type=Path, default=Path("out/stage2/best.pt"))
    parser.add_argument("--count", type=int, default=None, help="只评测前多少条")
    parser.add_argument("--batch", type=int, default=4, help="每批处理多少张图")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overlap", type=int, default=1, help="是否做两起点重叠平均")
    parser.add_argument("--output", type=Path, default=None, help="把汇总写成 JSON")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    coarse_model, layout, meta, _ = load_model(args.stage1, device)
    fine_model, _, _, _ = load_model(args.stage2, device)
    palette = np.load(args.data / "palette.npy").astype(np.uint8)
    mapper = PaletteMapper(palette, meta["n_exact"], meta["uniform_bits"])
    margin = int(meta.get("stage_two_margin", 0))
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
