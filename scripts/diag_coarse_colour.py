"""统计细网格像素与它所在粗格子的颜色距离。

若绝大多数细像素落在粗格颜色的邻域内，生成时就可以把候选色限制在邻域里，
块间跳变会被直接消掉。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pixel.convert import PixelizeOptions, pixelize
from pixel.data.prepare import _Encoder
from pixel.palette import PaletteMapper
from pixel.tiers import tiers_for_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--images", type=Path, default=Path("data/illustration"))
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()

    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    palette = np.load(args.data / "palette.npy").astype(np.float32)
    mapper = PaletteMapper(palette, meta["n_exact"], meta["uniform_bits"])

    entries: list[dict] = []
    with (args.images / "tags.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                entries.append(json.loads(line))

    distances: list[np.ndarray] = []
    for entry in entries[: args.count]:
        with Image.open(args.images / "images" / f"{entry['post_id']}.jpg") as handle:
            original = handle.convert("RGBA")
        for tier in tiers_for_size(*original.size):
            small = pixelize(original, PixelizeOptions(size=(tier.width, tier.height)))
            fine = _Encoder._codes(small, mapper, tier.width, tier.height)
            coarse = _Encoder._downsample(fine, tier.coarse_height, tier.coarse_width)

            ratio_y = tier.height // tier.coarse_height
            ratio_x = tier.width // tier.coarse_width
            spread = np.repeat(np.repeat(coarse, ratio_y, axis=0), ratio_x, axis=1)
            spread = spread[: tier.height, : tier.width]

            opaque = (fine > 0) & (spread > 0)
            if not opaque.any():
                continue
            fine_rgb = palette[fine[opaque] - 1]
            coarse_rgb = palette[spread[opaque] - 1]
            distances.append(np.linalg.norm(fine_rgb - coarse_rgb, axis=1))

    all_distance = np.concatenate(distances)
    print(f"细像素样本 {len(all_distance):,} 个")
    print(f"与所在粗格颜色的距离：中位 {np.median(all_distance):.1f}，均值 {all_distance.mean():.1f}")
    for threshold in (16, 32, 48, 64, 96, 128):
        print(f"  小于 {threshold:3d} 的比例 {float((all_distance < threshold).mean()):.3f}")

    # 对照：随机取两个调色板颜色的距离
    rng = np.random.default_rng(0)
    baseline = np.linalg.norm(
        palette[rng.integers(0, len(palette), 200000)] - palette[rng.integers(0, len(palette), 200000)],
        axis=1,
    )
    print(f"随机两色距离：中位 {np.median(baseline):.1f}")


if __name__ == "__main__":
    main()
