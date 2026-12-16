"""把一组留出的插画固定成评测集。

训练用前十万张，评测用其后的图，两者不重叠。每张按源尺寸进入对应档位，转成像素画
后量化到评测用的调色板，并记下它的粗图与描述词。产物只存下标网格与描述词，
评测时按同一套条件重新生成即可。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "src")

from pixel.convert import PixelizeOptions, pixelize  # noqa: E402
from pixel.data.prepare import MAX_TAGS, _Encoder, tokenize_tags  # noqa: E402
from pixel.palette import PaletteMapper  # noqa: E402
from pixel.tiers import tiers_for_size  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=Path("data/illustration"))
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k-mj"))
    parser.add_argument("--output", type=Path, default=Path("data/eval-set.npz"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--skip", type=int, default=100000, help="跳过多少张训练用图")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    palette = np.load(args.data / "palette.npy").astype(np.uint8)
    mapper = PaletteMapper(palette, meta["n_exact"], meta["uniform_bits"])

    entries: list[dict] = []
    with (args.images / "tags.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                entries.append(json.loads(line))
    candidates = entries[args.skip :]
    picks = np.random.default_rng(args.seed).choice(
        len(candidates), size=min(args.count, len(candidates)), replace=False
    )

    fine_grids: list[np.ndarray] = []
    coarse_grids: list[np.ndarray] = []
    shapes: list[tuple[int, int]] = []
    coarse_shapes: list[tuple[int, int]] = []
    tiers: list[int] = []
    tags: list[str] = []
    for pick in picks:
        entry = candidates[int(pick)]
        with Image.open(args.images / "images" / f"{entry['post_id']}.jpg") as handle:
            original = handle.convert("RGBA")
        chosen = tiers_for_size(*original.size)
        tier = chosen[0]
        small = pixelize(original, PixelizeOptions(size=(tier.width, tier.height)))
        array = np.asarray(small)
        values = array[..., :3].reshape(-1, 3).astype(np.uint8)
        # 与训练数据同一套映射：下标加一，零号留给透明
        codes = mapper(values).reshape(tier.height, tier.width).astype(np.int64) + 1
        grid = codes
        coarse = _Encoder._downsample(grid, tier.coarse_height, tier.coarse_width)

        fine_grids.append(grid.astype(np.int32).ravel())
        coarse_grids.append(coarse.astype(np.int32).ravel())
        shapes.append((tier.height, tier.width))
        coarse_shapes.append((tier.coarse_height, tier.coarse_width))
        tiers.append(tier.index)
        raw = entry["tags"]
        text = " ".join(str(item) for item in raw) if isinstance(raw, list) else str(raw)
        tags.append(" ".join(tokenize_tags(text)[:MAX_TAGS]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        fine=np.concatenate(fine_grids),
        fine_offsets=np.cumsum([0, *[len(item) for item in fine_grids]]).astype(np.int64),
        coarse=np.concatenate(coarse_grids),
        coarse_offsets=np.cumsum([0, *[len(item) for item in coarse_grids]]).astype(np.int64),
        shapes=np.asarray(shapes, dtype=np.int64),
        coarse_shapes=np.asarray(coarse_shapes, dtype=np.int64),
        tiers=np.asarray(tiers, dtype=np.int64),
        tags=np.asarray(tags),
        skip=np.asarray([args.skip], dtype=np.int64),
    )
    print(f"已写出 {args.output}：{len(tags)} 条，来自第 {args.skip} 张之后的留出图")
    print(f"  档位分布 {np.bincount(np.asarray(tiers)).tolist()}")


if __name__ == "__main__":
    main()
