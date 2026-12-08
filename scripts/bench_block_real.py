"""测量真实语料在各块边长下的阶段二序列长度。

前面的估算用粗略颜色索引做过一次，这里用真实调色板与真实档位复测，
因为插画的游程长度取决于调色板命中率，粗略索引会低估。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "src")

from pixel.convert import PixelizeOptions, pixelize  # noqa: E402
from pixel.palette import PaletteMapper  # noqa: E402
from pixel.tiers import tier_for_size  # noqa: E402
from pixel.tokens import TokenLayout  # noqa: E402
from pixel.twostage import encode_grid, split_blocks  # noqa: E402

DATASET = Path("data/illustration")
SAMPLES = 40


def main() -> None:
    meta = json.loads((Path("data/two-stage") / "meta.json").read_text())
    palette = np.load("data/two-stage/palette.npy")
    mapper = PaletteMapper(palette, meta["n_exact"], meta["uniform_bits"])
    layout = TokenLayout(n_color=len(palette), n_tag=meta["vocab_size"], n_grid=15)

    rows: list[dict] = []
    with (DATASET / "tags.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    rows = rows[:SAMPLES]

    print("长边分块数  每块 token（中位）  块数（中位）  全图 token（中位）")
    for parts in (8, 12, 16, 24):
        per_block: list[int] = []
        counts: list[int] = []
        totals: list[int] = []
        for row in rows:
            with Image.open(DATASET / "images" / f"{row['post_id']}.jpg") as handle:
                image = handle.convert("RGBA")
            tier = tier_for_size(*image.size)
            small = pixelize(image, PixelizeOptions(grid=max(tier.height, tier.width)))
            array = np.asarray(small)
            opaque = array[..., 3] > 0
            codes = np.zeros(array.shape[:2], dtype=np.int64)
            if opaque.any():
                codes[opaque] = mapper(array[opaque][:, :3].reshape(-1, 3)).reshape(-1) + 1
            coarse = codes[::4, ::4][: tier.coarse_height, : tier.coarse_width]
            block = max(tier.height, tier.width) // parts
            samples = split_blocks(codes, coarse, 4, block)
            lengths = [len(encode_grid(layout, item.fine)) for item in samples]
            per_block.append(int(np.median(lengths)))
            counts.append(len(samples))
            totals.append(sum(lengths))
        print(
            f"{parts:10d}  {int(np.median(per_block)):18d}  {int(np.median(counts)):12d}"
            f"  {int(np.median(totals)):16d}"
        )


if __name__ == "__main__":
    main()
