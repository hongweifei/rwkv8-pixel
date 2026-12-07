"""测量插画在各档位下按不同块边长切分时的序列长度。

阶段二的块长必须落在编译能生效的区间，同时块数不宜过多。这里给出块边长与
序列长度的关系，用于确定每个档位的块边长。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from PIL import Image  # noqa: E402

from pixel.convert import PixelizeOptions, pixelize  # noqa: E402
from pixel.tiers import tier_for_size  # noqa: E402
from pixel.tokens import TokenLayout  # noqa: E402
from pixel.twostage import encode_grid  # noqa: E402

DATASET = Path("../anima/data/dataset")
SAMPLES = 30


def main() -> None:
    rows: list[dict] = []
    with (DATASET / "tags.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    rows = rows[:SAMPLES]

    layout = TokenLayout(n_color=16384 + 4096, n_tag=4000, n_grid=15)
    # 用粗略的颜色索引代替真实调色板，只关心游程结构
    from pixel.palette import PaletteMapper

    rng = np.random.default_rng(0)
    palette = rng.integers(0, 256, (2048, 3)).astype(np.uint8)
    mapper = PaletteMapper(palette, len(palette), 4)

    print("档位  网格      块边长  每块 token  块数  全图 token")
    for block_divisor in (4, 8):
        for row in rows[:6]:
            image = Image.open(DATASET / "images" / f"{row['post_id']}.jpg")
            tier = tier_for_size(*image.size)
            block = max(tier.height, tier.width) // block_divisor
            small = pixelize(image, PixelizeOptions(grid=max(tier.height, tier.width)))
            pixels = np.asarray(small)
            opaque = pixels[..., 3] > 0
            codes = np.zeros(pixels.shape[:2], dtype=np.int64)
            if opaque.any():
                codes[opaque] = mapper(pixels[opaque][:, :3].reshape(-1, 3)).reshape(-1) + 1

            pieces = []
            for top in range(0, codes.shape[0], block):
                for left in range(0, codes.shape[1], block):
                    pieces.append(codes[top : top + block, left : left + block])
            lengths = [len(encode_grid(layout, piece)) for piece in pieces]
            print(
                f"{tier.index:4d}  {tier.height:3d}x{tier.width:<3d}  {block:6d}  "
                f"{np.median(lengths):10.0f}  {len(pieces):4d}  {sum(lengths):10d}"
            )


if __name__ == "__main__":
    main()
