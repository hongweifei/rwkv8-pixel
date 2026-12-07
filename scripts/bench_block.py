"""测量 256 网格下按块切分时的 token 数，为阶段二定块大小。

块太小会丢失跨块的形状一致性，块太大则序列变长、编译与显存成本上升。
这里给出各块边长对应的 token 数与块数，供设计取舍。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "src")

from pixel.convert import PixelizeOptions, pixelize  # noqa: E402
from pixel.runs import encode_image  # noqa: E402

DATASET = Path("../anima/data/dataset")
GRID = 256
SAMPLES = 40


def block_tokens(codes: np.ndarray, block: int) -> int:
    """把网格切成 ``block`` 见方的块，统计全部块的游程 token 数。"""
    height, width = codes.shape
    total = 0
    for top in range(0, height - block + 1, block):
        for left in range(0, width - block + 1, block):
            piece = codes[top : top + block, left : left + block]
            total += sum(len(line) + 1 for line in encode_image(piece, 4096, 64))
    return total


def main() -> None:
    rows: list[dict] = []
    with (DATASET / "tags.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    rows = rows[:SAMPLES]

    grids: list[np.ndarray] = []
    for row in rows:
        image = Image.open(DATASET / "images" / f"{row['post_id']}.jpg")
        small = pixelize(image, PixelizeOptions(grid=GRID))
        pixels = np.asarray(small)
        # 用粗略的颜色索引代替真实调色板，只看游程结构
        codes = (
            (pixels[..., 0].astype(np.int64) >> 4) * 256
            + (pixels[..., 1].astype(np.int64) >> 4) * 16
            + (pixels[..., 2].astype(np.int64) >> 4)
        )
        grids.append(codes)

    print("块边长   每块 token   块数   全图 token")
    for block in (16, 32, 48, 64, 96, 128):
        per = [block_tokens(codes, block) for codes in grids]
        count = (GRID // block) ** 2 if GRID % block == 0 else 0
        median = float(np.median(per))
        print(f"{block:5d}  {median:11.0f}  {count:6d}  {median:9.0f}")


if __name__ == "__main__":
    main()
