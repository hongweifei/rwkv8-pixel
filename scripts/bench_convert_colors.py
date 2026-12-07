"""测量颜色量化对保真度的影响，为调色板容量定档。

在 256 网格、关闭锐化的前提下，逐档增大每图颜色上限，记录 RMSE 与 PSNR，
判断全局调色板需要多大容量才不会成为误差主项。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "src")

from pixel.convert import PixelizeOptions, pixelize  # noqa: E402

DATASET = Path("../anima/data/dataset")
ROUNDS = 40
GRID = 256


def fidelity(original: Image.Image, small: Image.Image) -> tuple[float, float]:
    """把像素化结果放大回原尺寸，返回 (RMSE, PSNR)。"""
    restored = small.convert("RGB").resize(original.size, Image.NEAREST)
    left = np.asarray(original.convert("RGB"), dtype=np.float32)
    right = np.asarray(restored, dtype=np.float32)
    rmse = float(np.sqrt(((left - right) ** 2).mean()))
    return rmse, (20 * np.log10(255 / rmse) if rmse > 0 else float("inf"))


def main() -> None:
    rows = [json.loads(line) for line in (DATASET / "tags.jsonl").open() if line.strip()][:ROUNDS]
    images = [Image.open(DATASET / "images" / f"{row['post_id']}.jpg") for row in rows]

    print("颜色上限    平均RMSE  平均PSNR")
    for colors in (0, 16, 32, 64, 128, 256):
        options = PixelizeOptions(grid=GRID, colors=colors)
        outputs = [pixelize(image, options) for image in images]
        scores = [fidelity(image, out) for image, out in zip(images, outputs, strict=True)]
        rmse = sum(item[0] for item in scores) / len(scores)
        psnr = sum(item[1] for item in scores) / len(scores)
        label = "不量化" if colors == 0 else str(colors)
        print(f"{label:>8s}  {rmse:9.2f}  {psnr:8.2f}")


if __name__ == "__main__":
    main()
