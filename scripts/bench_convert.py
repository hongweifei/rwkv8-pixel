"""测量像素化的保真度与速度。

保真度的判据是：把像素化结果放大回原图尺寸后，与原图的差异。这正是衡量
「忠实还原」的直接指标。同时记录转换耗时。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "src")

from pixel.convert import PixelizeOptions, pixelize  # noqa: E402

DATASET = Path("C:/Projects/rwkv8-anima/data/dataset")
ROUNDS = 60


def fidelity(original: Image.Image, small: Image.Image) -> tuple[float, float]:
    """把像素化结果放大回原尺寸，返回 (RMSE, PSNR)。"""
    restored = small.convert("RGB").resize(original.size, Image.NEAREST)
    left = np.asarray(original.convert("RGB"), dtype=np.float32)
    right = np.asarray(restored, dtype=np.float32)
    rmse = float(np.sqrt(((left - right) ** 2).mean()))
    psnr = 20 * np.log10(255 / rmse) if rmse > 0 else float("inf")
    return rmse, psnr


def main() -> None:
    rows = [json.loads(line) for line in (DATASET / "tags.jsonl").open() if line.strip()][:ROUNDS]
    images = [Image.open(DATASET / "images" / f"{row['post_id']}.jpg") for row in rows]

    print("网格   锐化   平均RMSE  平均PSNR   耗时/张")
    for grid in (64, 128, 192, 256):
        for sharpen in (0.0, 1.0):
            options = PixelizeOptions(grid=grid, sharpen=sharpen, colors=0)
            pixelize(images[0], options)
            started = time.perf_counter()
            outputs = [pixelize(image, options) for image in images]
            elapsed = (time.perf_counter() - started) / len(images)

            scores = [fidelity(image, out) for image, out in zip(images, outputs, strict=True)]
            rmse = sum(item[0] for item in scores) / len(scores)
            psnr = sum(item[1] for item in scores) / len(scores)
            print(f"{grid:4d}  {sharpen:.1f}   {rmse:8.2f}  {psnr:8.2f}  {elapsed * 1000:7.2f}ms")


if __name__ == "__main__":
    main()
