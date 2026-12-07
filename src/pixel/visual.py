"""图像拼版与写出，供训练预览与采样脚本共用。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def grid_image(images: list[np.ndarray], path: Path, columns: int = 4, scale: int = 2, gap: int = 4) -> None:
    """把若干张 RGBA 图拼成一张网格图，透明处用棋盘底衬托。"""
    if not images:
        raise ValueError("没有可拼的图像")
    height, width = images[0].shape[:2]
    rows = (len(images) + columns - 1) // columns
    canvas = np.zeros(
        (rows * height + (rows - 1) * gap, columns * width + (columns - 1) * gap, 4), dtype=np.uint8
    )
    # 棋盘底：透明像素在黑色背景上看不见，垫一层灰色方格才能判断轮廓
    tile = 8
    checker = ((np.arange(canvas.shape[0])[:, None] // tile + np.arange(canvas.shape[1])[None, :] // tile) % 2)
    canvas[..., :3] = np.where(checker[..., None] == 0, 48, 72).astype(np.uint8)
    canvas[..., 3] = 255
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        top = row * (height + gap)
        left = column * (width + gap)
        block = image
        alpha = block[..., 3:4].astype(np.float32) / 255.0
        base = canvas[top : top + height, left : left + width, :3].astype(np.float32)
        canvas[top : top + height, left : left + width, :3] = (
            block[..., :3].astype(np.float32) * alpha + base * (1 - alpha)
        ).round().astype(np.uint8)
    if scale > 1:
        canvas = np.repeat(np.repeat(canvas, scale, axis=0), scale, axis=1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)


def save_png(image: np.ndarray, path: Path, scale: int = 1) -> None:
    if scale > 1:
        image = np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def side_by_side(pairs: list[tuple[np.ndarray, np.ndarray]], path: Path, scale: int = 2) -> None:
    """把若干组 (左, 右) 图并排拼图，用于对照重建与生成结果。"""
    flat: list[np.ndarray] = []
    for left, right in pairs:
        flat.extend((left, right))
    grid_image(flat, path, columns=len(pairs) * 2, scale=scale)
