"""拼版与写出的测试。

各档位的宽高比不同，同一批里的图像尺寸可能不一致，拼版要按每张图的实际尺寸放置。
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pixel.visual import grid_image, save_png, side_by_side


def _tile(height: int, width: int, value: int = 200) -> np.ndarray:
    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[..., :3] = value
    image[..., 3] = 255
    return image


def test_grid_image_accepts_mixed_sizes(tmp_path) -> None:
    """同批图像尺寸不同时按各自实际尺寸放置，不报广播错误。"""
    images = [_tile(192, 192), _tile(192, 144), _tile(144, 192), _tile(64, 48)]
    path = tmp_path / "grid.png"
    grid_image(images, path, columns=2)
    assert path.exists()
    with Image.open(path) as written:
        # 单元格取批内最大尺寸，两列两行，另加间隔
        assert written.size == (192 * 2 + 4, 192 * 2 + 4)


def test_grid_image_fills_checker_background(tmp_path) -> None:
    """全透明的图不应留下纯黑区域，棋盘底要覆盖整块。"""
    transparent = np.zeros((32, 32, 4), dtype=np.uint8)
    path = tmp_path / "blank.png"
    grid_image([transparent], path)
    with Image.open(path) as written:
        array = np.asarray(written.convert("RGB"))
    values = np.unique(array)
    assert set(values.tolist()) <= {48, 72}
    assert len(values) == 2


def test_grid_image_composites_alpha(tmp_path) -> None:
    """半透明像素要与棋盘底混合，而不是直接写入原色。"""
    image = np.zeros((16, 16, 4), dtype=np.uint8)
    image[..., :3] = 255
    image[..., 3] = 128
    path = tmp_path / "alpha.png"
    grid_image([image], path)
    with Image.open(path) as written:
        array = np.asarray(written.convert("RGB"))
    # 混合结果落在原色与底色之间，不会是纯白也不会是纯底色
    assert array.max() < 255
    assert array.max() > 72


def test_grid_image_single_tile_has_no_gap(tmp_path) -> None:
    path = tmp_path / "one.png"
    grid_image([_tile(10, 12)], path)
    with Image.open(path) as written:
        assert written.size == (12, 10)


def test_grid_image_rejects_empty(tmp_path) -> None:
    with pytest.raises(ValueError, match="没有可拼的图像"):
        grid_image([], tmp_path / "none.png")


def test_save_png_scales_by_integer(tmp_path) -> None:
    image = _tile(8, 6)
    path = tmp_path / "scaled.png"
    save_png(image, path, scale=3)
    with Image.open(path) as written:
        assert written.size == (18, 24)


def test_side_by_side_keeps_pairs_on_one_row(tmp_path) -> None:
    pairs = [(_tile(20, 20), _tile(20, 20, 100)), (_tile(20, 20), _tile(20, 20, 50))]
    path = tmp_path / "pairs.png"
    side_by_side(pairs, path)
    with Image.open(path) as written:
        assert written.size == (20 * 4 + 4 * 3, 20)
