"""分辨率档位测试：倍率检测、档位映射与居中放大。"""

from __future__ import annotations

import numpy as np
import pytest

from pixel.tiers import (
    GRID_SIZES,
    Tier,
    crop_to_content,
    detect_pixel_scale,
    fit_to_tier,
    grid_to_tier,
    native_pixels,
    tier_for,
)


def _upscale(native: np.ndarray, factor: int, canvas: int = 64) -> np.ndarray:
    """把原生图整数倍放大后居中贴到画布上，与 AMBER 的做法一致。"""
    scaled = np.repeat(np.repeat(native, factor, axis=0), factor, axis=1)
    out = np.zeros((canvas, canvas), dtype=native.dtype)
    top = (canvas - scaled.shape[0]) // 2
    left = (canvas - scaled.shape[1]) // 2
    out[top : top + scaled.shape[0], left : left + scaled.shape[1]] = scaled
    return out


def test_crop_to_content_removes_border() -> None:
    pixels = np.zeros((8, 8), dtype=np.int64)
    pixels[2:6, 3:7] = 5
    cropped = crop_to_content(pixels)
    assert cropped.shape == (4, 4)
    assert (cropped == 5).all()


def test_crop_empty_image_stays_empty() -> None:
    pixels = np.zeros((8, 8), dtype=np.int64)
    assert crop_to_content(pixels).shape == (8, 8)


def _textured_native(size: int, seed: int = 0) -> np.ndarray:
    """造一张有真实纹理的原生图：相邻像素几乎都不同色，倍率才有唯一解。

    只用一两个颜色的图在每个倍率下块内都同色，检测必然报最大值，
    因此这里让每个美术像素取不同下标。
    """
    rng = np.random.default_rng(seed)
    native = rng.integers(1, 60, size=(size, size)).astype(np.int64)
    # 保证没有相邻同色，否则会出现本不存在的更小周期
    for row in range(size):
        for col in range(1, size):
            if native[row, col] == native[row, col - 1]:
                native[row, col] = (native[row, col] % 59) + 1
    return native


@pytest.mark.parametrize("factor", [2, 3, 4, 5, 6, 8])
def test_detect_scale_of_upscaled_native(factor: int) -> None:
    """整数倍放大、四周留白的带纹理图必须量出正确的倍率。"""
    native = _textured_native(64 // factor)
    canvas = _upscale(native, factor)
    assert detect_pixel_scale(canvas) == factor


def test_detect_scale_prefers_largest() -> None:
    """四倍放大的图在每个 2×2 块内也同色，必须报 4 而不是 2。"""
    native = _textured_native(16, seed=3)
    canvas = _upscale(native, 4)
    assert detect_pixel_scale(canvas) == 4


def test_detect_scale_of_native_canvas() -> None:
    """没有放大、内容随机的图应报 1。"""
    rng = np.random.default_rng(0)
    pixels = rng.integers(1, 20, size=(32, 32))
    assert detect_pixel_scale(pixels) == 1


def test_detect_scale_tolerates_single_pixel_noise() -> None:
    """边缘一处单像素差异不应破坏倍率判定。"""
    native = _textured_native(16, seed=5)
    canvas = _upscale(native, 4)
    canvas[33, 33] = 99
    assert detect_pixel_scale(canvas) == 4


@pytest.mark.parametrize(
    ("scale", "grid"),
    [(8, 16), (5, 16), (4, 16), (3, 32), (2, 32), (1, 64)],
)
def test_tier_for_maps_native_size(scale: int, grid: int) -> None:
    assert tier_for(scale).grid == grid


def test_tier_for_clamps_large() -> None:
    # 倍率 1 时原生 64，正好是最大档
    assert tier_for(1).grid == GRID_SIZES[-1]


def test_native_pixels_takes_first_of_each_block() -> None:
    pixels = np.array([[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]], dtype=np.int64)
    native = native_pixels(pixels, 2)
    np.testing.assert_array_equal(native, np.array([[1, 2], [3, 4]]))


def test_native_pixels_noop_at_scale_one() -> None:
    pixels = np.arange(16, dtype=np.int64).reshape(4, 4)
    np.testing.assert_array_equal(native_pixels(pixels, 1), pixels)


def test_fit_to_tier_centres_and_scales() -> None:
    native = np.ones((8, 8), dtype=np.int64)
    tier = Tier(index=1, grid=32)
    out = fit_to_tier(native, tier)
    assert out.shape == (32, 32)
    # 8→32 是 4 倍，放大后正好填满
    assert (out == 1).all()


def test_fit_to_tier_leaves_transparent_border() -> None:
    native = np.ones((7, 7), dtype=np.int64)
    tier = Tier(index=1, grid=32)
    out = fit_to_tier(native, tier)
    # 7 放大 4 倍是 28，四周各留 2 像素
    assert out[0].sum() == 0
    assert out[2, 2] == 1
    assert (out == 1).sum() == 28 * 28


def test_fit_to_tier_crops_oversized() -> None:
    native = np.ones((40, 40), dtype=np.int64)
    tier = Tier(index=0, grid=16)
    out = fit_to_tier(native, tier)
    assert out.shape == (16, 16)


def test_grid_to_tier_roundtrip_preserves_content() -> None:
    """64 画布上的放大图，转成 16 档后内容应保持形状与居中。"""
    native = _textured_native(16, seed=7)
    canvas = _upscale(native, 4)
    out = grid_to_tier(canvas, Tier(index=0, grid=16))
    assert out.shape == (16, 16)
    np.testing.assert_array_equal(out, native)


def test_grid_to_tier_empty_is_blank() -> None:
    out = grid_to_tier(np.zeros((64, 64), dtype=np.int64), Tier(index=2, grid=64))
    assert out.shape == (64, 64)
    assert not out.any()
