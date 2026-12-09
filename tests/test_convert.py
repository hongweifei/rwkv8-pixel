"""转换器测试：尺寸、保真度与不破坏原图信息。"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pixel.convert import PixelizeOptions, _quantize, pixelize


def _gradient(width: int = 576, height: int = 576) -> Image.Image:
    """造一张平滑渐变图，便于判断降采样是否保持结构。"""
    x = np.linspace(0, 255, width, dtype=np.float32)
    y = np.linspace(0, 255, height, dtype=np.float32)
    red = np.tile(x, (height, 1))
    green = np.tile(y[:, None], (1, width))
    blue = (red + green) / 2
    pixels = np.stack([red, green, blue, np.full_like(red, 255)], axis=2)
    return Image.fromarray(pixels.astype(np.uint8), mode="RGBA")


@pytest.mark.parametrize(("width", "height", "grid", "expected"), [
    (576, 576, 256, (256, 256)),
    (576, 432, 256, (256, 192)),
    (432, 576, 256, (192, 256)),
    (100, 50, 64, (64, 32)),
])
def test_target_size_keeps_aspect(width: int, height: int, grid: int, expected: tuple[int, int]) -> None:
    out = pixelize(Image.new("RGBA", (width, height), (10, 20, 30, 255)), PixelizeOptions(grid=grid))
    assert out.size == expected


def test_output_is_rgba() -> None:
    out = pixelize(Image.new("RGB", (128, 128), (1, 2, 3)), PixelizeOptions(grid=64))
    assert out.mode == "RGBA"


def test_explicit_size_overrides_grid() -> None:
    """给出 size 时按该尺寸一步缩到位，不再按长边对齐。"""
    source = _gradient(576, 356)
    out = pixelize(source, PixelizeOptions(size=(256, 192)))
    assert out.size == (256, 192)


def test_explicit_size_avoids_second_resample() -> None:
    """一步缩放的保真度高于先按长边对齐再缩。

    先按长边对齐时短边会算成 158，再缩到 192 就成了放大，插值出原图没有的像素。
    """
    source = _gradient(576, 356)
    direct = pixelize(source, PixelizeOptions(size=(256, 192)))
    two_step = pixelize(source, PixelizeOptions(grid=256)).resize(
        (256, 192), Image.BOX
    )

    truth = np.asarray(source.convert("RGB").resize((256, 192), Image.BOX), dtype=np.float32)
    direct_error = float(np.sqrt(((np.asarray(direct.convert("RGB"), dtype=np.float32) - truth) ** 2).mean()))
    two_step_error = float(np.sqrt(((np.asarray(two_step.convert("RGB"), dtype=np.float32) - truth) ** 2).mean()))
    assert direct_error <= two_step_error + 1e-6, (
        f"一步缩放误差 {direct_error:.2f} 高于两步的 {two_step_error:.2f}"
    )


def test_solid_colour_is_preserved() -> None:
    """纯色图降采样后颜色不变，缩放与重采样不引入偏差。"""
    out = pixelize(Image.new("RGBA", (512, 512), (37, 149, 203, 255)), PixelizeOptions(grid=128))
    pixels = np.asarray(out)
    assert (pixels[..., 0] == 37).all()
    assert (pixels[..., 1] == 149).all()
    assert (pixels[..., 2] == 203).all()


def test_downsampling_matches_area_average() -> None:
    """4×4 块降采样应得到块内均值，验证用的是面积平均而非双线性。"""
    block = np.zeros((4, 4, 4), dtype=np.uint8)
    block[..., 3] = 255
    block[:2, :, :3] = 100
    block[2:, :, :3] = 200
    source = Image.fromarray(block, mode="RGBA")
    out = pixelize(source, PixelizeOptions(grid=1, sharpen=0.0))
    value = int(np.asarray(out)[0, 0, 0])
    assert value == 150, f"块内均值应为 150，实际 {value}"


def test_zero_size_rejected() -> None:
    with pytest.raises(ValueError, match="尺寸"):
        pixelize(Image.new("RGBA", (0, 10)), PixelizeOptions())


def test_quantize_reduces_colour_count() -> None:
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (2000, 3)).astype(np.uint8)
    out = _quantize(pixels, 16)
    assert len(np.unique(out, axis=0)) <= 16


def test_quantize_stays_close() -> None:
    """量化误差必须落在合理范围，反映的是就近取代表色而非错配。"""
    rng = np.random.default_rng(1)
    pixels = rng.integers(0, 256, (4000, 3)).astype(np.uint8)
    out = _quantize(pixels, 64)
    error = np.abs(pixels.astype(np.int32) - out.astype(np.int32))
    assert error.mean() < 30, f"平均通道误差 {error.mean():.1f} 过大"


def test_quantize_disabled_keeps_pixels() -> None:
    rng = np.random.default_rng(2)
    pixels = rng.integers(0, 256, (64, 64, 4)).astype(np.uint8)
    pixels[..., 3] = 255
    out = pixelize(Image.fromarray(pixels, mode="RGBA"), PixelizeOptions(grid=64, colors=0))
    np.testing.assert_array_equal(np.asarray(out), pixels)
