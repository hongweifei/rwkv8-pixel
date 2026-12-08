"""调色板的测试：映射精度、容量校验与色彩空间覆盖。"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from pixel.palette import (
    UNIFORM_BITS,
    PaletteMapper,
    palette_from_counts,
    uniform_grid,
)


def test_uniform_grid_covers_cube() -> None:
    grid = uniform_grid(2)
    assert grid.shape == (64, 3)
    assert grid.min() > 0
    assert grid.max() < 255


def test_palette_from_counts_shape() -> None:
    counts = Counter({(255 << 16): 10, (255 << 8): 5, 255: 1})
    palette = palette_from_counts(counts, n_exact=3, bits=2)
    # 精确段 3 色 + 2 bit 均匀段 64 色
    assert palette.shape == (3 + 64, 3)


def test_palette_from_counts_rejects_insufficient_colors() -> None:
    with pytest.raises(ValueError, match="精确色"):
        palette_from_counts(Counter({1: 1}), n_exact=10, bits=2)


def test_palette_spreads_across_brightness() -> None:
    """近白色高频时，调色板仍要覆盖暗部与中间调。

    插画背景是大面积白色，实测全部高频色里亮度 192 以上的占 65.5%，
    前 1024 色里 271 个的三通道都超过 240。按纯频次取色会让模型把
    「高频 token」学成一片白，生成空白色块。
    """
    rng = np.random.default_rng(0)
    counts: Counter[int] = Counter()
    # 近白色高频，权重远高于其他颜色
    for _ in range(200):
        red = 248 + int(rng.integers(0, 8))
        green = 248 + int(rng.integers(0, 8))
        counts[(red << 16) | (green << 8) | 255] = int(rng.integers(50_000, 200_000))
    # 暗部与中间调，数量多但权重低
    for _ in range(3000):
        red, green, blue = (int(value) for value in rng.integers(0, 256, 3))
        counts[(red << 16) | (green << 8) | blue] = int(rng.integers(1, 200))

    palette = palette_from_counts(counts, n_exact=1024, bits=2)
    exact = palette[:1024].astype(np.float32)
    luminance = exact.mean(axis=1)
    bright = (luminance > 224).mean()
    dark = (luminance < 128).mean()
    assert bright < 0.35, f"高亮色占比 {bright:.2f}，调色板仍挤在白端"
    assert dark > 0.10, f"暗部占比 {dark:.2f}，暗部被挤掉"


def test_palette_front_section_covers_all_brightness() -> None:
    """前段下标要覆盖各亮度层，不能某一层独占。

    模型倾向于取低下标 token，若某一层整体排在最前，生成结果会偏向该层色调。
    """
    rng = np.random.default_rng(5)
    counts: Counter[int] = Counter()
    for _ in range(3000):
        red, green, blue = (int(value) for value in rng.integers(0, 256, 3))
        # 各亮度权重相当，便于判断排序是否均衡
        counts[(red << 16) | (green << 8) | blue] = int(rng.integers(500, 1000))

    palette = palette_from_counts(counts, n_exact=2048, bits=2)
    front = palette[:256].astype(np.float32).mean(axis=1)
    dark = (front < 96).mean()
    middle = ((front >= 96) & (front < 192)).mean()
    bright = (front >= 192).mean()
    assert dark > 0.1, f"前段暗部占比 {dark:.2f} 过少"
    assert middle > 0.1, f"前段中间调占比 {middle:.2f} 过少"
    # 亮部颜色种类多而单色频次分散，按频次排序后占比天然低于前两者
    assert bright > 0.03, f"前段亮部占比 {bright:.2f} 过少"
    counts = Counter()
    rng = np.random.default_rng(3)
    for value in range(4000):
        red, green, blue = (int(v) for v in rng.integers(0, 256, 3))
        counts[(red << 16) | (green << 8) | blue] = 1000 - value // 8
    palette = palette_from_counts(counts, n_exact=512, bits=2)
    assert len(np.unique(palette[:512], axis=0)) == 512


def test_palette_prefers_frequent_colour_within_cell() -> None:
    """同一层同一格里的多种颜色，取频次最高的那个作代表。"""
    base = (100 << 16) | (100 << 8) | 100
    counts = Counter({base: 1000, base + 1: 10, base + 2: 5})
    palette = palette_from_counts(counts, n_exact=2, bits=2)
    assert [100, 100, 100] in palette[:2].tolist()


def test_palette_fills_capacity_when_zone_is_sparse() -> None:
    """某层颜色不足名额时，剩余名额由其他层补齐，精确段填满。"""
    counts = Counter()
    rng = np.random.default_rng(4)
    # 只造暗部颜色
    for value in range(2000):
        red, green, blue = (int(v) for v in rng.integers(0, 60, 3))
        counts[(red << 16) | (green << 8) | blue] = 1000 - value // 4
    palette = palette_from_counts(counts, n_exact=128, bits=2)
    assert len(np.unique(palette[:128], axis=0)) == 128


def test_mapper_hits_exact_colours() -> None:
    """精确段里的颜色映射到自身下标，不落到均匀段。"""
    palette = np.array([[0, 0, 0], [255, 255, 255], [128, 0, 0]], dtype=np.uint8)
    mapper = PaletteMapper(palette, len(palette), UNIFORM_BITS)
    pixels = np.array([[0, 0, 0], [255, 255, 255], [128, 0, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(mapper(pixels), np.array([0, 1, 2]))


def test_mapper_returns_valid_index_for_any_colour() -> None:
    """任意颜色都要落到合法下标，超出精确段时进入均匀段。"""
    rng = np.random.default_rng(2)
    palette = np.concatenate(
        [rng.integers(0, 256, (32, 3)).astype(np.uint8), uniform_grid(UNIFORM_BITS)], axis=0
    )
    mapper = PaletteMapper(palette, 32, UNIFORM_BITS)
    pixels = rng.integers(0, 256, (2000, 3)).astype(np.uint8)
    got = mapper(pixels)
    assert got.min() >= 0
    assert got.max() < len(palette)


def test_mapper_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    palette = np.concatenate(
        [rng.integers(0, 256, (64, 3)).astype(np.uint8), uniform_grid(UNIFORM_BITS)], axis=0
    )
    pixels = rng.integers(0, 256, (500, 3)).astype(np.uint8)
    mapper = PaletteMapper(palette, 64, UNIFORM_BITS)
    np.testing.assert_array_equal(mapper(pixels), mapper(pixels))
