"""评测指标的测试。"""

from __future__ import annotations

import numpy as np

from pixel.metrics import (
    block_condition_distance,
    feature_distance,
    histogram_distance,
    mean_colour_distance,
    projection_features,
    seam_ratio,
    summarise,
    to_rgb,
)

PALETTE = np.array(
    [[17, 17, 17], [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]], dtype=np.uint8
)


def test_to_rgb_keeps_transparent_zero() -> None:
    grid = np.array([[0, 1], [2, 0]], dtype=np.int64)
    rgb = to_rgb(grid, PALETTE)
    # 下标加一：码一对应调色板首色，零号保持全零表示透明
    np.testing.assert_array_equal(rgb[0, 0], [0, 0, 0])
    np.testing.assert_array_equal(rgb[0, 1], PALETTE[0])
    np.testing.assert_array_equal(rgb[1, 0], [255, 0, 0])


def test_seam_ratio_is_one_for_uniform_grid() -> None:
    uniform = np.full((8, 8), 1, dtype=np.int64)
    vertical, horizontal = seam_ratio(uniform, PALETTE, 4)
    assert vertical == 1.0 and horizontal == 1.0


def test_seam_ratio_grows_when_boundary_jumps() -> None:
    """块边界处换色、块内同色时，比值应明显大于一。"""
    grid = np.ones((8, 8), dtype=np.int64)
    grid[:, 4:] = 2
    vertical, _ = seam_ratio(grid, PALETTE, 4)
    assert vertical > 10.0


def test_mean_colour_distance_zero_for_identical() -> None:
    grid = np.array([[1, 2], [3, 4]], dtype=np.int64)
    assert mean_colour_distance(grid, grid, PALETTE) == 0.0


def test_mean_colour_distance_ignores_transparent() -> None:
    """只在双方都不透明的位置上比较。"""
    first = np.array([[1, 0]], dtype=np.int64)
    second = np.array([[1, 2]], dtype=np.int64)
    assert mean_colour_distance(first, second, PALETTE) == 0.0


def test_block_condition_distance_zero_when_block_matches_region() -> None:
    """细块由条件区域放大四倍得到时，均值色应当完全一致。"""
    coarse = np.array([[1, 2], [3, 4]], dtype=np.int64)
    grid = np.repeat(np.repeat(coarse, 4, axis=0), 4, axis=1)
    assert block_condition_distance(grid, coarse, 8, 4, PALETTE) < 1e-6


def test_histogram_distance_zero_for_identical() -> None:
    grid = np.array([[1, 2], [3, 4]], dtype=np.int64)
    assert histogram_distance(grid, grid, PALETTE) < 1e-9


def test_feature_distance_is_zero_for_same_set() -> None:
    """同一组特征自比必须为零，这是弗雷歇距离的基本性质。"""
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (32, 16, 3)).astype(np.float32)
    features = projection_features(images, seed=0)
    assert abs(feature_distance(features, features)) < 1e-6


def test_feature_distance_grows_for_unrelated_sets() -> None:
    rng = np.random.default_rng(1)
    first = projection_features(rng.integers(0, 60, (32, 16, 3)).astype(np.float32), seed=0)
    near = projection_features(rng.integers(0, 60, (32, 16, 3)).astype(np.float32), seed=0)
    far = projection_features(rng.integers(180, 255, (32, 16, 3)).astype(np.float32), seed=0)
    assert feature_distance(first, near) < feature_distance(first, far)


def test_summarise_skips_non_finite() -> None:
    values = [1.0, 2.0, float("nan"), 3.0]
    summary = summarise(values)
    assert summary["count"] == 3
    assert abs(summary["mean"] - 2.0) < 1e-9
    assert abs(summary["median"] - 2.0) < 1e-9


def test_summarise_handles_empty() -> None:
    summary = summarise([float("nan")])
    assert summary["count"] == 0
    assert np.isnan(summary["mean"])
