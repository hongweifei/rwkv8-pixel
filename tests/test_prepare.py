"""数据整理解码侧的测试：下采样取众数、透明码平局、尺寸精确。"""

from __future__ import annotations

import numpy as np
import pytest

from pixel.data.prepare import _Encoder, _spread


def test_downsample_takes_mode_not_mean() -> None:
    """下采样取众数：码是调色板下标，求均值没有意义。"""
    codes = np.zeros((4, 4), dtype=np.int64)
    codes[:2, :2] = 7
    codes[:2, 2:] = 7
    # 左上 2×2 全是 7，右下 2×2 混合
    codes[2:, 2:] = 3
    out = _Encoder._downsample(codes, 2, 2)
    assert out[0, 0] == 7
    assert out[1, 1] == 3


def test_downsample_prefers_opaque_on_tie() -> None:
    """众数平局时不透明码胜出，不留下细碎的透明洞。

    透明码 0 是最小下标，``argmax`` 平局时取最前面的，会让一半的块被挖空。
    """
    codes = np.array([[0, 5], [5, 0]], dtype=np.int64)
    # 2×2 块里 0 与 5 各出现两次
    out = _Encoder._downsample(codes, 1, 1)
    assert out[0, 0] == 5, "平局时不应让透明码胜出"


def test_downsample_prefers_opaque_across_many_codes() -> None:
    """多码平局同样优先不透明。"""
    codes = np.array([[0, 9], [9, 0]], dtype=np.int64)
    out = _Encoder._downsample(codes, 1, 1)
    assert out[0, 0] == 9


def test_downsample_keeps_clear_majority() -> None:
    """透明码确实占多数时仍然保留透明。"""
    codes = np.array([[0, 0], [0, 5]], dtype=np.int64)
    out = _Encoder._downsample(codes, 1, 1)
    assert out[0, 0] == 0


def test_downsample_handles_non_integer_ratio() -> None:
    """源尺寸不是目标整数倍时用最近邻取点，形状正确。"""
    codes = np.arange(12, dtype=np.int64).reshape(3, 4)
    out = _Encoder._downsample(codes, 2, 3)
    assert out.shape == (2, 3)


def test_downsample_preserves_shape_for_repeated_codes() -> None:
    codes = np.full((8, 8), 4, dtype=np.int64)
    out = _Encoder._downsample(codes, 4, 4)
    assert out.shape == (4, 4)
    assert (out == 4).all()


def test_spread_keeps_all_when_under_limit() -> None:
    items = list(range(10))
    assert _spread(items, None) == items
    assert _spread(items, 10) == items
    assert _spread(items, 20) == items


def test_spread_picks_evenly_across_the_range() -> None:
    """等距抽取让留下的块覆盖整个区域，而不是只留左上角。"""
    items = list(range(100))
    picked = _spread(items, 10)
    assert len(picked) == 10
    assert picked == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    # 首尾都要覆盖到
    assert picked[0] == items[0]
    assert picked[-1] >= items[-10]


def test_spread_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError, match="上限"):
        _spread(list(range(5)), 0)
