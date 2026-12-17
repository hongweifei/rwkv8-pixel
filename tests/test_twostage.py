"""两阶段样本构建的测试：块切分、粗图对应与序列形态。"""

from __future__ import annotations

import numpy as np
import pytest

from pixel.runs import MAX_RUN, decode_rows, parse_rows
from pixel.tokens import TokenLayout
from pixel.twostage import (
    StageTwoSample,
    assemble,
    block_origins,
    coarse_region,
    encode_grid,
    image_span,
    split_blocks,
    split_strips,
    stage_one_sequence,
    stage_two_sequence,
    strip_origins,
    strip_region,
)


def _layout() -> TokenLayout:
    return TokenLayout(n_color=64, n_tag=8, max_run=MAX_RUN, n_grid=2)


def _grid(size: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 8, size=(size, size)).astype(np.int64)


def test_coarse_region_takes_corresponding_area() -> None:
    coarse = np.arange(64, dtype=np.int64).reshape(8, 8)
    # 细块在 (0, 0)，放大 4 倍，对应粗图左上 2×2
    region = coarse_region(coarse, top=0, left=0, block=8, ratio=4)
    np.testing.assert_array_equal(region, coarse[:2, :2])
    # 细块在 (8, 4)，对应粗图 (2, 1) 起的 2×2
    region = coarse_region(coarse, top=8, left=4, block=8, ratio=4)
    np.testing.assert_array_equal(region, coarse[2:4, 1:3])


def test_split_blocks_covers_every_pixel() -> None:
    fine = _grid(128)
    coarse = _grid(32, seed=1)
    samples = split_blocks(fine, coarse, ratio=4, block=64)
    assert len(samples) == 4
    rebuilt = assemble(fine.shape[0], fine.shape[1], samples)
    np.testing.assert_array_equal(rebuilt, fine)


def test_split_blocks_handles_partial_edge() -> None:
    """网格不是块长整数倍时，末行末列允许块略小，拼回后仍完整。"""
    fine = _grid(96)
    coarse = _grid(24, seed=2)
    samples = split_blocks(fine, coarse, ratio=4, block=64)
    assert len(samples) == 4
    rebuilt = assemble(96, 96, samples)
    np.testing.assert_array_equal(rebuilt, fine)


def test_coarse_region_clips_at_boundary() -> None:
    """粗图不足以覆盖要求的区域时，取实际可用的部分，不越界。"""
    coarse = _grid(16)
    region = coarse_region(coarse, top=48, left=48, block=64, ratio=4)
    # 细块起点 48 在粗网格上是第 12 行，只剩 4 行可用
    assert region.shape == (4, 4)


def test_coarse_region_full_when_inside() -> None:
    coarse = _grid(64)
    region = coarse_region(coarse, top=0, left=0, block=64, ratio=4)
    assert region.shape == (16, 16)


def test_encode_grid_roundtrip() -> None:
    layout = _layout()
    grid = _grid(16, seed=3)
    sequence = encode_grid(layout, grid)
    assert sequence.count(layout.row_end) == 16
    # 每行以宽度标记开头
    assert sequence[0] == layout.width_id(16)
    rows = parse_rows(sequence, layout.n_color, layout.max_run, layout.width_start)
    np.testing.assert_array_equal(decode_rows(rows, 16), grid)


def test_stage_one_sequence_shape() -> None:
    layout = _layout()
    grid = _grid(16)
    sequence = stage_one_sequence(layout, tier=1, words=[0, 3, 5], grid=grid, max_tags=4)
    assert sequence[0] == layout.bos
    assert sequence[1] == layout.grid_id(1)
    assert sequence[2:5] == [layout.tag_id(0), layout.tag_id(3), layout.tag_id(5)]
    assert sequence[5] == layout.sep
    assert sequence[6] == layout.img_start
    assert layout.coarse_start not in sequence
    assert sequence[-2:] == [layout.img_end, layout.eos]


def test_stage_two_sequence_has_coarse_then_fine() -> None:
    layout = _layout()
    coarse = _grid(8, seed=4)
    fine = _grid(16, seed=5)
    sample = StageTwoSample(coarse=coarse, fine=fine, origin=(0, 0))
    sequence = stage_two_sequence(layout, tier=1, words=[0], sample=sample, max_tags=4)

    assert sequence.count(layout.coarse_start) == 1
    assert sequence.count(layout.coarse_end) == 1
    # 粗图在细块之前，顺序不可颠倒
    assert sequence.index(layout.coarse_start) < sequence.index(layout.coarse_end)
    assert sequence.index(layout.coarse_end) < sequence.index(layout.img_start)
    # 两个图像段：粗图与细块
    assert sequence.count(layout.img_start) == 1
    assert sequence.count(layout.img_end) == 1


def test_image_span_points_at_fine_segment() -> None:
    """损失起点必须是细块的 IMG_START，否则会去学粗图。"""
    layout = _layout()
    sample = StageTwoSample(coarse=_grid(8, 6), fine=_grid(16, 7), origin=(0, 0))
    sequence = stage_two_sequence(layout, tier=0, words=[1], sample=sample, max_tags=4)
    array = np.asarray(sequence, dtype=np.int64)
    span = image_span(layout, array)
    assert sequence[span] == layout.img_start
    # 粗图段整体在 span 之前
    coarse_end = sequence.index(layout.coarse_end)
    assert coarse_end < span


def test_image_span_requires_img_start() -> None:
    layout = _layout()
    with pytest.raises(ValueError, match="IMG_START"):
        image_span(layout, np.asarray([layout.bos, layout.sep], dtype=np.int64))


def test_stage_two_target_can_be_decoded() -> None:
    """从阶段二序列里能精确还原细块，说明格式自洽。"""
    layout = _layout()
    fine = _grid(16, seed=8)
    sample = StageTwoSample(coarse=_grid(8, 9), fine=fine, origin=(0, 0))
    sequence = stage_two_sequence(layout, tier=0, words=[2], sample=sample, max_tags=4)
    start = sequence.index(layout.coarse_end) + 1
    stop = sequence.index(layout.img_end)
    values = [token for token in sequence[start:stop] if token <= layout.row_end]
    rows = parse_rows(values, layout.n_color, layout.max_run, layout.width_start)
    np.testing.assert_array_equal(decode_rows(rows, 16), fine)


def test_coarse_region_margin_overlaps_neighbours() -> None:
    """带边距的区域让相邻块共享粗格。

    不扩展时相邻块的条件互不相交，接缝两侧没有任何共同信息；
    扩展一圈之后两者至少共享一列粗格。
    """
    coarse = np.arange(64, dtype=np.int64).reshape(8, 8)
    plain_left = coarse_region(coarse, 0, 0, 8, 4, margin=0)
    plain_right = coarse_region(coarse, 0, 8, 8, 4, margin=0)
    assert plain_left.shape == (2, 2) and plain_right.shape == (2, 2)
    assert not set(plain_left.ravel().tolist()) & set(plain_right.ravel().tolist())

    wide_left = coarse_region(coarse, 0, 0, 8, 4, margin=1)
    wide_right = coarse_region(coarse, 0, 8, 8, 4, margin=1)
    assert wide_left.shape == (4, 4) and wide_right.shape == (4, 4)
    assert set(wide_left.ravel().tolist()) & set(wide_right.ravel().tolist())


def test_coarse_region_margin_clips_at_grid_edge() -> None:
    """窗口超出网格时按边界截断。"""
    coarse = np.arange(64, dtype=np.int64).reshape(8, 8)
    corner = coarse_region(coarse, 0, 0, 8, 4, margin=2)
    assert corner.shape == (6, 6)
    assert corner[0, 0] == coarse[0, 0]
    far = coarse_region(coarse, 24, 24, 8, 4, margin=2)
    assert far.shape == (4, 4)
    assert far[-1, -1] == coarse[-1, -1]


def test_split_blocks_with_margin_shares_context() -> None:
    """切块时带上边距，相邻块的条件区域互相重叠。"""
    fine = np.zeros((16, 16), dtype=np.int64)
    coarse = np.zeros((4, 4), dtype=np.int64)
    plain = split_blocks(fine, coarse, 4, 8, margin=0)
    wide = split_blocks(fine, coarse, 4, 8, margin=1)
    assert len(plain) == len(wide) == 4
    assert plain[0].coarse.shape == (2, 2)
    assert wide[0].coarse.shape == (4, 4)


def test_block_origins_cover_grid_with_jitter() -> None:
    """带偏移的起点列表要覆盖整张网格，且相邻块在偏移处重叠。"""
    origins = block_origins(20, 20, 8, (3, 3))
    tops = sorted({top for top, _ in origins})
    lefts = sorted({left for _, left in origins})
    assert tops == [0, 3, 11, 19]
    assert lefts == [0, 3, 11, 19]
    # 整张网格都被覆盖
    covered = np.zeros((20, 20), dtype=bool)
    for top, left in origins:
        covered[top : top + 8, left : left + 8] = True
    assert covered.all()


def test_split_blocks_with_jitter_keeps_targets_aligned() -> None:
    """抖动起点之后，每块的目标片段仍然对应它自己的起点。"""
    fine = np.arange(256, dtype=np.int64).reshape(16, 16)
    coarse = np.zeros((4, 4), dtype=np.int64)
    blocks = split_blocks(fine, coarse, 4, 8, margin=1, origin=(3, 5))
    for sample in blocks:
        top, left = sample.origin
        np.testing.assert_array_equal(sample.fine, fine[top : top + 8, left : left + 8])


def test_strip_origins_cover_rows() -> None:
    assert strip_origins(64, 16) == [0, 16, 32, 48]
    assert strip_origins(50, 16) == [0, 16, 32, 48]


def test_strip_region_spans_full_height_with_margin() -> None:
    coarse = np.arange(64, dtype=np.int64).reshape(8, 8)
    region = strip_region(coarse, 16, 8, 4, margin=1)
    # 基础 2 列加边距各一列，纵向覆盖全部 8 行
    assert region.shape == (8, 4)
    assert region[0, 0] == coarse[0, 3]


def test_split_strips_targets_are_full_height() -> None:
    fine = np.arange(16 * 24, dtype=np.int64).reshape(16, 24)
    coarse = np.zeros((4, 6), dtype=np.int64)
    strips = split_strips(fine, coarse, 4, 8, margin=1)
    assert len(strips) == 3
    for left, sample in enumerate(strips):
        assert sample.fine.shape[0] == 16
        assert sample.origin[0] == 0
        assert sample.origin[1] == left * 8
        np.testing.assert_array_equal(sample.fine, fine[:, left * 8 : left * 8 + 8])
