"""词表布局的边界测试。"""

from __future__ import annotations

import numpy as np
import pytest

from pixel.tokens import TokenLayout


def test_special_tokens_are_distinct_and_ordered() -> None:
    layout = TokenLayout(n_color=1024, n_tag=100)
    ids = [
        layout.row_end,
        layout.bos,
        layout.sep,
        layout.eos,
        layout.pad,
        layout.img_start,
        layout.img_end,
        layout.coarse_start,
        layout.coarse_end,
    ]
    assert len(set(ids)) == len(ids)
    assert ids == sorted(ids)
    assert layout.coarse_start == layout.img_end + 1
    assert layout.coarse_end == layout.coarse_start + 1
    assert layout.grid_start == layout.coarse_end + 1
    assert layout.tag_start == layout.grid_start + layout.n_grid
    assert layout.vocab_size == layout.tag_start + 100


def test_image_segments_are_contiguous() -> None:
    """颜色、长度、行宽与行尾四段连成一片，结构标记全在其后。"""
    layout = TokenLayout(n_color=1024, n_tag=8, max_run=64)
    assert layout.width_start == layout.n_color + layout.max_run
    assert layout.row_end == layout.width_start + layout.max_run
    assert layout.bos == layout.row_end + 1


def test_maximum_colour_code_stays_below_length_segment() -> None:
    """调色板容量为 N 时，码 1…N 必须全部落在颜色段内。

    码是「调色板下标加一」，最大码等于调色板容量。若颜色段容量也取这个数，
    最大码就会与长度码 1 撞在同一个 token 上，解码时被读成长度，
    整行因此少一个像素。
    """
    palette_size = 20480
    layout = TokenLayout(n_color=palette_size + 1, n_tag=100, max_run=64)
    assert palette_size < layout.n_color, "最大码落进了长度段"
    assert layout.n_color <= layout.width_start
    # 长度段与宽度段都不与最大码重叠
    assert palette_size < layout.n_color
    assert layout.n_color + layout.max_run == layout.width_start


def test_width_tokens_are_distinct_from_lengths() -> None:
    """宽度与长度取值相同但分属两段，混用会让解析产生歧义。"""
    layout = TokenLayout(n_color=1024, n_tag=8, max_run=64)
    width_ids = {layout.width_id(size) for size in range(1, 65)}
    length_ids = {layout.n_color + size - 1 for size in range(1, 65)}
    assert not width_ids & length_ids
    assert max(width_ids) < layout.grid_start


def test_width_id_bounds() -> None:
    layout = TokenLayout(n_color=16, n_tag=8, max_run=64)
    assert layout.width_id(1) == layout.width_start
    assert layout.width_id(64) == layout.width_start + 63
    with pytest.raises(ValueError, match="行宽"):
        layout.width_id(0)
    with pytest.raises(ValueError, match="行宽"):
        layout.width_id(65)


def test_condition_tokens_are_distinct() -> None:
    layout = TokenLayout(n_color=16, n_tag=8, n_grid=3)
    grid = [layout.grid_id(i) for i in range(layout.n_grid)]
    tag = [layout.tag_id(i) for i in range(layout.n_tag)]
    everything = grid + tag
    assert len(set(everything)) == len(everything)
    assert everything == sorted(everything)
    # 图像段的取值区间不包含任何条件标记
    start, stop = layout.image_slice
    assert all(token < start or token >= stop for token in everything)


def test_image_slice_covers_colours_lengths_row_end_and_widths() -> None:
    layout = TokenLayout(n_color=1024, n_tag=10, max_run=64)
    start, stop = layout.image_slice
    assert start == 0
    # 颜色、长度、行宽与行尾都要落在区间内
    assert stop == layout.row_end + 1
    assert layout.row_end < stop
    assert layout.width_id(1) >= start
    assert layout.width_id(64) < stop
    # 结构标记一律在区间之外
    specials = (
        layout.bos,
        layout.sep,
        layout.eos,
        layout.pad,
        layout.img_start,
        layout.img_end,
        layout.coarse_start,
        layout.coarse_end,
        layout.grid_id(0),
        layout.tag_id(0),
    )
    assert all(token < start or token >= stop for token in specials)


def test_tag_id_bounds() -> None:
    layout = TokenLayout(n_color=16, n_tag=3)
    assert layout.tag_id(0) == layout.tag_start
    assert layout.tag_id(2) == layout.tag_start + 2
    with pytest.raises(IndexError):
        layout.tag_id(3)
    with pytest.raises(IndexError):
        layout.tag_id(-1)


def test_layout_roundtrip_of_encoded_sequence() -> None:
    """一条最小序列：BOS、一个词、SEP、IMG_START、宽度、一行的两个游程、IMG_END、EOS。"""
    layout = TokenLayout(n_color=8, n_tag=4, max_run=8)
    sequence = [
        layout.bos,
        layout.tag_id(2),
        layout.sep,
        layout.img_start,
        layout.width_id(4),
        3,
        layout.n_color + 0,
        0,
        layout.n_color + 2,
        layout.row_end,
        layout.img_end,
        layout.eos,
    ]
    start = sequence.index(layout.img_start) + 1
    stop = sequence.index(layout.row_end)
    body = sequence[start:stop]
    assert body[0] == layout.width_id(4)
    values = body[1:]
    colors = np.asarray(values[0::2])
    lengths = np.asarray(values[1::2]) - layout.n_color + 1
    assert colors.tolist() == [3, 0]
    assert lengths.tolist() == [1, 3]
