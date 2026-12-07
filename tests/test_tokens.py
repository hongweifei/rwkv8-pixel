"""词表布局的边界测试。"""

from __future__ import annotations

import numpy as np
import pytest

from pixel.tokens import TokenLayout


def test_special_tokens_are_distinct_and_ordered() -> None:
    layout = TokenLayout(n_color=1024, n_tag=100)
    ids = [layout.row_end, layout.bos, layout.sep, layout.eos, layout.pad, layout.img_start, layout.img_end]
    assert len(set(ids)) == len(ids)
    assert ids == sorted(ids)
    # 条件标记依次排在 IMG_END 之后：档位、分级、类别，最后才是词
    assert layout.grid_start == layout.img_end + 1
    assert layout.rating_start == layout.grid_start + layout.n_grid
    assert layout.kind_start == layout.rating_start + layout.n_rating
    assert layout.tag_start == layout.kind_start + layout.n_kind
    assert layout.vocab_size == layout.tag_start + 100


def test_condition_tokens_are_distinct() -> None:
    layout = TokenLayout(n_color=16, n_tag=8, n_grid=3)
    grid = [layout.grid_id(i) for i in range(layout.n_grid)]
    rating = [layout.rating_id(i) for i in range(layout.n_rating)]
    kind = [layout.kind_id(i) for i in range(layout.n_kind)]
    tag = [layout.tag_id(i) for i in range(layout.n_tag)]
    everything = grid + rating + kind + tag
    assert len(set(everything)) == len(everything)
    assert everything == sorted(everything)
    # 图像段的取值区间不包含任何条件标记
    start, stop = layout.image_slice
    assert all(token < start or token >= stop for token in everything)


def test_image_slice_covers_colors_lengths_and_row_end() -> None:
    layout = TokenLayout(n_color=1024, n_tag=10, max_run=64)
    start, stop = layout.image_slice
    assert start == 0
    # 颜色 1024 个、长度 64 个、行尾 1 个，全部落在区间内且不含 BOS
    assert stop == 1024 + 64 + 1
    assert layout.bos >= stop


def test_tag_id_bounds() -> None:
    layout = TokenLayout(n_color=16, n_tag=3)
    assert layout.tag_id(0) == layout.tag_start
    assert layout.tag_id(2) == layout.tag_start + 2
    with pytest.raises(IndexError):
        layout.tag_id(3)
    with pytest.raises(IndexError):
        layout.tag_id(-1)


def test_layout_roundtrip_of_encoded_sequence() -> None:
    """一条最小序列：BOS、一个词、SEP、IMG_START、一行的两个游程、IMG_END、EOS。"""
    layout = TokenLayout(n_color=8, n_tag=4, max_run=4)
    sequence = [
        layout.bos,
        layout.tag_id(2),
        layout.sep,
        layout.img_start,
        3,
        layout.n_color + 0,
        0,
        layout.n_color + 2,
        layout.row_end,
        layout.img_end,
        layout.eos,
    ]
    values = [token for token in sequence if token <= layout.row_end]
    values = [token for token in values if token not in (layout.bos, layout.sep, layout.img_start, layout.row_end)]
    colors = np.asarray(values[0::2])
    lengths = np.asarray(values[1::2]) - layout.n_color + 1
    assert colors.tolist() == [3, 0]
    assert lengths.tolist() == [1, 3]
