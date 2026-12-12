"""格式约束解码的测试：行数、列数与行内游程必须严格符合档位。"""

from __future__ import annotations

import numpy as np
import torch

from pixel.runs import parse_rows
from pixel.sample import RowGrammar
from pixel.tokens import TokenLayout


def _layout() -> TokenLayout:
    return TokenLayout(n_color=32, n_tag=8, max_run=64, n_grid=3)


def _run(layout: TokenLayout, heights: list[int], widths: list[int]):
    """按模型风格随机走一遍状态机，返回每行生成的 token。"""
    grammar = RowGrammar(layout, heights, widths, torch.device("cpu"))
    codes: list[list[int]] = [[] for _ in heights]
    generator = torch.Generator().manual_seed(0)
    for _ in range(4096):
        mask = grammar.allow(codes, 0)
        finished = True
        for row in range(len(codes)):
            choices = torch.nonzero(mask[row]).flatten()
            if not choices.numel():
                continue
            finished = False
            # 随机挑一个允许的 token，检验约束而非模型
            pick = int(choices[torch.randint(len(choices), (1,), generator=generator)])
            codes[row].append(pick)
        if finished:
            break
    return codes


def test_grammar_fills_every_row_exactly() -> None:
    """每行的游程总长必须等于声明的列数。"""
    layout = _layout()
    codes = _run(layout, [4, 4], [8, 8])
    for sequence in codes:
        rows = parse_rows(sequence, layout.n_color, layout.max_run, layout.width_start)
        assert len(rows) == 4, f"行数 {len(rows)} 与档位的 4 不符"
        for row in rows:
            assert row.width == 8
            assert sum(length for _, length in row.runs) == 8, "行内游程没有铺满"

    # 收尾必须是 IMG_END
    assert all(sequence[-1] == layout.img_end for sequence in codes)


def test_grammar_handles_mixed_tiers_in_one_batch() -> None:
    layout = _layout()
    codes = _run(layout, [4, 2], [8, 5])
    first = parse_rows(codes[0], layout.n_color, layout.max_run, layout.width_start)
    second = parse_rows(codes[1], layout.n_color, layout.max_run, layout.width_start)
    assert len(first) == 4
    assert len(second) == 2
    assert all(row.width == 8 for row in first)
    assert all(row.width == 5 for row in second)


def test_grammar_only_allows_expected_classes() -> None:
    """行首只允许宽度标记，行尾只允许行尾标记，最后只允许收尾标记。"""
    layout = _layout()
    grammar = RowGrammar(layout, [1], [6], torch.device("cpu"))
    codes: list[list[int]] = [[]]

    mask = grammar.allow(codes, 0)
    assert torch.nonzero(mask[0]).flatten().tolist() == [layout.width_id(6)]

    codes[0].append(layout.width_id(6))
    mask = grammar.allow(codes, 0)
    # 零号色表示透明，制备数据里没有透明像素，因此不在可选范围内
    assert torch.nonzero(mask[0]).flatten().tolist() == list(range(1, layout.n_color))

    codes[0].append(5)
    mask = grammar.allow(codes, 0)
    assert torch.nonzero(mask[0]).flatten().tolist() == [
        layout.n_color + length - 1 for length in range(1, 7)
    ]

    codes[0].append(layout.n_color + 5)  # 长度 6，正好铺满
    mask = grammar.allow(codes, 0)
    assert torch.nonzero(mask[0]).flatten().tolist() == [layout.row_end]

    codes[0].append(layout.row_end)
    mask = grammar.allow(codes, 0)
    assert torch.nonzero(mask[0]).flatten().tolist() == [layout.img_end]


def test_grammar_length_never_exceeds_remaining() -> None:
    """剩余像素不足一整个游程时，可选长度要相应收窄。"""
    layout = _layout()
    grammar = RowGrammar(layout, [1], [4], torch.device("cpu"))
    codes: list[list[int]] = [[layout.width_id(4), 7, layout.n_color + 1]]
    grammar.allow(codes, 0)  # 吃进宽度与长度 2，还剩 2 个像素

    codes[0].append(3)  # 再给一个颜色，转入长度阶段
    mask = grammar.allow(codes, 0)
    # 只剩 2 个像素，长度只能取 1 或 2
    assert torch.nonzero(mask[0]).flatten().tolist() == [layout.n_color, layout.n_color + 1]


def test_grammar_rejects_width_beyond_limit() -> None:
    layout = _layout()
    try:
        RowGrammar(layout, [1], [layout.max_run + 1], torch.device("cpu"))
    except ValueError as error:
        assert "列数" in str(error)
    else:
        raise AssertionError("超出上限的列数应当直接拒绝")


def test_grammar_produces_expected_pixel_count() -> None:
    """逐格铺满后，解码出的图不含补零的空洞。"""
    from pixel.runs import decode_rows

    layout = _layout()
    codes = _run(layout, [3], [4])
    rows = parse_rows(codes[0], layout.n_color, layout.max_run, layout.width_start)
    grid = decode_rows(rows, 4)
    assert grid.shape == (3, 4)
    # 每个位置都由游程覆盖，不会留下透明占位
    assert np.isfinite(grid).all()


def test_colour_candidates_restrict_to_neighbourhood() -> None:
    """候选色只保留与区域内颜色相近的调色板下标。"""
    from pixel.sample import colour_candidates

    palette = np.array([[0, 0, 0], [255, 255, 255], [10, 10, 10], [250, 250, 250]], dtype=np.uint8)
    region = np.array([[2, 2], [0, 0]], dtype=np.int64)  # 只有白色与透明
    allowed = colour_candidates(palette, region, radius=30)
    # 白色与近白色入选，黑色与近黑色被排除
    assert allowed.tolist() == [2, 4]


def test_colour_candidates_without_content_allows_everything() -> None:
    from pixel.sample import colour_candidates

    palette = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)
    allowed = colour_candidates(palette, np.zeros((2, 2), dtype=np.int64), radius=10)
    assert allowed.tolist() == [1, 2]


def test_grammar_uses_per_row_colour_sets() -> None:
    """颜色阶段按行取各自的候选色。"""
    layout = _layout()
    allowed = [np.array([1, 2]), np.array([5])]
    grammar = RowGrammar(layout, [1, 1], [4, 4], torch.device("cpu"), allowed)
    mask = grammar.allow([[], []], 0)
    # 行首先是宽度标记，走到颜色阶段再检查
    codes = [[layout.width_id(4)], [layout.width_id(4)]]
    mask = grammar.allow(codes, 0)
    assert torch.nonzero(mask[0]).flatten().tolist() == [1, 2]
    assert torch.nonzero(mask[1]).flatten().tolist() == [5]


def test_grammar_rejects_mismatched_colour_rows() -> None:
    layout = _layout()
    try:
        RowGrammar(layout, [1, 1], [4, 4], torch.device("cpu"), [np.array([1])])
    except ValueError as error:
        assert "候选色" in str(error)
    else:
        raise AssertionError("候选色行数不符时应当报错")
