"""游程编码的往返测试：编码再解析必须逐像素一致。"""

from __future__ import annotations

import numpy as np
import pytest

from pixel.runs import MAX_RUN, ParsedRow, decode_rows, encode_image, encode_row, parse_rows

N_COLOR = 1024
# 宽度段紧接长度段，与 TokenLayout 的排布一致
WIDTH_START = N_COLOR + MAX_RUN


def _width_start(max_run: int) -> int:
    """给定单段上限时宽度段的起点。"""
    return N_COLOR + max_run


def _decode(rows: list[ParsedRow], width: int) -> np.ndarray:
    return decode_rows(rows, width)


def _parse_row(tokens: list[int], max_run: int = MAX_RUN) -> ParsedRow:
    """把一行 token 解析成 ParsedRow，行尾标记由调用方补。"""
    row_end = _width_start(max_run) + max_run
    parsed = parse_rows([*tokens, row_end], N_COLOR, max_run, _width_start(max_run))
    return parsed[0]


def test_single_row_roundtrip() -> None:
    row = np.array([0, 0, 3, 3, 3, 7, 7] + [7] * 50, dtype=np.int64)
    tokens = encode_row(row, N_COLOR, MAX_RUN, WIDTH_START)
    rebuilt = _decode([_parse_row(tokens)], row.size)
    np.testing.assert_array_equal(rebuilt[0], row)


def test_row_starts_with_width_token() -> None:
    """每行开头是本行宽度，之后才是颜色与长度。"""
    row = np.array([4, 4, 4, 4], dtype=np.int64)
    tokens = encode_row(row, N_COLOR, MAX_RUN, WIDTH_START)
    assert tokens[0] == WIDTH_START + row.size - 1
    assert tokens[1] == 4
    assert tokens[2] == N_COLOR + row.size - 1


def test_row_rejects_width_beyond_limit() -> None:
    with pytest.raises(ValueError, match="行宽"):
        encode_row(np.zeros(MAX_RUN + 1, dtype=np.int64), N_COLOR, MAX_RUN, WIDTH_START)


def test_token_ranges_match_layout() -> None:
    """颜色、长度与宽度各占独立区间。"""
    rng = np.random.default_rng(0)
    codes = rng.integers(0, N_COLOR, size=(8, 64))
    for row in encode_image(codes, N_COLOR, MAX_RUN, WIDTH_START):
        assert WIDTH_START <= row[0] < WIDTH_START + MAX_RUN
        for position, token in enumerate(row[1:], start=1):
            if position % 2 == 1:
                assert 0 <= token < N_COLOR
            else:
                assert N_COLOR <= token < N_COLOR + MAX_RUN


def test_long_run_is_split_at_max_run() -> None:
    """行宽超过单段上限时逐段切分，但整行宽度仍要正确声明。"""
    row = np.zeros(48, dtype=np.int64)
    tokens = encode_row(row, N_COLOR, 48, WIDTH_START)
    assert tokens[0] == WIDTH_START + 47
    lengths = [tokens[i] - N_COLOR + 1 for i in range(2, len(tokens), 2)]
    assert all(length <= 48 for length in lengths)
    assert sum(lengths) == 48
    np.testing.assert_array_equal(_decode([_parse_row(tokens, 48)], 48)[0], row)


def test_split_run_when_shorter_than_width() -> None:
    """单段上限小于行宽时，同色段被切成多段且总长不变。"""
    row = np.zeros(48, dtype=np.int64)
    tokens = encode_row(row, N_COLOR, 16, WIDTH_START)
    assert tokens[0] == WIDTH_START + 47  # 行宽 48 单独声明，不受单段上限影响
    lengths = [tokens[i] - N_COLOR + 1 for i in range(2, len(tokens), 2)]
    assert all(length <= 16 for length in lengths)
    assert sum(lengths) == 48

def test_image_roundtrip_with_random_noise() -> None:
    rng = np.random.default_rng(0)
    codes = rng.integers(0, N_COLOR, size=(64, 64))
    encoded = encode_image(codes, N_COLOR, MAX_RUN, WIDTH_START)
    row_end = WIDTH_START + MAX_RUN
    parsed = parse_rows(
        [token for line in encoded for token in (*line, row_end)], N_COLOR, MAX_RUN, WIDTH_START
    )
    np.testing.assert_array_equal(_decode(parsed, 64), codes)


def test_image_roundtrip_with_blocky_sprite() -> None:
    codes = np.zeros((64, 64), dtype=np.int64)
    codes[16:48, 16:48] = 5
    codes[24:40, 24:40] = 9
    encoded = encode_image(codes, N_COLOR, MAX_RUN, WIDTH_START)
    row_end = WIDTH_START + MAX_RUN
    parsed = parse_rows(
        [token for line in encoded for token in (*line, row_end)], N_COLOR, MAX_RUN, WIDTH_START
    )
    np.testing.assert_array_equal(_decode(parsed, 64), codes)
    total = sum(len(row) for row in encoded)
    assert total < 64 * 8, f"编码后 {total} 个 token，超出预期"


def test_rectangle_roundtrip() -> None:
    """非方形网格也要逐像素一致，宽度由每行自己声明。"""
    rng = np.random.default_rng(1)
    codes = rng.integers(0, N_COLOR, size=(24, 32))
    encoded = encode_image(codes, N_COLOR, MAX_RUN, WIDTH_START)
    row_end = WIDTH_START + MAX_RUN
    parsed = parse_rows(
        [token for line in encoded for token in (*line, row_end)], N_COLOR, MAX_RUN, WIDTH_START
    )
    decoded = _decode(parsed, 32)
    np.testing.assert_array_equal(decoded, codes)


def test_parse_rows_handles_unpaired_color() -> None:
    row_end = N_COLOR + 4
    # 落单的颜色在行尾处丢弃，不产生半截游程
    assert parse_rows([2], N_COLOR, 4, WIDTH_START)[0].runs == []
    assert parse_rows([2, N_COLOR + 1, row_end], N_COLOR, 4, WIDTH_START)[0].runs == [(2, 2)]


def test_parse_rows_recovers_after_malformed_prefix() -> None:
    """生成输出若以长度开场或出现连续颜色，解析应继续而不是整行失效。"""
    row_end = _width_start(4) + 4
    # 以长度开场：这个长度无处配对，丢掉；之后正常
    parsed = parse_rows(
        [N_COLOR + 1, 5, N_COLOR + 2, row_end], N_COLOR, 4, _width_start(4)
    )
    assert parsed[0].runs == [(5, 3)]
    # 连续两个颜色：只保留后一个
    parsed = parse_rows([7, 9, N_COLOR + 1, row_end], N_COLOR, 4, _width_start(4))
    assert parsed[0].runs == [(9, 2)]


def test_parse_rows_reads_multiple_rows() -> None:
    row_end = _width_start(4) + 4
    values = [1, N_COLOR + 2, row_end, 3, N_COLOR + 0, row_end]
    parsed = parse_rows(values, N_COLOR, 4, _width_start(4))
    assert [row.runs for row in parsed] == [[(1, 3)], [(3, 1)]]


def test_parse_rows_records_width_per_row() -> None:
    row_end = WIDTH_START + MAX_RUN
    values = [
        WIDTH_START + 31, 1, N_COLOR + 31, row_end,
        WIDTH_START + 15, 2, N_COLOR + 15, row_end,
    ]
    parsed = parse_rows(values, N_COLOR, MAX_RUN, WIDTH_START)
    assert [row.width for row in parsed] == [32, 16]
    assert [row.runs for row in parsed] == [[(1, 32)], [(2, 16)]]


def test_decode_pads_short_rows_with_zero() -> None:
    """一行提前结束时应补 0（透明），不得把上一行的尾部错位复制下来。"""
    grid = decode_rows([ParsedRow(4, [(5, 2)]), ParsedRow(4, [(7, 1)])], 4)
    assert grid[0].tolist() == [5, 5, 0, 0]
    assert grid[1].tolist() == [7, 0, 0, 0]


def test_decode_clips_overlong_rows() -> None:
    grid = decode_rows([ParsedRow(4, [(5, 64)])], 4)
    assert grid[0].tolist() == [5, 5, 5, 5]


def test_decode_uses_row_declared_width() -> None:
    """每行按自己声明的宽度铺，短行不会被拉长到全局宽度。"""
    grid = decode_rows([ParsedRow(6, [(3, 6)]), ParsedRow(4, [(7, 4)])], 6)
    assert grid.shape[1] == 6
    assert grid[0].tolist() == [3, 3, 3, 3, 3, 3]
    assert grid[1].tolist() == [7, 7, 7, 7, 0, 0]
