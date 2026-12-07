"""游程编码的往返测试：编码再解析必须逐像素一致。"""

from __future__ import annotations

import numpy as np

from pixel.runs import MAX_RUN, decode_rows, encode_image, encode_row, parse_rows

N_COLOR = 1024


def _decode(rows: list[list[int]], width: int) -> np.ndarray:
    parsed = [[(row[i], row[i + 1] - N_COLOR + 1) for i in range(0, len(row), 2)] for row in rows]
    return decode_rows(parsed, width)


def test_single_row_roundtrip() -> None:
    row = np.array([0, 0, 3, 3, 3, 7, 7] + [7] * 50, dtype=np.int64)
    tokens = encode_row(row, N_COLOR, MAX_RUN)
    assert len(tokens) % 2 == 0
    rebuilt = _decode([tokens], row.size)
    np.testing.assert_array_equal(rebuilt[0], row)


def test_token_range_matches_layout() -> None:
    """颜色落在 [0, n_color)，长度落在 [n_color, n_color + MAX_RUN)。"""
    rng = np.random.default_rng(0)
    codes = rng.integers(0, N_COLOR, size=(8, 64))
    for row in encode_image(codes, N_COLOR, MAX_RUN):
        for position, token in enumerate(row):
            if position % 2 == 0:
                assert 0 <= token < N_COLOR
            else:
                assert N_COLOR <= token < N_COLOR + MAX_RUN


def test_long_run_is_split_at_max_run() -> None:
    row = np.zeros(200, dtype=np.int64)
    tokens = encode_row(row, N_COLOR, 16)
    lengths = [tokens[i] - N_COLOR + 1 for i in range(1, len(tokens), 2)]
    assert all(length <= 16 for length in lengths)
    assert sum(lengths) == 200
    np.testing.assert_array_equal(_decode([tokens], 200)[0], row)


def test_image_roundtrip_with_random_noise() -> None:
    rng = np.random.default_rng(0)
    codes = rng.integers(0, N_COLOR, size=(64, 64))
    rebuilt = _decode(encode_image(codes, N_COLOR, MAX_RUN), 64)
    np.testing.assert_array_equal(rebuilt, codes)


def test_image_roundtrip_with_blocky_sprite() -> None:
    codes = np.zeros((64, 64), dtype=np.int64)
    codes[16:48, 16:48] = 5
    codes[24:40, 24:40] = 9
    rebuilt = _decode(encode_image(codes, N_COLOR, MAX_RUN), 64)
    np.testing.assert_array_equal(rebuilt, codes)
    total = sum(len(row) for row in encode_image(codes, N_COLOR, MAX_RUN))
    assert total < 400, f"编码后 {total} 个 token，超出预期"


def test_parse_rows_handles_unpaired_color() -> None:
    row_end = N_COLOR + 4
    # 落单的颜色在行尾处丢弃，不产生半截游程
    assert parse_rows([2], N_COLOR, 4) == [[]]
    assert parse_rows([2, N_COLOR + 1, row_end], N_COLOR, 4) == [[(2, 2)]]


def test_parse_rows_recovers_after_malformed_prefix() -> None:
    """生成输出若以长度开场或出现连续颜色，解析应继续而不是整行失效。"""
    row_end = N_COLOR + 4
    # 以长度开场：这个长度无处配对，丢掉；之后正常
    assert parse_rows([N_COLOR + 1, 5, N_COLOR + 2, row_end], N_COLOR, 4) == [[(5, 3)]]
    # 连续两个颜色：只保留后一个
    assert parse_rows([7, 9, N_COLOR + 1, row_end], N_COLOR, 4) == [[(9, 2)]]


def test_parse_rows_reads_multiple_rows() -> None:
    row_end = N_COLOR + 4
    values = [1, N_COLOR + 2, row_end, 3, N_COLOR + 0, row_end]
    assert parse_rows(values, N_COLOR, 4) == [[(1, 3)], [(3, 1)]]


def test_decode_pads_short_rows_with_zero() -> None:
    """一行提前结束时应补 0（透明），不得把上一行的尾部错位复制下来。"""
    grid = decode_rows([[(5, 2)], [(7, 1)]], 4)
    assert grid[0].tolist() == [5, 5, 0, 0]
    assert grid[1].tolist() == [7, 0, 0, 0]


def test_decode_clips_overlong_rows() -> None:
    grid = decode_rows([[(5, 64)]], 4)
    assert grid[0].tolist() == [5, 5, 5, 5]
