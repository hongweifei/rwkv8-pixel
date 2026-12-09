"""逐行游程编码：把调色板下标图压成 token 序列。

画法是「一片同色，边界换色」，所以逐像素的序列里绝大部分是重复。按行做游程编码后
中位长度约为像素数的四分之一；其中每行的行尾标记是错位自回归的锚点。

按行而不是整图展平编码，是因为整图展平后一行的长度误差会推移后面所有行的相位；
按行编码时每行以 ROW_END 收尾，模型每行都能重新对齐。

序列形态::

    [BOS, 档位, 标签…, SEP, IMG_START,
     宽度, (颜色, 长度)…, ROW_END, 宽度, (颜色, 长度)…, ROW_END, …  共 H 行,
     IMG_END, EOS]

每行开头写一次本行的像素宽度。没有这一项时模型只能从档位推断列数，实测生成的行内
游程总长与列数普遍不符（三十二列的行常只有二十九到三十），画面右侧因此呈阶梯状。
宽度写在行首，模型每行都能重新确认这一行要铺满多少像素。

颜色、长度与宽度各占一段词表，颜色与长度成对出现，解析器按「颜色—长度」交替读取。
长度超过 ``max_run`` 的同色段拆成多段。重建是精确的：颜色由调色板查表得到，
长度是整数，没有量化残差。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 单个游程的最大长度，同时也是能表示的最大行宽。粗网格最宽为六十四列
MAX_RUN = 64


@dataclass(frozen=True)
class ParsedRow:
    """解析出的一行：本行声明的宽度与逐段 (颜色, 长度)。"""

    width: int
    runs: list[tuple[int, int]]


def encode_row(
    row: np.ndarray, n_color: int, max_run: int = MAX_RUN, width_start: int | None = None
) -> list[int]:
    """把一行调色板下标编码成 [宽度, 颜色, 长度, 颜色, 长度, …]。

    长度 l 的 token 是 ``n_color + l - 1``，宽度 w 的 token 是
    ``width_start + w - 1``，与解析侧一一对应。

    同一行内相邻的同色段先合并再按 ``max_run`` 切分。合并是必须的：解码后重新
    编码若得到不同序列，同一张图就有多种写法，模型要学的东西翻倍。

    ``max_run`` 同时决定单段长度的上限与行宽的上限：两者共用同一段词表，
    行宽不可能超过能表示的最大长度。
    """
    if row.size == 0:
        return []
    if row.size > MAX_RUN:
        raise ValueError(f"行宽 {row.size} 超过可表示的上限 {MAX_RUN}")

    tokens: list[int] = []
    if width_start is not None:
        tokens.append(width_start + row.size - 1)

    change = np.flatnonzero(np.diff(row) != 0) + 1
    starts = np.concatenate(([0], change))
    stops = np.concatenate((change, [row.size]))
    runs: list[list[int]] = []
    for start, stop in zip(starts.tolist(), stops.tolist()):
        color = int(row[start])
        length = stop - start
        if runs and runs[-1][0] == color:
            runs[-1][1] += length
        else:
            runs.append([color, length])

    for color, length in runs:
        value = length
        while value > max_run:
            tokens.extend((color, n_color + max_run - 1))
            value -= max_run
        tokens.extend((color, n_color + value - 1))
    return tokens


def encode_image(
    codes: np.ndarray, n_color: int, max_run: int = MAX_RUN, width_start: int | None = None
) -> list[list[int]]:
    """把 (H, W) 的下标图编码为每行的游程 token，返回逐行的列表。"""
    if codes.ndim != 2:
        raise ValueError(f"期望二维下标图，实际维度 {codes.ndim}")
    return [encode_row(row, n_color, max_run, width_start) for row in codes]


def decode_rows(rows: list[ParsedRow], default_width: int) -> np.ndarray:
    """把逐行游程解回 (行数, 宽度) 的下标图。

    每行用它自己声明的宽度；宽度为零时取 ``default_width``。某一行提前结束时
    剩余像素保持 0（调色板第 0 号），避免把上一行的尾部错位复制下来。
    """
    widths = [row.width if row.width > 0 else default_width for row in rows]
    out = np.zeros((len(rows), max(widths) if widths else default_width), dtype=np.int64)
    for index, parsed in enumerate(rows):
        cursor = 0
        for color, length in parsed.runs:
            stop = min(cursor + length, out.shape[1])
            if stop > cursor:
                out[index, cursor:stop] = color
            cursor = stop
            if cursor >= out.shape[1]:
                break
    return out


def parse_rows(
    values: list[int],
    num_colors: int,
    max_run: int = MAX_RUN,
    width_start: int | None = None,
) -> list[ParsedRow]:
    """把图像段的取值流解析成逐行游程。

    ``values`` 是已经剥离结构标记的序列，只含颜色下标（0…num_colors-1）、
    长度（num_colors…num_colors+max_run-1）、宽度（width_start 起）与行尾标记
    （num_colors+max_run）。

    颜色与长度按顺序交替出现。生成输出可能出现畸形——连续两个颜色、开头就是长度——
    这些位置按「丢弃最近一个尚未配对的颜色」处理，让解析能继续往下走而不是整行失效。

    Row_end 的位置由宽度段是否启用决定：启用时颜色、长度、宽度、行尾四段连成一片，
    行尾标记落在宽度段之后。
    """
    row_end = (num_colors if width_start is None else width_start) + max_run
    width_limit = None if width_start is None else width_start + max_run
    rows: list[ParsedRow] = []
    current: list[tuple[int, int]] = []
    pending: int | None = None
    width = 0
    for value in values:
        if value == row_end:
            rows.append(ParsedRow(width=width, runs=current))
            current = []
            pending = None
            width = 0
        elif width_limit is not None and width_start <= value < width_limit:
            # 行首的宽度声明，覆盖本行此前可能误读到的宽度。
            # 这一段与长度段相邻，必须先判断，否则宽度会被当成超长游程
            width = value - width_start + 1
        elif num_colors <= value < row_end:
            if pending is not None:
                # 长度 l 的 token 是 num_colors + l - 1
                length = value - num_colors + 1
                if current and current[-1][0] == pending:
                    current[-1] = (pending, current[-1][1] + length)
                else:
                    current.append((pending, length))
                pending = None
        elif value < num_colors:
            # 连续的颜色只保留后一个：前者没有对应的长度，无法确定长度
            pending = value
    if pending is not None or current or width:
        rows.append(ParsedRow(width=width, runs=current))
    return rows
