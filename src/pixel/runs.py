"""逐行游程编码：把 64×64 的调色板下标图压成 token 序列。

精灵图的画法是「一片同色，边界换色」，所以逐像素的 4096 个 token 里绝大部分是重复。
按行做游程编码后，中位数 770 个 token（实测 2 万张样本，调色板 1024 色），压缩 5.3 倍；
其中 64 个行尾标记是错位自回归的锚点。

按行而不是整图展平编码，是因为整图展平后一行的长度误差会推移后面所有行的相位；
按行编码时每行以 ROW_END 收尾，模型每行都能重新对齐。

序列形态::

    [BOS, 标签…, SEP, IMG_START,
     (颜色, 长度)…, ROW_END, (颜色, 长度)…, ROW_END, …  共 64 行,
     IMG_END, EOS]

颜色与长度各占一段词表，两者成对出现，解析器按「颜色—长度」交替读取，不需要额外分界。
长度超过 ``max_run`` 的同色段拆成多段。重建是精确的：颜色由调色板查表得到，
长度是整数，没有量化残差。
"""

from __future__ import annotations

import numpy as np

# 单个游程的最大长度。一行 64 像素，取 64 时任何同色段都不必拆开：整行同色只需
# 2 个 token。长度词表因此占 64 个 token，与省下的序列长度相比可以忽略
# （实测中位长度 970 → 770）
MAX_RUN = 64


def encode_row(row: np.ndarray, n_color: int, max_run: int = MAX_RUN) -> list[int]:
    """把一行调色板下标编码成交替的 [颜色, 长度] token。

    长度 l 的 token 是 ``n_color + l - 1``，与解析侧一一对应。

    同一行内相邻的同色段先合并再按 ``max_run`` 切分。合并是必须的：解码后重新
    编码若得到不同序列，同一张图就有多种写法，模型要学的东西翻倍。
    """
    if row.size == 0:
        return []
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

    tokens: list[int] = []
    for color, length in runs:
        value = length
        while value > max_run:
            tokens.extend((color, n_color + max_run - 1))
            value -= max_run
        tokens.extend((color, n_color + value - 1))
    return tokens


def encode_image(codes: np.ndarray, n_color: int, max_run: int = MAX_RUN) -> list[list[int]]:
    """把 (H, W) 的下标图编码为每行的游程 token，返回逐行的列表。"""
    if codes.ndim != 2:
        raise ValueError(f"期望二维下标图，实际维度 {codes.ndim}")
    return [encode_row(row, n_color, max_run) for row in codes]


def decode_rows(rows: list[list[tuple[int, int]]], width: int) -> np.ndarray:
    """把逐行 (颜色, 长度) 解回 (行数, width) 的下标图。

    某一行提前结束时剩余像素保持 0（调色板第 0 号），避免把上一行的尾部错位复制下来。
    """
    out = np.zeros((len(rows), width), dtype=np.int64)
    for index, runs in enumerate(rows):
        cursor = 0
        for color, length in runs:
            stop = min(cursor + length, width)
            if stop > cursor:
                out[index, cursor:stop] = color
            cursor = stop
            if cursor >= width:
                break
    return out


def parse_rows(
    values: list[int], num_colors: int, max_run: int = MAX_RUN
) -> list[list[tuple[int, int]]]:
    """把图像段的取值流解析成逐行游程。

    ``values`` 是已经剥离结构标记的序列，只含颜色下标（0…num_colors-1）、
    长度（num_colors…num_colors+max_run-1）与行尾标记（num_colors+max_run）。

    颜色与长度按顺序交替出现。生成输出可能出现畸形——连续两个颜色、开头就是长度——
    这些位置按「丢弃最近一个尚未配对的颜色」处理，让解析能继续往下走而不是整行失效。

    相邻同色的游程在这里合并：编码侧把超过 ``max_run`` 的同色段拆成多段，解析时不
    合并会让「解码再编码」得到不同的序列，同一张图因此有多种写法。
    """
    row_end = num_colors + max_run
    rows: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    pending: int | None = None
    for value in values:
        if value == row_end:
            rows.append(current)
            current = []
            pending = None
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
    if pending is not None or current:
        rows.append(current)
    return rows
