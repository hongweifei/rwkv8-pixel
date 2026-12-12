"""采样底层原语：前缀构造、图像段采样与解码。

生成按档位进行：每个请求指定一个档位，模型按该档的网格尺寸逐行生成。
前缀里写明档位与描述词，图像段只允许颜色、游程长度与行尾三种 token。

两阶段的采样共用这些原语：阶段一从条件段续写整张粗网格图；阶段二把粗图段接在
条件段之后作为前缀，续写细块。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .device import maybe_autocast
from .runs import decode_rows, parse_rows
from .tokens import TokenLayout


@dataclass(frozen=True)
class Condition:
    """一次生成请求的条件：描述词与分辨率档位。"""

    words: list[int]
    tier: int = 2


def build_prefix(layout: TokenLayout, condition: Condition) -> np.ndarray:
    """把条件拼成阶段一的前缀，末端带 IMG_START，之后由模型续写粗网格图。"""
    sequence = [layout.bos, layout.grid_id(condition.tier)]
    sequence.extend(layout.tag_id(index) for index in condition.words)
    sequence.extend((layout.sep, layout.img_start))
    return np.asarray(sequence, dtype=np.int64)


def build_prefix_stage_two(
    layout: TokenLayout, condition: Condition, coarse: Sequence[int]
) -> np.ndarray:
    """把条件与粗图段拼成阶段二的前缀，末端带 IMG_START，之后由模型续写细块。

    ``coarse`` 是粗图区域的游程 token（含行尾），按编码时的顺序给出。
    """
    sequence = [layout.bos, layout.grid_id(condition.tier)]
    sequence.extend(layout.tag_id(index) for index in condition.words)
    sequence.extend((layout.sep, layout.coarse_start))
    sequence.extend(coarse)
    sequence.extend((layout.coarse_end, layout.img_start))
    return np.asarray(sequence, dtype=np.int64)


def image_mask(layout: TokenLayout, device: torch.device) -> torch.Tensor:
    """图像段可选的 token：调色板下标、游程长度、行宽、行尾，以及收尾的 IMG_END。

    IMG_END 必须放开：采样按停止符判断收尾，把它掩掉之后模型永远无法结束，
    只能一直生成到 token 上限。实测会出现十六行的图生成九十六行、六十四行的
    图生成一百六十八行，都是撞上限所致。
    """
    start, stop = layout.image_slice
    mask = torch.zeros(layout.vocab_size, dtype=torch.bool, device=device)
    # 零号色表示透明，而制备数据里没有透明像素；放开它只会让模型整片输出空白
    mask[start + 1 : stop] = True
    mask[layout.img_end] = True
    return mask


def colour_candidates(palette: np.ndarray, region: np.ndarray, radius: float) -> np.ndarray:
    """粗图区域里出现的颜色附近的所有调色板下标，作为该块的候选色。

    细像素与它所在粗格的颜色距离中位只有二点八（随机取两色为一百五十七），
    因此把候选色限制在这个邻域内是安全的，同时能消掉块与块之间的颜色跳变。

    返回的是颜色 token 的取值，即调色板下标加一。
    """
    seeds = np.unique(region[region > 0] - 1)
    if seeds.size == 0:
        return np.arange(1, len(palette) + 1)
    values = palette.astype(np.float32)
    distance = np.linalg.norm(
        values[None, :, :] - values[seeds][:, None, :], axis=2
    )
    return np.flatnonzero((distance <= radius).any(axis=0)) + 1


class RowGrammar:
    """按格式约束解码：每行铺满给定列数，行数固定，行内交替出现颜色与游程长度。

    行宽与行数由档位完全决定，生成时不必再猜。约束掉这两项之后，模型只需负责
    颜色与分段，自由生成的结构偏差不再累积成错位的画面。

    可选的 ``colour_ids`` 按行给出候选色，用于把每一块的颜色限制在它粗图的邻域内。

    状态按行推进，每次只处理新出现的 token，避免逐步重扫整条序列。
    """

    def __init__(
        self,
        layout: TokenLayout,
        heights: Sequence[int],
        widths: Sequence[int],
        device: torch.device,
        colour_ids: Sequence[np.ndarray] | None = None,
    ) -> None:
        if len(heights) != len(widths):
            raise ValueError(f"行数与列数的数量不一致：{len(heights)} 对 {len(widths)}")
        for width in widths:
            if not 1 <= width <= layout.max_run:
                raise ValueError(f"列数 {width} 超出可表示范围 1…{layout.max_run}")
        if colour_ids is not None and len(colour_ids) != len(widths):
            raise ValueError(f"候选色的行数 {len(colour_ids)} 与批 {len(widths)} 不一致")
        self.layout = layout
        self.heights = list(heights)
        self.widths = list(widths)
        self.device = device
        self.rows = [0] * len(self.widths)
        self.remaining = list(self.widths)
        self.phase = ["width"] * len(self.widths)
        self.seen = [0] * len(self.widths)
        # 每种阶段的可选集都是固定的，预先叠成一张表，逐步只做一次按行查表。
        # 每步重新分配整张掩码是生成耗时的大头
        self._table, self._keys, self._colour_key = self._build_table(layout, colour_ids)

    @staticmethod
    def _build_table(
        layout: TokenLayout, colour_ids: Sequence[np.ndarray] | None
    ) -> tuple[torch.Tensor, dict[tuple, int], list[int]]:
        """把各阶段的可选集叠成 (阶段数, 词表) 的布尔表，并给出阶段到行号的映射。"""
        entries: list[list[int]] = [list(range(1, layout.n_color))]
        keys: dict[tuple, int] = {("colour", 0): 0}
        for width in range(1, layout.max_run + 1):
            keys[("width", width)] = len(entries)
            entries.append([layout.width_id(width)])
        for remaining in range(1, layout.max_run + 1):
            keys[("length", remaining)] = len(entries)
            entries.append([layout.n_color + length - 1 for length in range(1, remaining + 1)])
        keys[("row_end", 0)] = len(entries)
        entries.append([layout.row_end])
        keys[("img_end", 0)] = len(entries)
        entries.append([layout.img_end])

        extra = 0 if colour_ids is None else len(colour_ids)
        table = torch.zeros(len(entries) + extra, layout.vocab_size, dtype=torch.bool)
        for index, allowed in enumerate(entries):
            table[index, allowed] = True

        # 逐行的候选色各占一行，颜色阶段按行取各自的集合
        colour_key: list[int] = []
        for row, allowed in enumerate(colour_ids or ()):
            if allowed.size == 0:
                raise ValueError(f"第 {row} 行的候选色为空")
            position = len(entries) + row
            table[position, allowed] = True
            colour_key.append(position)
        return table, keys, colour_key

    def allow(self, codes: list[list[int]], step: int) -> torch.Tensor:
        """返回 (batch, 词表) 的可选掩码。``step`` 由采样循环给出，状态自持不依赖它。"""
        del step
        picks = torch.empty(len(codes), dtype=torch.long)
        for row, sequence in enumerate(codes):
            self._advance(row, sequence)
            picks[row] = self._key(row)
        return self._table[picks].to(self.device)

    def _key(self, row: int) -> int:
        phase = self.phase[row]
        if phase == "width":
            return self._keys[("width", self.widths[row])]
        if phase == "colour":
            return self._colour_key[row] if self._colour_key else self._keys[("colour", 0)]
        if phase == "length":
            return self._keys[("length", max(1, min(self.remaining[row], self.layout.max_run)))]
        if phase == "row_end":
            return self._keys[("row_end", 0)]
        return self._keys[("img_end", 0)]

    def _advance(self, row: int, sequence: list[int]) -> None:
        """把该行新出现的 token 吃掉，推进状态。"""
        while self.seen[row] < len(sequence):
            token = sequence[self.seen[row]]
            self.seen[row] += 1
            phase = self.phase[row]
            if phase == "width":
                self.phase[row] = "colour"
            elif phase == "colour":
                self.phase[row] = "length"
            elif phase == "length":
                used = token - self.layout.n_color + 1
                self.remaining[row] -= used
                self.phase[row] = "row_end" if self.remaining[row] <= 0 else "colour"
            elif phase == "row_end":
                self.rows[row] += 1
                if self.rows[row] >= self.heights[row]:
                    self.phase[row] = "stop"
                else:
                    self.phase[row] = "width"
                    self.remaining[row] = self.widths[row]
            elif phase == "stop":
                self.phase[row] = "done"


@torch.no_grad()
def sample_codes(
    model,
    prefix: torch.Tensor,
    device: torch.device,
    temperature: float = 0.9,
    top_k: int = 64,
    max_tokens: int = 1600,
    use_amp: bool = False,
    generator: torch.Generator | None = None,
    height: Sequence[int] | None = None,
    width: Sequence[int] | None = None,
    colour_ids: Sequence[np.ndarray] | None = None,
) -> list[list[int]]:
    """按批采样图像段，返回每条样本生成的 token（到 IMG_END 为止）。

    给出 ``height`` 与 ``width`` 时按格式约束解码，每条的列数与行数严格等于对应档位
    规定的值，行内游程也恰好铺满；省略时只放开格式允许的词类，行数与列数由模型
    自行决定。三个参数按批内顺序逐条给出。``colour_ids`` 限制每条的候选色。
    """
    layout = model.cfg.layout
    grammar = (
        RowGrammar(layout, height, width, device, colour_ids)
        if height is not None and width is not None
        else None
    )
    # 有语法约束时静态掩码是多余的：各阶段的可选集已经限定了词类，
    # 再叠一层只会多一次整表掩码
    mask = None if grammar is not None else image_mask(layout, device)
    with maybe_autocast(device, use_amp):
        return model.generate_batch(
            prefix,
            max_tokens,
            temperature=temperature,
            top_k=top_k,
            generator=generator,
            stop_tokens={layout.img_end},
            sample_rows=top_k,
            allowed_tokens=mask,
            token_filter=grammar.allow if grammar is not None else None,
        )


def sequence_to_grid(
    sequence: Sequence[int], layout: TokenLayout, height: int, width: int | None = None
) -> tuple[np.ndarray, int]:
    """把图像段的 token 序列解成 ``height × width`` 的调色板下标图，返回 (图, 完成的行数)。

    序列可以是整条（含 BOS、条件标记、描述词、粗图段），本函数先裁到最后一个
    IMG_START 与 IMG_END 之间。裁剪是必须的：描述词的下标与调色板下标落在同一段
    区间里，不裁剪会把它们当成颜色；阶段二的粗图段同理。

    生成可能中途停止，缺的行保持 0 号色（透明）。``width`` 省略时按正方形处理。
    每行用它自己声明的宽度；某行没有声明时取 ``width``。
    """
    if width is None:
        width = height
    values = list(sequence)
    positions = [index for index, token in enumerate(values) if token == layout.img_start]
    if positions:
        values = values[positions[-1] + 1 :]
    if layout.img_end in values:
        values = values[: values.index(layout.img_end)]
    values = [token for token in values if token <= layout.row_end]
    rows = parse_rows(values, layout.n_color, layout.max_run, layout.width_start)[:height]
    out = decode_rows(rows, width)
    if out.shape[0] < height:
        out = np.pad(out, ((0, height - out.shape[0]), (0, 0)), mode="constant")
    if out.shape[1] < width:
        out = np.pad(out, ((0, 0), (0, width - out.shape[1])), mode="constant")
    return out, len(rows)


def grid_to_rgba(grid: np.ndarray, palette: np.ndarray, scale: int = 1) -> np.ndarray:
    """把下标图渲染成 RGBA。

    码值 0 表示透明，其余码值等于调色板下标加一（整理时整体偏移，把 0 让给透明），
    因此查表要减一。
    """
    rgba = np.zeros((*grid.shape, 4), dtype=np.uint8)
    opaque = grid > 0
    if opaque.any():
        index = (grid[opaque] - 1).clip(0, len(palette) - 1)
        rgba[opaque, :3] = palette[index]
        rgba[opaque, 3] = 255
    if scale > 1:
        rgba = np.repeat(np.repeat(rgba, scale, axis=0), scale, axis=1)
    return rgba
