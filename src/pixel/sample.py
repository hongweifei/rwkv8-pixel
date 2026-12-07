"""采样底层原语：前缀构造、图像段采样与解码。

生成按档位进行：每个请求指定一个档位（16/32/64），模型按该档的网格边长逐行生成。
前缀里写明档位、分级与类别，图像段只允许颜色、游程长度与行尾三种 token。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .device import maybe_autocast
from .runs import decode_rows, parse_rows
from .tokens import KINDS, RATINGS, TokenLayout


@dataclass(frozen=True)
class Condition:
    """一次生成请求的条件。"""

    words: list[int]
    rating: str = "general"
    kind: str = "unknown"
    tier: int = 2


def build_prefix(layout: TokenLayout, condition: Condition) -> np.ndarray:
    """把条件拼成前缀，末端带 IMG_START，之后由模型续写。"""
    rating = RATINGS.index(condition.rating) if condition.rating in RATINGS else 0
    kind = KINDS.index(condition.kind) if condition.kind in KINDS else KINDS.index("unknown")
    sequence = [layout.bos, layout.rating_id(rating), layout.kind_id(kind), layout.grid_id(condition.tier)]
    sequence.extend(layout.tag_id(index) for index in condition.words)
    sequence.extend((layout.sep, layout.img_start))
    return np.asarray(sequence, dtype=np.int64)


def image_mask(layout: TokenLayout, device: torch.device) -> torch.Tensor:
    """图像段可选的 token：调色板下标、游程长度与行尾。"""
    start, stop = layout.image_slice
    mask = torch.zeros(layout.vocab_size, dtype=torch.bool, device=device)
    mask[start:stop] = True
    return mask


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
) -> list[list[int]]:
    """按批采样图像段，返回每条样本生成的 token（到 IMG_END 为止）。"""
    layout = model.cfg.layout
    mask = image_mask(layout, device)
    with maybe_autocast(device, use_amp):
        return model.generate_batch(
            prefix,
            max_tokens,
            temperature=temperature,
            top_k=top_k,
            generator=generator,
            stop_tokens={layout.img_end},
            allowed_tokens=mask,
        )


def sequence_to_grid(sequence: list[int], layout: TokenLayout, grid: int) -> tuple[np.ndarray, int]:
    """把图像段的 token 序列解成 ``grid × grid`` 的调色板下标图，返回 (图, 完成的行数)。

    序列可以是整条（含 BOS、条件标记、描述词），本函数先裁到 IMG_START 与 IMG_END
    之间。裁剪是必须的：描述词的下标与调色板下标落在同一段区间里，不裁剪会把它们
    当成颜色。生成可能中途停止，缺的行保持 0 号色（透明）。
    """
    values = list(sequence)
    if layout.img_start in values:
        values = values[values.index(layout.img_start) + 1 :]
    if layout.img_end in values:
        values = values[: values.index(layout.img_end)]
    values = [token for token in values if token <= layout.row_end]
    rows = parse_rows(values, layout.n_color, layout.max_run)[:grid]
    out = decode_rows(rows, grid)
    if out.shape[0] < grid:
        out = np.pad(out, ((0, grid - out.shape[0]), (0, 0)), mode="constant")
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
