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
    mask[start:stop] = True
    mask[layout.img_end] = True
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
