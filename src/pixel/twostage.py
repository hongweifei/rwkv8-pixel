"""两阶段的样本构建：整图粗生成与逐块细化。

阶段一的样本直接编码整张粗网格图。阶段二的样本以一个细块为目标，
并把该块在粗图上对应的区域放在前缀里作为条件。

粗图与细块共用同一条网格坐标：细块边长 ``block``、放大倍数 ``ratio`` 时，
它在粗网格上覆盖 ``block // ratio`` 见方的一块。档位决定这三个量，
见 ``tiers``。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .runs import MAX_RUN, encode_image
from .tokens import TokenLayout


@dataclass(frozen=True)
class StageTwoSample:
    """一个阶段二样本：粗图条件加上一块目标细图。"""

    coarse: np.ndarray
    fine: np.ndarray
    origin: tuple[int, int]


def coarse_region(
    coarse: np.ndarray, top: int, left: int, block: int, ratio: int, margin: int = 0
) -> np.ndarray:
    """取细块在粗网格上对应的区域，可向四周各扩展 ``margin`` 个粗格。

    ``top`` 与 ``left`` 是细块在细网格上的像素坐标，除以 ``ratio`` 得到粗网格坐标。

    扩展之后相邻块的条件区域互相重叠，接缝两侧因此拿到同一片粗格信息；不扩展时
    每块只看得到自己那一片，相邻区域互不相交。窗口超出网格时按边界截断。
    """
    base = max(1, block // ratio)
    size = base + 2 * margin
    coarse_top = max(0, top // ratio - margin)
    coarse_left = max(0, left // ratio - margin)
    return coarse[coarse_top : coarse_top + size, coarse_left : coarse_left + size]


def block_origins(
    height: int, width: int, block: int, origin: tuple[int, int] = (0, 0)
) -> list[tuple[int, int]]:
    """给定起点偏移时，覆盖整张网格的块起点列表。

    起点为零时就是规则切分。起点带偏移时，先补一块贴住左上边的块，再按块长推进，
    末尾不足一块的按边界裁短。相邻块因此在偏移处重叠一小条，训练时模型据此见到
    任意偏移的对齐方式，推理时才能用重叠平均磨平接缝。
    """
    top_offset, left_offset = origin
    tops = sorted({0, *range(top_offset, height, block)})
    lefts = sorted({0, *range(left_offset, width, block)})
    return [(top, left) for top in tops for left in lefts]


def split_blocks(
    fine: np.ndarray,
    coarse: np.ndarray,
    ratio: int,
    block: int,
    margin: int = 0,
    origin: tuple[int, int] = (0, 0),
) -> list[StageTwoSample]:
    """把一张细网格图切成若干块，每块配上它在粗图上的对应区域。

    宽高可以不同。网格尺寸不是块长的整数倍时，最后一行与最后一列取到边界为止，
    允许块略小；``assemble`` 按记录的起点拼回，因此不会错位。
    """
    height, width = fine.shape
    out: list[StageTwoSample] = []
    for top, left in block_origins(height, width, block, origin):
        piece = fine[top : top + block, left : left + block]
        region = coarse_region(coarse, top, left, block, ratio, margin)
        out.append(StageTwoSample(coarse=region, fine=piece, origin=(top, left)))
    return out


def strip_origins(width: int, block: int) -> list[int]:
    """条带起点：从第零列起每条带占 block 列，末条不足时裁短。"""
    return list(range(0, width, block))


def strip_region(
    coarse: np.ndarray, left: int, block: int, ratio: int, margin: int = 0
) -> np.ndarray:
    """条带在粗图上对应的整列区域，左右各扩 margin 个粗列。

    行宽 token 的可表示上限是 max_run，而细图宽可达 256，因此条带取纵向的整列
    而不是横向的整行：列宽是块边长（至多 32），能装进行宽 token。条件区域沿纵向
    覆盖整张粗图，横向把细像素坐标除以 ratio 得到粗列坐标。
    """
    base = max(1, block // ratio)
    size = base + 2 * margin
    coarse_left = max(0, left // ratio - margin)
    return coarse[:, coarse_left : coarse_left + size]


def split_strips(
    fine: np.ndarray, coarse: np.ndarray, ratio: int, block: int, margin: int = 0
) -> list[StageTwoSample]:
    """把一张细网格图切成若干整列条带，每条配上它在粗图上对应的整列区域。

    同一列内的全部块落在同一条序列里，逐行自回归时上下相邻的块共享前文，
    纵向的块缝消失；条带之间互相独立。
    """
    height, width = fine.shape
    out: list[StageTwoSample] = []
    for left in strip_origins(width, block):
        piece = fine[:, left : left + block]
        region = strip_region(coarse, left, block, ratio, margin)
        out.append(StageTwoSample(coarse=region, fine=piece, origin=(0, left)))
    return out


def block_count(height: int, width: int, block: int) -> int:
    """给定网格尺寸与块边长时，切分得到的块数。"""
    return ((height + block - 1) // block) * ((width + block - 1) // block)


def assemble(fine_height: int, fine_width: int, samples: list[StageTwoSample]) -> np.ndarray:
    """把细化后的块拼回整图，未覆盖的位置为 0。"""
    out = np.zeros((fine_height, fine_width), dtype=np.int64)
    for sample in samples:
        top, left = sample.origin
        piece = sample.fine
        out[top : top + piece.shape[0], left : left + piece.shape[1]] = piece
    return out


def encode_grid(layout: TokenLayout, grid: np.ndarray) -> list[int]:
    """把一张网格图编码成游程 token，每行以宽度标记开头、ROW_END 收尾。"""
    sequence: list[int] = []
    for runs in encode_image(grid, layout.n_color, MAX_RUN, layout.width_start):
        sequence.extend(runs)
        sequence.append(layout.row_end)
    return sequence


def stage_one_sequence(
    layout: TokenLayout, tier: int, words: list[int], grid: np.ndarray, max_tags: int
) -> list[int]:
    """阶段一的完整序列。"""
    sequence: list[int] = [layout.bos, layout.grid_id(tier)]
    sequence.extend(layout.tag_id(index) for index in words[:max_tags])
    sequence.extend((layout.sep, layout.img_start))
    sequence.extend(encode_grid(layout, grid))
    sequence.extend((layout.img_end, layout.eos))
    return sequence


def stage_two_sequence(
    layout: TokenLayout, tier: int, words: list[int], sample: StageTwoSample, max_tags: int
) -> list[int]:
    """阶段二的完整序列：粗图条件在前，细块目标在后。"""
    sequence: list[int] = [layout.bos, layout.grid_id(tier)]
    sequence.extend(layout.tag_id(index) for index in words[:max_tags])
    sequence.extend((layout.sep, layout.coarse_start))
    sequence.extend(encode_grid(layout, sample.coarse))
    sequence.append(layout.coarse_end)
    sequence.append(layout.img_start)
    sequence.extend(encode_grid(layout, sample.fine))
    sequence.extend((layout.img_end, layout.eos))
    return sequence


def image_span(layout: TokenLayout, sequence: np.ndarray) -> int:
    """返回序列里图像段起点之后的位置偏移。

    损失只从图像段的目标开始计算，条件段（词与粗图）一律屏蔽。阶段二有两个图像段，
    只有细块那一段参与损失，因此这里返回细块的 IMG_START 下标。
    """
    positions = np.flatnonzero(sequence == layout.img_start)
    if positions.size == 0:
        raise ValueError("序列里没有 IMG_START")
    return int(positions[-1])
