"""多分辨率档位：按精灵图的原生像素网格分档，而不是把大图缩到小图。

AMBER 的实测分布决定了档位怎么切：72.5% 的精灵原生尺寸不超过 32 像素，
只有 27.5% 真正画在 64 网格上。统一按 64×64 输出时，七成样本的大部分 token
都在说「这里是透明的」，算力与容量都浪费在画布尺寸上。

分档的依据是像素倍率：一个美术像素占 s×s 个画布像素时，原生尺寸就是 ``64 // s``。
倍率从像素本身量出来，做法是在内容区域内找最小的、能让每个 s×s 块基本同色的周期。

档位取 16、32、64 三档。原生尺寸 8…16 归 16 档，17…32 归 32 档，33…64 归 64 档。
宁可选大一档也不选小一档：选小档会把美术像素合并，信息不可恢复；选大档只是四周
多一圈透明，代价可控。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 三档的网格边长。序列长度与面积成正比，16 档约 200 token，32 档约 500，64 档约 1100
GRID_SIZES: tuple[int, ...] = (16, 32, 64)

# 允许的原生最小尺寸。比 8 还小的图在 16 档里会缩到不足一个美术像素可辨的程度
MIN_NATIVE = 8


@dataclass(frozen=True)
class Tier:
    """一个分辨率档位。"""

    index: int
    grid: int

    @property
    def cells(self) -> int:
        return self.grid * self.grid


def crop_to_content(pixels: np.ndarray) -> np.ndarray:
    """裁掉四周全透明的行与列。

    画布居中放置时四周的空白不属于内容，先裁掉再判断倍率与对齐，
    模型就不必把「留白多少」也当成要学的东西。
    """
    if not pixels.any():
        return pixels
    rows = np.flatnonzero(pixels.any(axis=1))
    cols = np.flatnonzero(pixels.any(axis=0))
    return pixels[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def _agreement(pixels: np.ndarray, scale: int) -> float | None:
    """在给定倍率下，s×s 块内同色的比例；尺寸放不进整块时返回 None。"""
    height, width = pixels.shape
    if height < scale or width < scale:
        return None
    height -= height % scale
    width -= width % scale
    blocks = pixels[:height, :width].reshape(height // scale, scale, width // scale, scale)
    first = np.broadcast_to(blocks[:, :1, :, :1], blocks.shape)
    return float((blocks == first).mean())


def detect_pixel_scale(pixels: np.ndarray, max_scale: int = 8, tolerance: float = 0.995) -> int:
    """量出一张精灵图的像素倍率，返回 1…``max_scale``。

    ``pixels`` 是 (H, W) 的整数标记图（0 表示透明，其余为颜色下标）。检测前先裁到
    内容区：画布四周的留白会让整张图在任何倍率下都不满足分块同色，而留白本身
    与画法无关。

    取所有达标倍率中**最大**的那个。这一条来自实测：按最小达标倍率取时，与 AMBER
    标注的 ``pixel_scale`` 一致率只有 53.4%，偏差全部集中在 4→2 与 6→2——四倍放大
    的图在每个 2×2 块内也同色，所以 2 永远成立，取小值就系统性低估。取最大值后
    一致率 99.9%（1,000 张里仅 1 张不同）。

    容差取 0.995，容许千分之五的块不一致——放大后的边缘描边会出现单个像素的差异。
    """
    content = crop_to_content(pixels)
    if content.size == 0:
        return 1
    for scale in range(max_scale, 1, -1):
        agree = _agreement(content, scale)
        if agree is not None and agree >= tolerance:
            return scale
    return 1


def tier_for(scale: int, canvas: int = 64) -> Tier:
    """把像素倍率映射到档位。

    原生尺寸落在哪一档就取哪一档；超出最大档时取最大档。
    """
    native = canvas // max(1, scale)
    for index, grid in enumerate(GRID_SIZES):
        if native <= grid:
            return Tier(index=index, grid=grid)
    return Tier(index=len(GRID_SIZES) - 1, grid=GRID_SIZES[-1])


def native_pixels(pixels: np.ndarray, scale: int) -> np.ndarray:
    """按倍率把画布还原到原生像素图，取每块的首像素。"""
    if scale <= 1:
        return pixels
    height, width = pixels.shape
    height -= height % scale
    width -= width % scale
    return pixels[:height:scale, :width:scale]


def fit_to_tier(pixels: np.ndarray, tier: Tier) -> np.ndarray:
    """把原生像素图按整数倍放大后居中放进该档的网格。

    输入是已经还原到原生尺寸的图，输出是 ``grid × grid`` 的标记图，0 为透明。
    放大倍数取 ``tier.grid // max(h, w)`` 向下取整、至少 1；超出一档时裁掉多余部分。
    """
    height, width = pixels.shape
    if height > tier.grid or width > tier.grid:
        pixels = pixels[: tier.grid, : tier.grid]
        height, width = pixels.shape
    factor = max(1, tier.grid // max(height, width))
    scaled = np.repeat(np.repeat(pixels, factor, axis=0), factor, axis=1)
    out = np.zeros((tier.grid, tier.grid), dtype=pixels.dtype)
    top = (tier.grid - scaled.shape[0]) // 2
    left = (tier.grid - scaled.shape[1]) // 2
    out[top : top + scaled.shape[0], left : left + scaled.shape[1]] = scaled
    return out


def grid_to_tier(pixels: np.ndarray, tier: Tier, canvas: int = 64) -> np.ndarray:
    """从任意画布尺寸得到该档位的网格图：先量倍率、还原原生、再居中放大。"""
    content = crop_to_content(pixels)
    if content.size == 0:
        return np.zeros((tier.grid, tier.grid), dtype=pixels.dtype)
    scale = detect_pixel_scale(content)
    native = native_pixels(content, scale)
    return fit_to_tier(native, tier)
