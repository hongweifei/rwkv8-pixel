"""全局调色板：把像素画的颜色压到固定大小的查找表里。

像素画的颜色既稀疏又精确：一张精灵图平均只有 6 种颜色，全库则有十几万种精确 RGB。
单纯按频次取精确颜色会在低频色上退得很远——4,096 个最常用色只能精确覆盖 52% 的
像素，剩下 48% 的最近邻平均距离高达 69（0–255 通道尺度），边缘与高光被抹成远色。

所以调色板取两段结构::

    [0, n_exact)                按频次取的精确颜色，命中即无损
    [n_exact, n_exact + 2^(3b))  每通道 b 位的均匀格，未命中的颜色在这里就近取

精确段吃掉最常见的颜色，均匀段给其余颜色一个可预测的误差上界：b 位时单通道误差
不超过半个格，三维距离不超过 ``sqrt(3) * 128 / 2^b``。实测 1,024 精确 + 4 bit 均匀
（合计 5,120 色）的平均误差 4.96，均用频次色取 4,096 色则是 69，差一个量级。

调色板的颜色不需要训练：模型只预测下标，解码端直接查表，重建误差只来自调色板覆盖。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

# 均匀段的位数。4 位即每通道 16 级、合计 4096 色，与精确段相加约 6 千个下标，
# 词表里颜色段占这个数，其余标记不到 20 个
UNIFORM_BITS = 4


def _to_key(rgb: np.ndarray) -> np.ndarray:
    """把 (N, 3) 的 uint8 颜色压成 24 bit 整数键。"""
    rgb = rgb.astype(np.int64)
    return (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]


def uniform_grid(bits: int = UNIFORM_BITS) -> np.ndarray:
    """每通道 ``bits`` 位均匀格的中心色，(2^(3b), 3) 的 uint8。"""
    levels = 1 << bits
    step = 256 // levels
    # 每级取区间中点，最大偏差是半个格
    values = np.clip(np.arange(levels) * step + step // 2, 0, 255).astype(np.uint8)
    red, green, blue = np.meshgrid(values, values, values, indexing="ij")
    return np.stack([red.ravel(), green.ravel(), blue.ravel()], axis=1)


def palette_from_counts(
    counts: Counter[int], n_exact: int, bits: int = UNIFORM_BITS
) -> np.ndarray:
    """选出 ``n_exact`` 个代表色，再接一段均匀格，返回 (总数, 3) 的 uint8 调色板。

    单纯按频次取色会让调色板挤在少数高频区域：插画背景是大面积白色，实测全部
    十六万种高频色里亮度在 192 以上的占 65.5%，前 1024 色里 271 个的三通道都
    超过 240。模型因此把「高频 token」学成一片白，生成结果是空白色块。

    所以分两步选色：

    1. 按亮度分层，每层分配固定名额，保证暗部与中间调不被亮部挤掉
    2. 每层内部按色彩空间格子取代表色，格子权重是该格所有颜色的频次和

    这样调色板既覆盖整个色彩空间，又让常用的颜色排在下标较小的位置。
    颜色统计由调用方完成，因为它需要知道各数据源的读取方式。
    """
    if len(counts) < n_exact:
        raise ValueError(f"统计到的精确色只有 {len(counts)} 个，少于精确段容量 {n_exact}")

    chosen = _select_by_zone(counts, n_exact)
    ordered = np.array(chosen, dtype=np.int64)
    exact = np.stack(
        [(ordered >> 16) & 0xFF, (ordered >> 8) & 0xFF, ordered & 0xFF], axis=1
    ).astype(np.uint8)
    return np.concatenate([exact, uniform_grid(bits)], axis=0)


# 按亮度分层的边界与各层名额占比。暗部与中间调在数据里天然稀少，
# 按频次取色会把它们挤出去，而它们正是形体轮廓与阴影所在
ZONES: tuple[tuple[int, float], ...] = (
    (64, 0.18),
    (128, 0.16),
    (192, 0.20),
    (224, 0.22),
    (256, 0.24),
)


def _select_by_zone(counts: Counter[int], n_exact: int) -> list[int]:
    """按亮度分层选色，每层内部按色彩空间格子取代表色。

    每层名额固定，层内按格子总频次排序。选完之后整体按频次重排：模型倾向于
    取低下标 token，若把某一层整体放在前面，生成结果会偏向该层的色调。
    若某层的颜色种类不足名额，剩余名额按全局频次补齐，保证精确段填满。
    """
    # 每层的颜色按亮度归入
    buckets: list[list[tuple[int, int]]] = [[] for _ in ZONES]
    for key, number in counts.items():
        luminance = (((key >> 16) & 0xFF) + ((key >> 8) & 0xFF) + (key & 0xFF)) / 3
        for index, (upper, _) in enumerate(ZONES):
            if luminance < upper:
                buckets[index].append((key, number))
                break

    chosen: list[int] = []
    taken: set[int] = set()
    for (_, share), members in zip(ZONES, buckets, strict=True):
        quota = max(1, int(n_exact * share))
        picks = _bucketize_members(members, quota * 6)[:quota]
        chosen.extend(picks)
        taken.update(picks)

    # 名额不足时按全局频次补齐
    if len(chosen) < n_exact:
        for key, _ in counts.most_common():
            if len(chosen) >= n_exact:
                break
            if key not in taken:
                chosen.append(key)
                taken.add(key)

    # 整体按频次重排，避免某一层的色调占据全部低下标
    chosen = chosen[:n_exact]
    return sorted(chosen, key=lambda key: counts[key], reverse=True)


def _bucketize_members(members: list[tuple[int, int]], target_cells: int) -> list[int]:
    """把一组颜色按空间格子分组，返回按格子总频次降序排列的代表色。"""
    if not members:
        return []
    # 每通道的量化位数：使格子数接近目标，格子越细保留的细节越多
    side = max(1, min(256, round(max(1, target_cells) ** (1 / 3))))
    shift = max(0, 8 - (side - 1).bit_length())

    groups: dict[int, list[tuple[int, int]]] = {}
    for key, number in members:
        bucket = (
            ((key >> (16 + shift)) << 16)
            | (((key >> (8 + shift)) & 0xFF) << 8)
            | ((key >> shift) & 0xFF)
        )
        groups.setdefault(bucket, []).append((key, number))

    cells: list[tuple[int, int]] = []
    for group in groups.values():
        best = max(group, key=lambda item: item[1])
        total = sum(number for _, number in group)
        cells.append((total, best[0]))
    cells.sort(key=lambda item: item[0], reverse=True)
    return [key for _, key in cells]


def save_palette(palette: np.ndarray, path: Path) -> None:
    np.save(path, palette)


def load_palette(path: Path) -> np.ndarray:
    return np.load(path)


class PaletteMapper:
    """把任意 RGB 像素映射到调色板下标。

    分两段查：

    1. 精确段用一张 24 bit 全空间查找表，把颜色键当数组下标直接取。表长 2^24、
       元素 int32，共 64 MiB。实测约一半像素能在这里无损命中。
    2. 未命中的落到均匀段，下标由每通道右移 ``bits`` 位直接算出，不需要算距离。

    两条路径都是 O(1) 的向量化索引，整张图一次算完。
    """

    def __init__(self, palette: np.ndarray, n_exact: int, bits: int = UNIFORM_BITS) -> None:
        self.palette = np.ascontiguousarray(palette, dtype=np.uint8)
        self.n_exact = n_exact
        self.bits = bits
        self.shift = 8 - bits
        self._exact = self._build_exact_table(self.palette[:n_exact])

    @staticmethod
    def _build_exact_table(exact: np.ndarray) -> np.ndarray:
        """精确 RGB → 下标的全空间查找表。同一颜色取第一个。"""
        keys = _to_key(exact)
        table = np.full(1 << 24, -1, dtype=np.int32)
        for index, key in enumerate(keys.tolist()):
            if table[key] < 0:
                table[key] = index
        return table

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """(N, 3) 的 uint8 → (N,) 的 int64 调色板下标。"""
        flat = rgb.astype(np.uint8).reshape(-1, 3)
        keys = _to_key(flat)
        out = self._exact[keys].astype(np.int64)

        missing = out < 0
        if missing.any():
            # 均匀段内部按 (r, g, b) 的字典序展开，与 uniform_grid 的 meshgrid 顺序一致
            levels = flat[missing] >> self.shift
            cells = (
                (levels[:, 0].astype(np.int64) << (2 * self.bits))
                | (levels[:, 1].astype(np.int64) << self.bits)
                | levels[:, 2]
            )
            out[missing] = self.n_exact + cells
        return out
