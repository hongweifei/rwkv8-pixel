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

import io
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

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


def _rows_from(path: Path, image_column: str, limit: int | None) -> list:
    blobs = pq.read_table(path, columns=[image_column])[image_column].to_pylist()
    return blobs[:limit] if limit is not None else blobs


def build_palette(
    roots: Sequence[Path] | Path,
    n_exact: int,
    patterns: Sequence[str] | str,
    limit_per_file: int | None = None,
    bits: int = UNIFORM_BITS,
    image_column: str = "image",
) -> np.ndarray:
    """按频次取 ``n_exact`` 个精确颜色，再接一段均匀格，返回 (总数, 3) 的 uint8 调色板。

    精确段排在前面，下标越小越常用；这让模型在开头几类上就有足够的分辨力。
    多个数据源合起来统计，因为它们共用一个调色板与一套词表。
    """
    if isinstance(roots, Path):
        roots = [roots]
    if isinstance(patterns, str):
        patterns = [patterns] * len(roots)
    if len(patterns) != len(roots):
        raise ValueError("roots 与 patterns 的数量必须一致")

    counts: Counter[int] = Counter()
    for root, pattern in zip(roots, patterns, strict=True):
        for path in sorted(Path(root).glob(pattern)):
            for blob in _rows_from(path, image_column, limit_per_file):
                if not isinstance(blob, dict) or blob.get("bytes") is None:
                    continue
                pixels = np.asarray(Image.open(io.BytesIO(blob["bytes"]))).reshape(-1, 4)
                opaque = pixels[:, 3] > 0
                if not opaque.any():
                    continue
                keys, tally = np.unique(_to_key(pixels[opaque, :3]), return_counts=True)
                counts.update(dict(zip(keys.tolist(), tally.tolist(), strict=True)))

    if len(counts) < n_exact:
        raise ValueError(f"统计到的精确色只有 {len(counts)} 个，少于精确段容量 {n_exact}")

    ordered = np.array([key for key, _ in counts.most_common(n_exact)], dtype=np.int64)
    exact = np.stack([(ordered >> 16) & 0xFF, (ordered >> 8) & 0xFF, ordered & 0xFF], axis=1).astype(np.uint8)
    grid = uniform_grid(bits)
    return np.concatenate([exact, grid], axis=0)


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
