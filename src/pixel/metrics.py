"""生成结果的定量指标。

两阶段的输出都与真值配对，因此主指标是逐张的配对距离；分布层面的距离用固定的
随机投影特征估计，同一套投影下不同版本之间可比。所有指标都只依赖调色板与网格，
不涉及训练。
"""

from __future__ import annotations

import numpy as np


def to_rgb(grid: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """把下标网格转成浮点 RGB，零号下标（透明）保持全零。"""
    rgb = np.zeros(grid.shape + (3,), dtype=np.float32)
    opaque = grid > 0
    rgb[opaque] = palette[grid[opaque].astype(np.int64) - 1].astype(np.float32)
    return rgb


def mean_colour_distance(first: np.ndarray, second: np.ndarray, palette: np.ndarray) -> float:
    """两张网格在共同不透明像素上的平均 RGB 距离。"""
    keep = (first > 0) & (second > 0)
    if not keep.any():
        return float("nan")
    left = palette[first[keep].astype(np.int64) - 1].astype(np.float32)
    right = palette[second[keep].astype(np.int64) - 1].astype(np.float32)
    return float(np.linalg.norm(left - right, axis=1).mean())


def seam_ratio(grid: np.ndarray, palette: np.ndarray, block: int) -> tuple[float, float]:
    """块边界两侧的颜色差与块内相邻像素颜色差之比。

    比值为一说明边界与内部同样连续；越大说明边界处的不连续越明显。
    两侧各加一个色阶单位，块内完全同色时比值仍有定义。
    """
    rgb = to_rgb(grid, palette)
    opaque = grid > 0

    def ratio(axis: int) -> float:
        count = grid.shape[axis]
        left = np.take(rgb, np.arange(count - 1), axis=axis)
        right = np.take(rgb, np.arange(1, count), axis=axis)
        step = np.moveaxis(np.linalg.norm(left - right, axis=-1), axis, 0)
        keep = np.moveaxis(
            np.take(opaque, np.arange(count - 1), axis=axis)
            & np.take(opaque, np.arange(1, count), axis=axis),
            axis,
            0,
        )
        boundary = (np.arange(1, count) % block) == 0
        outside = step[boundary][keep[boundary]]
        inside = step[~boundary][keep[~boundary]]
        if outside.size == 0 or inside.size == 0:
            return float("nan")
        return float((outside.mean() + 1.0) / (inside.mean() + 1.0))

    return ratio(1), ratio(0)


def block_condition_distance(
    grid: np.ndarray, coarse: np.ndarray, block: int, ratio: int, palette: np.ndarray
) -> float:
    """逐块比较生成块的平均色与它粗图条件的平均色，返回平均值。

    这是块内漂移的直接度量：真实细块的均值离条件只有几个色距单位，
    自由生成时会明显偏大。
    """
    distances: list[float] = []
    for top in range(0, grid.shape[0], block):
        for left in range(0, grid.shape[1], block):
            piece = grid[top : top + block, left : left + block]
            area = coarse[
                top // ratio : top // ratio + max(1, block // ratio),
                left // ratio : left // ratio + max(1, block // ratio),
            ]
            if not (piece > 0).any() or not (area > 0).any():
                continue
            produced = to_rgb(piece, palette)[piece > 0].mean(axis=0)
            wanted = to_rgb(area, palette)[area > 0].mean(axis=0)
            distances.append(float(np.linalg.norm(produced - wanted)))
    if not distances:
        return float("nan")
    return float(np.mean(distances))


def histogram_distance(
    first: np.ndarray, second: np.ndarray, palette: np.ndarray, bins: int = 16
) -> float:
    """两张网格的颜色分布差异，每通道按 ``bins`` 级统计后取绝对差之和。"""
    left = to_rgb(first, palette)[first > 0]
    right = to_rgb(second, palette)[second > 0]
    if left.size == 0 or right.size == 0:
        return float("nan")
    total = 0.0
    for channel in range(3):
        a, _ = np.histogram(left[:, channel], bins=bins, range=(0, 255), density=False)
        b, _ = np.histogram(right[:, channel], bins=bins, range=(0, 255), density=False)
        a = a / max(1, a.sum())
        b = b / max(1, b.sum())
        total += float(np.abs(a - b).sum())
    return total / 3.0


def projection_features(
    images: np.ndarray, seed: int = 0, size: int = 256
) -> np.ndarray:
    """用固定的随机投影把一组图像压成特征，用于估计分布距离。

    投影矩阵由种子决定，同一套种子下不同版本的结果可比。输入是 (数量, 像素, 3)
    的浮点数组，输出 (数量, size)。
    """
    flat = images.reshape(images.shape[0], -1)
    generator = np.random.default_rng(seed)
    weights = generator.standard_normal((flat.shape[1], size)).astype(np.float32)
    weights /= np.sqrt(flat.shape[1])
    return flat @ weights


def _sqrtm_symmetric(matrix: np.ndarray) -> np.ndarray:
    """对称半正定矩阵的平方根，用特征分解求得。"""
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    return (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T


def feature_distance(first: np.ndarray, second: np.ndarray) -> float:
    """两组特征之间的弗雷歇距离（FID 的形式，特征由上面的随机投影给出）。

    协方差项走对称化后的特征分解：直接对非对称乘积取特征值会引入虚部，
    同一组特征自比时会得不到零。
    """
    if len(first) < 2 or len(second) < 2:
        return float("nan")
    # 先按两组的合并统计量标准化，距离因此与像素量纲无关，只反映分布的差异
    pooled = np.concatenate([first, second], axis=0)
    centre = pooled.mean(axis=0)
    spread = pooled.std(axis=0) + 1e-6
    first = (first - centre) / spread
    second = (second - centre) / spread
    mu_a = first.mean(axis=0)
    mu_b = second.mean(axis=0)
    sigma_a = np.cov(first, rowvar=False)
    sigma_b = np.cov(second, rowvar=False)
    difference = mu_a - mu_b
    root = _sqrtm_symmetric(sigma_a)
    middle = root @ sigma_b @ root
    values = np.linalg.eigvalsh((middle + middle.T) / 2.0)
    covariance_term = float(np.sum(np.sqrt(np.clip(values, 0, None))))
    distance = float(difference @ difference) + float(sigma_a.trace()) + float(
        sigma_b.trace()
    ) - 2.0 * covariance_term
    return max(0.0, distance)


def summarise(values: list[float]) -> dict[str, float]:
    """把一列逐张指标汇总成均值、中位与标准差。"""
    data = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if data.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "count": 0}
    return {
        "mean": float(data.mean()),
        "median": float(np.median(data)),
        "std": float(data.std()),
        "count": int(data.size),
    }
