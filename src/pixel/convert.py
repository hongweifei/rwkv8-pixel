"""把普通插画转换成像素画。

转换只做像素化本身：把图像规整到整数网格，每个网格单元保留其覆盖区域的代表色，
再用一次轻度锐化补回降采样丢失的边缘定义。抠背景、描边、强制收敛色数都会丢弃
原图信息，因此默认不做。

忠实度由两个量决定：网格边长决定细节量，调色板容量决定颜色误差。转换阶段只负责
前者，颜色量化留给统一的全局调色板，避免两次量化叠加误差。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class PixelizeOptions:
    """转换参数。"""

    # 输出的像素网格边长，长边对齐到该值，短边按比例
    grid: int = 256
    # 直接指定输出的宽高，优先于 ``grid``。档位的尺寸是精确的，用这个字段
    # 一步到位，避免先按长边对齐、再缩到目标所产生的二次重采样
    size: tuple[int, int] | None = None
    # 锐化强度。实测反锐化的过冲会拉低保真度，默认关闭
    sharpen: float = 0.0
    # 锐化半径，单位为网格像素
    sharpen_radius: float = 1.0
    # 是否保留原图的透明度。原图全不透明时不起作用
    keep_alpha: bool = True
    # 额外的每图颜色上限，0 表示不做，交给全局调色板
    colors: int = 0


def _target_size(width: int, height: int, grid: int) -> tuple[int, int]:
    """按长边对齐到 ``grid`` 计算输出尺寸，保持原始宽高比。"""
    scale = grid / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _quantize(pixels: np.ndarray, colors: int) -> np.ndarray:
    """把像素收敛到 ``colors`` 个代表色，用中位切分。

    ``colors`` 为 0 时直接返回原像素。每图独立量化只作为可选步骤，
    默认交给全局调色板处理，两者同时做会叠加误差。
    """
    if colors <= 0:
        return pixels
    flat = pixels.reshape(-1, 3).astype(np.int16)
    boxes = [flat]
    while len(boxes) < colors:
        largest = max(range(len(boxes)), key=lambda index: len(boxes[index]))
        box = boxes.pop(largest)
        if len(box) < 2:
            boxes.append(box)
            break
        spread = box.max(axis=0) - box.min(axis=0)
        channel = int(spread.argmax())
        order = np.argsort(box[:, channel], kind="stable")
        middle = len(box) // 2
        boxes.append(box[order[:middle]])
        boxes.append(box[order[middle:]])
    palette_entries = np.clip(np.stack([box.mean(axis=0) for box in boxes if len(box)]), 0, 255).astype(np.uint8)

    # 距离用 float32 计算：int16 下 (a-b)² 可达 65025，超过 32767 会回绕
    table = palette_entries.astype(np.float32)
    source = pixels.reshape(-1, 3).astype(np.float32)
    out = np.empty(source.shape, dtype=np.float32)
    for start in range(0, len(source), 8192):
        block = source[start : start + 8192]
        distance = ((block[:, None, :] - table[None, :, :]) ** 2).sum(axis=2)
        out[start : start + 8192] = table[distance.argmin(axis=1)]
    return out.reshape(pixels.shape).astype(np.uint8)


def pixelize(image: Image.Image, options: PixelizeOptions) -> Image.Image:
    """把一张插画像素化，返回 RGBA。

    降采样用面积平均：每个输出像素是它所覆盖区域的均值，这正是网格单元的代表色，
    不会像双线性那样把邻域信息混进来。
    """
    rgba = image.convert("RGBA")
    width, height = rgba.size
    if width == 0 or height == 0:
        raise ValueError("输入图的尺寸为 0")

    target = options.size or _target_size(width, height, options.grid)
    # 面积平均只在缩小时正确；放大时它会退化为最近邻，这里按方向选择
    shrinking = target[0] <= width and target[1] <= height
    resample = Image.BOX if shrinking else Image.LANCZOS
    small = rgba.resize(target, resample)

    if options.sharpen > 0:
        # 面积的均值会让边缘变软，轻度反锐化把它补回；半径以网格像素计
        small = small.filter(
            ImageFilter.UnsharpMask(radius=options.sharpen_radius, percent=int(80 * options.sharpen), threshold=0)
        )

    if options.colors > 0:
        pixels = np.asarray(small).copy()
        opaque = pixels[..., 3] > 0
        if opaque.any():
            # opaque 是二维掩码，pixels[opaque] 取到 (N, 4)，三通道在末轴上
            region = pixels[opaque]
            region[:, :3] = _quantize(region[:, :3], options.colors)
            pixels[opaque] = region
        small = Image.fromarray(pixels, mode="RGBA")

    if not options.keep_alpha:
        small = small.convert("RGB").convert("RGBA")
    return small
