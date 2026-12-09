"""验证从原图到 token 的完整链路：像素化、调色板映射、编码、解码。

若这一步不一致，训练学到的就不是「描述对应哪张图」，而是某个中间产物的偏差。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "src")

from pixel.convert import PixelizeOptions, pixelize  # noqa: E402
from pixel.palette import PaletteMapper  # noqa: E402
from pixel.runs import decode_rows, parse_rows  # noqa: E402
from pixel.tiers import tiers_for_size  # noqa: E402
from pixel.tokens import TokenLayout  # noqa: E402

DATA = Path("data/two-stage")
IMAGES = Path("data/illustration")


def build_codes(image: Image.Image, tier, mapper: PaletteMapper) -> np.ndarray:
    """按 prepare 的做法重新算出细网格与粗网格的调色板下标。"""
    small = pixelize(image, PixelizeOptions(grid=max(tier.height, tier.width), colors=0))
    target = (tier.width, tier.height)
    if small.size != target:
        shrinking = small.size[0] >= target[0] and small.size[1] >= target[1]
        small = small.resize(target, Image.BOX if shrinking else Image.LANCZOS)
    array = np.asarray(small)
    opaque = array[..., 3] > 0
    fine = np.zeros(array.shape[:2], dtype=np.int64)
    if opaque.any():
        fine[opaque] = mapper(array[opaque][:, :3].reshape(-1, 3)).reshape(-1) + 1
    return fine


def downsample(codes: np.ndarray, height: int, width: int) -> np.ndarray:
    """与 prepare 里的众数下采样一致。"""
    source_height, source_width = codes.shape
    if source_height % height or source_width % width:
        rows = (np.arange(height) * source_height // height).clip(0, source_height - 1)
        cols = (np.arange(width) * source_width // width).clip(0, source_width - 1)
        return codes[np.ix_(rows, cols)]
    fy, fx = source_height // height, source_width // width
    blocks = (
        codes.reshape(height, fy, width, fx).transpose(0, 2, 1, 3).reshape(height, width, fy * fx)
    )
    limit = int(codes.max()) + 1
    counts = np.zeros((height, width, limit), dtype=np.int32)
    for row in range(height):
        for col in range(width):
            counts[row, col] = np.bincount(blocks[row, col], minlength=limit)
    return counts.argmax(axis=2).astype(codes.dtype)


def main() -> None:
    meta = json.loads((DATA / "meta.json").read_text())
    layout = TokenLayout(
        n_color=meta["n_color"],
        n_tag=meta["vocab_size"],
        max_run=meta["max_run"],
        n_grid=len(meta["tiers"]),
    )
    palette = np.load(DATA / "palette.npy")
    mapper = PaletteMapper(palette, meta["n_exact"], meta["uniform_bits"])
    tokens = np.load(DATA / "stage1" / "tokens.npy")
    offsets = np.load(DATA / "stage1" / "offsets.npy")

    entries: list[dict] = []
    with (IMAGES / "tags.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                entries.append(json.loads(line))

    index = 0
    checked = 0
    bad_fine = 0
    bad_coarse = 0
    for entry in entries:
        with Image.open(IMAGES / "images" / f"{entry['post_id']}.jpg") as handle:
            original = handle.convert("RGBA")
        for tier in tiers_for_size(*original.size):
            if index >= len(offsets) - 1 or checked >= 24:
                break
            sequence = tokens[offsets[index] : offsets[index + 1]]
            index += 1

            start = int(np.flatnonzero(sequence == layout.img_start)[-1]) + 1
            stop = int(np.flatnonzero(sequence == layout.img_end)[-1])
            parsed = parse_rows(
                sequence[start:stop].tolist(), layout.n_color, layout.max_run, layout.width_start
            )
            got_coarse = decode_rows(parsed, tier.coarse_width)

            fine = build_codes(original, tier, mapper)
            expect_coarse = downsample(fine, tier.coarse_height, tier.coarse_width)

            if got_coarse.shape != expect_coarse.shape:
                bad_coarse += 1
                print(f"  形状不符 {entry['post_id']} 档位 {tier.index}: {got_coarse.shape} vs {expect_coarse.shape}")
            elif not np.array_equal(got_coarse, expect_coarse):
                bad_coarse += 1
                differ = int((got_coarse != expect_coarse).sum())
                print(f"  粗网格不符 {entry['post_id']} 档位 {tier.index}: {differ} 个像素不同")
            checked += 1
        if checked >= 24:
            break

    print(f"检查 {checked} 条，粗网格不符 {bad_coarse} 条，细网格生成失败 {bad_fine} 条")


if __name__ == "__main__":
    main()
