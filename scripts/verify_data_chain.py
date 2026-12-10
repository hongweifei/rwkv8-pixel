"""复核编排产物：从原图重算像素化结果，与已保存的 token 逐像素比对。

覆盖两处最容易出偏差的地方：颜色段与长度段的边界、粗网格取众数时的平局。
任何一处错位都会让模型学到偏移一个像素的图像，而且不会从损失上暴露出来。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "src")

from pixel.convert import PixelizeOptions, pixelize  # noqa: E402
from pixel.data.dataset import build_layout  # noqa: E402
from pixel.data.prepare import _Encoder, _spread  # noqa: E402
from pixel.palette import PaletteMapper  # noqa: E402
from pixel.runs import decode_rows, parse_rows  # noqa: E402
from pixel.tiers import tiers_for_size  # noqa: E402
from pixel.twostage import split_blocks  # noqa: E402


def decode_stage(tokens, offsets, index: int, layout, width: int) -> np.ndarray:
    """取第 ``index`` 条样本的图像段并解成下标图。"""
    sequence = tokens[offsets[index] : offsets[index + 1]]
    start = int(np.flatnonzero(sequence == layout.img_start)[-1]) + 1
    stop = int(np.flatnonzero(sequence == layout.img_end)[-1])
    parsed = parse_rows(
        sequence[start:stop].tolist(), layout.n_color, layout.max_run, layout.width_start
    )
    return decode_rows(parsed, width)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage"))
    parser.add_argument("--images", type=Path, default=Path("data/illustration"))
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()

    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    layout = build_layout(meta)
    palette = np.load(args.data / "palette.npy")
    if len(palette) >= layout.n_color:
        raise SystemExit(f"颜色段容量 {layout.n_color} 容不下 {len(palette)} 个颜色")
    mapper = PaletteMapper(palette, meta["n_exact"], meta["uniform_bits"])

    entries: list[dict] = []
    with (args.images / "tags.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                entries.append(json.loads(line))

    # 两个阶段的 token 文件都在几百兆以上，只读一次并常驻
    tokens_one = np.load(args.data / "stage1" / "tokens.npy", mmap_mode="r")
    offsets_one = np.load(args.data / "stage1" / "offsets.npy")
    tokens_two = np.load(args.data / "stage2" / "tokens.npy", mmap_mode="r")
    offsets_two = np.load(args.data / "stage2" / "offsets.npy")

    stage_one = 0
    stage_two = 0
    checked = 0
    # 阶段一每条记录一个样本，阶段二每个块一个样本，两者的下标各自累加
    stage_two_index = 0
    for entry in entries:
        with Image.open(args.images / "images" / f"{entry['post_id']}.jpg") as handle:
            original = handle.convert("RGBA")
        for tier in tiers_for_size(*original.size):
            if checked >= args.count:
                break
            small = pixelize(original, PixelizeOptions(size=(tier.width, tier.height)))
            fine = _Encoder._codes(small, mapper, tier.width, tier.height)
            expect_coarse = _Encoder._downsample(fine, tier.coarse_height, tier.coarse_width)

            got_coarse = decode_stage(
                tokens_one, offsets_one, checked, layout, tier.coarse_width
            )
            if not np.array_equal(got_coarse, expect_coarse):
                stage_one += 1
                print(
                    f"  阶段一不符 {entry['post_id']} 档位 {tier.index}: "
                    f"{int((got_coarse != expect_coarse).sum())} 个像素"
                )

            blocks = _spread(
                split_blocks(fine, expect_coarse, tier.ratio, tier.block),
                meta.get("stage_two_blocks"),
            )
            for offset, sample in enumerate(blocks):
                got_block = decode_stage(
                    tokens_two, offsets_two, stage_two_index + offset, layout, sample.fine.shape[1]
                )
                if not np.array_equal(got_block, sample.fine):
                    stage_two += 1
                    print(
                        f"  阶段二不符 {entry['post_id']} 档位 {tier.index} 块 {offset}: "
                        f"{int((got_block != sample.fine).sum())} 个像素"
                    )
            stage_two_index += len(blocks)
            checked += 1
        if checked >= args.count:
            break

    print(f"复核 {checked} 条：阶段一不符 {stage_one}，阶段二不符 {stage_two}")


if __name__ == "__main__":
    main()
