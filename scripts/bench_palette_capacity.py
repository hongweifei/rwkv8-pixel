"""测量全局调色板容量。

转换后的像素画颜色分布是全部样本的并集。容量不足会让误差由调色板覆盖决定，
容量过大则白白加宽词表与输出层。这里逐档统计覆盖率与最近邻误差，找出拐点。

评估量用抽样控制：全集 31 万张在 256 网格下有约 19 亿不透明像素，全部参与
最近邻计算不可行。统计用 4000 张，评估用 200 张中的 20 万像素抽样。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "src")

from pixel.convert import PixelizeOptions, pixelize  # noqa: E402


def to_key(pixels: np.ndarray) -> np.ndarray:
    """(N, 3) 的 uint8 压成 24 bit 整数键。"""
    values = pixels.astype(np.int64)
    return (values[:, 0] << 16) | (values[:, 1] << 8) | values[:, 2]


def load_pixels(dataset: Path, rows: list[dict], options: PixelizeOptions) -> list[np.ndarray]:
    """把若干张图转成像素画，取出不透明像素的三通道值。"""
    out: list[np.ndarray] = []
    for row in rows:
        image = Image.open(dataset / "images" / f"{row['post_id']}.jpg")
        pixels = np.asarray(pixelize(image, options))
        opaque = pixels[..., 3] > 0
        if opaque.any():
            out.append(pixels[opaque][:, :3])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("../anima/data/dataset"))
    parser.add_argument("--grid", type=int, default=256)
    parser.add_argument("--samples", type=int, default=4000, help="用于统计频次的图片数量")
    parser.add_argument("--evaluate", type=int, default=200, help="用于评估的图片数量")
    parser.add_argument("--eval-pixels", type=int, default=200_000, help="评估时抽样的像素数")
    args = parser.parse_args()

    rows: list[dict] = []
    with (args.dataset / "tags.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    print(f"清单 {len(rows)} 条，网格 {args.grid}", flush=True)

    options = PixelizeOptions(grid=args.grid)
    counts: Counter[int] = Counter()
    for index, chunk in enumerate(load_pixels(args.dataset, rows[: args.samples], options)):
        keys, tally = np.unique(to_key(chunk), return_counts=True)
        counts.update(dict(zip(keys.tolist(), tally.tolist(), strict=True)))
        if (index + 1) % 1000 == 0:
            print(f"  已统计 {index + 1} 张，累计 {len(counts):,} 种颜色", flush=True)

    total = sum(counts.values())
    ordered = counts.most_common()
    print(f"\n统计到 {len(ordered):,} 种精确颜色，{total:,} 个不透明像素", flush=True)

    eval_chunks = load_pixels(
        args.dataset, rows[args.samples : args.samples + args.evaluate], options
    )
    merged = np.concatenate(eval_chunks).astype(np.int32)
    rng = np.random.default_rng(0)
    # 抽样评估，控制最近邻计算的规模
    take = min(args.eval_pixels, len(merged))
    picked = merged[rng.choice(len(merged), size=take, replace=False)]
    print(f"评估集 {len(eval_chunks)} 张，抽样 {take:,} 个像素\n", flush=True)

    print("容量     覆盖率    平均距离   命中率   中位距离")
    for capacity in (1024, 2048, 4096, 8192, 16384, 32768):
        if capacity > len(ordered):
            break
        chosen = np.array([key for key, _ in ordered[:capacity]], dtype=np.int64)
        palette = np.stack([(chosen >> 16) & 0xFF, (chosen >> 8) & 0xFF, chosen & 0xFF], axis=1).astype(np.int32)
        covered = sum(value for _, value in ordered[:capacity]) / total

        nearest = np.empty(len(picked), dtype=np.float32)
        for start in range(0, len(picked), 8192):
            block = picked[start : start + 8192]
            distance = ((block[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2)
            nearest[start : start + 8192] = np.sqrt(distance.min(axis=1))
        print(
            f"{capacity:6d}  {covered:7.4f}  {nearest.mean():8.3f}  "
            f"{(nearest == 0).mean():6.4f}  {np.median(nearest):8.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
