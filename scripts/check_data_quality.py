"""核对训练数据的实际质量与两阶段的样本量关系。

回答两个问题：各分辨率档位实际用到哪些；两阶段的样本数为何不同。
同时把验证集的样本按「原图、细网格、粗网格」三种形态并排渲染，直接看出
粗网格是否还能辨认，以及细网格相对原图的损失有多大。
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "src")

from pixel.convert import PixelizeOptions, pixelize  # noqa: E402
from pixel.tiers import TIERS, tier_for_size  # noqa: E402
from pixel.visual import grid_image  # noqa: E402

DATA = Path("data/two-stage")
ILLUSTRATION = Path("data/illustration")
CELL = 256


def tier_histogram() -> None:
    """统计全部样本落在哪些档位。"""
    sizes: list[tuple[int, int]] = []
    with (ILLUSTRATION / "tags.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("size"):
                    sizes.append(tuple(row["size"]))

    counts: Counter[tuple[int, str]] = Counter()
    blocks = 0
    for width, height in sizes:
        tier = tier_for_size(width, height)
        counts[(tier.index, tier.aspect, max(tier.height, tier.width))] += 1
        blocks += tier.blocks_per_image

    print(f"清单 {len(sizes):,} 条，理论块数 {blocks:,}")
    print("档位分布（只有这些档位有样本）：")
    for (index, aspect, family), number in sorted(counts.items()):
        print(f"  档位 {index:2d}  长度 {family:3d}  比例 {aspect}  {number:6,} 张")

    families = {family for _, _, family in counts}
    unused = [max(tier.height, tier.width) for tier in TIERS if max(tier.height, tier.width) not in families]
    print(f"有样本的分辨率：{sorted(families)}")
    print(f"空置的分辨率：{sorted(set(unused))}")


def volumes() -> None:
    """两阶段的样本量与等效遍历次数。"""
    meta = json.loads((DATA / "meta.json").read_text())
    stage1 = meta["stage1_samples"]
    stage2 = meta["stage2_samples"]
    per_image = stage2 / stage1
    print(f"\n阶段一 {stage1:,} 条 = {stage1:,} 张图 × 每图一条整图序列")
    print(f"阶段二 {stage2:,} 条 = {stage1:,} 张图 × 每图 {per_image:.1f} 块")
    print(f"阶段一每轮 {meta['stage1_length_mean'] * stage1 / 1e6:.1f}M token")
    print(f"阶段二每轮 {meta['stage2_length_mean'] * stage2 / 1e6:.1f}M token")


def render(seed: int = 0, count: int = 4) -> None:
    """把验证集样本按三种形态并排渲染。"""
    state = torch.load("out/stage1/best.pt", map_location="cpu", weights_only=False)
    val_indices = state["val_indices"]
    rows: list[dict] = []
    with (ILLUSTRATION / "tags.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))

    picks = np.random.default_rng(seed).choice(len(val_indices), size=count, replace=False)
    tiles = []
    print("\n验证集样本的保真度：")
    for pick in picks:
        row = rows[val_indices[int(pick)]]
        with Image.open(ILLUSTRATION / "images" / f"{row['post_id']}.jpg") as handle:
            original = handle.convert("RGBA")
        tier = tier_for_size(*original.size)
        fine = pixelize(original, PixelizeOptions(grid=max(tier.height, tier.width)))

        reference = np.asarray(fine.convert("RGB"), dtype=np.float32)
        restored = fine.convert("RGB").resize(original.size, Image.NEAREST)
        truth = np.asarray(original.convert("RGB"), dtype=np.float32)
        rmse = float(np.sqrt(((truth - restored) ** 2).mean()))
        psnr = 20 * np.log10(255 / rmse)

        coarse = fine.resize((tier.coarse_width, tier.coarse_height), Image.BOX)
        coarse_back = coarse.resize(fine.size, Image.NEAREST)
        coarse_rmse = float(
            np.sqrt(((reference - np.asarray(coarse_back.convert("RGB"), dtype=np.float32)) ** 2).mean())
        )
        coarse_psnr = 20 * np.log10(255 / coarse_rmse)

        print(
            f"  原图 {original.size} → 细网格 {tier.width}×{tier.height}（{psnr:.1f} dB）"
            f" → 粗网格 {tier.coarse_width}×{tier.coarse_height}（{coarse_psnr:.1f} dB）"
        )
        for image in (original.convert("RGB"), fine.convert("RGB"), coarse.convert("RGB")):
            tiles.append(np.asarray(image.resize((CELL, CELL), Image.NEAREST)))

    grid_image([np.dstack([tile, np.full(tile.shape[:2] + (1,), 255, np.uint8)]) for tile in tiles],
               Path("scratch/data-quality.png"), columns=count * 3)
    print("已写出 scratch/data-quality.png（每三张一组：原图、细网格、粗网格）")


def main() -> None:
    tier_histogram()
    volumes()
    render()


if __name__ == "__main__":
    main()
