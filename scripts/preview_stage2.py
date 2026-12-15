"""两阶段整图预览：阶段一出粗网格，阶段二逐块细化，拼回整图。

对照原图与「仅阶段一」「阶段一加阶段二」三者，才能看出细化到底带来了什么。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402
from pixel.runs import decode_rows, parse_rows  # noqa: E402
from pixel.sample import (  # noqa: E402
    Condition,
    build_prefix_stage_two,
    colour_candidates,
    grid_to_rgba,
    sample_codes,
)
from pixel.sampling import load_model  # noqa: E402
from pixel.tiers import TIERS  # noqa: E402
from pixel.twostage import (  # noqa: E402
    StageTwoSample,
    assemble,
    block_count,
    coarse_region,
    encode_grid,
)

CELL = 192
LABEL = 26
HEADER = 20


def decode(sequence, layout, height: int, width: int) -> np.ndarray:
    parsed = parse_rows(sequence, layout.n_color, layout.max_run, layout.width_start)
    grid = decode_rows(parsed[:height], width)
    if grid.shape != (height, width):
        grid = np.pad(
            grid, ((0, height - grid.shape[0]), (0, width - grid.shape[1])), mode="constant"
        )
    return grid


def seam_ratio(grid: np.ndarray, palette: np.ndarray, block: int) -> tuple[float, float]:
    """块边界两侧的颜色差与块内相邻像素的颜色差之比。

    比值为一说明边界与内部的连续性相当；越大说明边界处的不连续越明显。
    逐块独立生成会在边界处留下比内部更大的颜色落差，这个比值把落差量出来。
    """
    opaque = grid > 0
    rgb = np.zeros(grid.shape + (3,), dtype=np.float32)
    rgb[opaque] = palette[grid[opaque].astype(np.int64) - 1].astype(np.float32)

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
        at_boundary = step[boundary][keep[boundary]]
        inside = step[~boundary][keep[~boundary]]
        if at_boundary.size == 0 or inside.size == 0:
            return float("nan")
        # 两侧各加一个色阶单位：块内完全同色时比值仍有定义
        return float((at_boundary.mean() + 1.0) / (inside.mean() + 1.0))

    return ratio(1), ratio(0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--stage1", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--stage2", type=Path, default=Path("out/stage2/best.pt"))
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--coarse-source",
        choices=("generated", "truth"),
        default="generated",
        help="阶段二的条件取阶段一生成的结果还是数据里的真值",
    )
    parser.add_argument("--block-batch", type=int, default=64)
    parser.add_argument(
        "--colour-radius",
        type=float,
        default=0.0,
        help="候选色限制在粗图颜色的多少距离内，取 0 表示不限制",
    )
    parser.add_argument("--output", type=Path, default=Path("scratch/preview-both-stages.png"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    coarse_model, layout, meta, val_indices = load_model(args.stage1, device)
    margin = int(meta.get("stage_two_margin", 0))
    fine_model, _, _, _ = load_model(args.stage2, device)
    palette = np.load(args.data / "palette.npy")
    dataset = TokenDataset(args.data, stage=1, indices=np.asarray(val_indices))
    picks = np.random.default_rng(args.seed).choice(len(dataset), size=args.count, replace=False)

    rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for index in picks:
        sequence = dataset.sequence(int(index))
        tier = TIERS[int(sequence[1]) - layout.grid_start]
        stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
        condition = Condition(
            words=[
                int(value) - layout.tag_start
                for value in sequence[2:stop]
                if value >= layout.tag_start
            ]
        )
        prefix = sequence[: stop + 1]

        # 真值粗图直接取自数据，用于对照「条件分布是否是块间跳变的成因」
        truth = decode(
            sequence[stop + 1 :].tolist(), layout, tier.coarse_height, tier.coarse_width
        )

        # 阶段一：条件段已知，直接续写粗网格
        generated = sample_codes(
            coarse_model,
            torch.from_numpy(prefix[None, :].astype(np.int64)).to(device),
            device,
            temperature=0.9,
            top_k=64,
            max_tokens=4 * tier.coarse_height * tier.coarse_width,
            use_amp=True,
            generator=torch.Generator().manual_seed(args.seed),
            height=[tier.coarse_height],
            width=[tier.coarse_width],
        )
        coarse = (
            decode(generated[0], layout, tier.coarse_height, tier.coarse_width)
            if args.coarse_source == "generated"
            else truth
        )

        # 阶段二：每块配上它在粗图上的区域，成批细化
        block = min(tier.block, tier.height, tier.width)
        targets: list[StageTwoSample] = []
        for top in range(0, tier.height, block):
            for left in range(0, tier.width, block):
                targets.append(
                    StageTwoSample(
                        coarse=coarse_region(
                            coarse, top, left, block, tier.ratio, margin
                        ),
                        fine=np.zeros((0, 0), dtype=np.int64),
                        origin=(top, left),
                    )
                )
        assert len(targets) == block_count(tier.height, tier.width, block)

        refined: list[StageTwoSample] = []
        for start in range(0, len(targets), args.block_batch):
            chunk = targets[start : start + args.block_batch]
            prefixes, sizes, candidates = [], [], []
            for item in chunk:
                prefixes.append(
                    build_prefix_stage_two(
                        layout, condition, encode_grid(layout, item.coarse)
                    )
                )
                # 目标是一整块细图，尺寸取块边长而非粗图区域
                sizes.append(
                    (
                        min(block, tier.height - item.origin[0]),
                        min(block, tier.width - item.origin[1]),
                    )
                )
                # 候选色限制在该块粗图的邻域内，消掉块间的颜色跳变
                candidates.append(
                    colour_candidates(palette, item.coarse, args.colour_radius)
                    if args.colour_radius > 0
                    else None
                )
            width = max(len(item) for item in prefixes)
            batch = torch.full((len(prefixes), width), layout.pad, dtype=torch.long)
            for row, item in enumerate(prefixes):
                batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))
            pieces = sample_codes(
                fine_model,
                batch.to(device),
                device,
                temperature=0.9,
                top_k=64,
                max_tokens=6 * block * block,
                use_amp=True,
                generator=torch.Generator().manual_seed(args.seed),
                colour_ids=None if any(item is None for item in candidates) else candidates,
                height=[height for height, _ in sizes],
                width=[columns for _, columns in sizes],
            )
            for item, piece in zip(chunk, pieces, strict=True):
                height = min(block, tier.height - item.origin[0])
                columns = min(block, tier.width - item.origin[1])
                refined.append(
                    StageTwoSample(
                        coarse=item.coarse,
                        fine=decode(piece, layout, height, columns),
                        origin=item.origin,
                    )
                )

        original = truth
        whole = assemble(tier.height, tier.width, refined)
        vertical, horizontal = seam_ratio(whole, palette, block)
        rows.append(
            (
                f"tier {tier.index}  coarse {tier.coarse_height}x{tier.coarse_width}  fine {tier.height}x{tier.width}",
                original,
                coarse,
                whole,
            )
        )
        print(
            f"档位 {tier.index}：粗图 {tier.coarse_height}×{tier.coarse_width}，"
            f"细化 {len(refined)} 块，块边界跳变 竖向 {vertical:.2f} 横向 {horizontal:.2f}",
            flush=True,
        )

    canvas = Image.new(
        "RGBA", (CELL * 3, HEADER + (CELL + LABEL) * len(rows)), (28, 28, 32, 255)
    )
    draw = ImageDraw.Draw(canvas)
    # 默认位图字体不含中文字形，标签用英文
    headers = ("reference coarse", "generated coarse", "two-stage fine")
    for column, text in enumerate(headers):
        draw.text((column * CELL + 4, 4), text, fill=(180, 180, 190, 255))
    for row, (label, original, coarse, whole) in enumerate(rows):
        top = HEADER + row * (CELL + LABEL)
        draw.text((4, top + 6), label, fill=(235, 235, 235, 255))
        for column, grid in enumerate((original, coarse, whole)):
            # 先在原分辨率上还原，再按比例缩到格子里。整数倍放大后取整除会把
            # 尺寸算成零，画面只剩左上角一小块
            rgba = Image.fromarray(grid_to_rgba(grid, palette, scale=1), mode="RGBA")
            factor = min(CELL / rgba.width, CELL / rgba.height)
            size = (max(1, round(rgba.width * factor)), max(1, round(rgba.height * factor)))
            rgba = rgba.resize(size, Image.NEAREST)
            canvas.alpha_composite(rgba, (column * CELL, top + LABEL))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(f"已写出 {args.output}")


if __name__ == "__main__":
    main()
