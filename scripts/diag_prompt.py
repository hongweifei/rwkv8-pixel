"""按提示词生成图像，检查文字是否真的在控制内容。

同一提示词生成多张，可以看结果是否稳定；不同提示词并排，可以看内容是否随文字改变。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from pixel.sample import Condition, build_prefix, grid_to_rgba, sample_codes, sequence_to_grid
from pixel.sampling import encode_prompt, load_model
from pixel.tiers import TIERS

PROMPTS = [
    "1girl, long hair, blonde hair, smile, white background",
    "landscape, sky, cloud, mountain",
    "cat, solo, simple background",
    "1girl, blue hair, night, city",
    "food, simple background",
    "tree, flower, outdoors, water",
]

CELL = 160
LABEL = 26


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--checkpoint", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--tier", type=int, default=7, help="档位下标，默认 32×24 粗网格")
    parser.add_argument("--per-prompt", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("scratch/prompt-check.png"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, layout, meta, _ = load_model(args.checkpoint, device)
    vocab = json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    palette = np.load(args.data / "palette.npy")
    tier = TIERS[args.tier]
    height, width = tier.coarse_height, tier.coarse_width
    print(f"档位 {tier.index}，粗网格 {height}×{width}，每提示词 {args.per_prompt} 张")

    rows: list[list[Image.Image]] = []
    for prompt in PROMPTS:
        words = encode_prompt(prompt, vocab, meta["max_tags"])
        if not words:
            raise SystemExit(f"提示词里的词一个都不在词表中：{prompt}")
        prefix = build_prefix(layout, Condition(words=words, tier=tier.index))
        batch = torch.from_numpy(np.repeat(prefix[None, :], args.per_prompt, axis=0)).to(device)
        sequences = sample_codes(
            model,
            batch,
            device,
            temperature=args.temperature,
            top_k=64,
            max_tokens=height * width * 4,
            use_amp=True,
            generator=torch.Generator().manual_seed(args.seed),
            height=[height] * args.per_prompt,
            width=[width] * args.per_prompt,
        )
        cells = []
        for sequence in sequences:
            codes, _ = sequence_to_grid(sequence, layout, height, width)
            rgba = grid_to_rgba(codes, palette, scale=max(1, CELL // min(height, width)))
            cells.append(Image.fromarray(rgba, mode="RGBA"))
        rows.append(cells)
        print(f"  {prompt} -> {len(words)} 个词")

    canvas = Image.new(
        "RGBA",
        (LABEL + CELL * args.per_prompt, (CELL + LABEL) * len(rows)),
        (28, 28, 32, 255),
    )
    draw = ImageDraw.Draw(canvas)
    for row, (prompt, cells) in enumerate(zip(PROMPTS, rows, strict=True)):
        top = row * (CELL + LABEL)
        draw.text((4, top + 6), prompt[:34], fill=(235, 235, 235, 255))
        for column, cell in enumerate(cells):
            canvas.alpha_composite(cell, (LABEL + column * CELL, top + LABEL))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(f"已写出 {args.output}")


if __name__ == "__main__":
    main()
