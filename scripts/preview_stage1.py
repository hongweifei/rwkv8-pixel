"""从阶段一的权重生成预览图。

取数据集里的真实描述作为条件，按各档位的粗网格尺寸生成，并与原始样本并排对照。
用于在训练过程中判断模型是否在学到内容。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402
from pixel.device import resolve_device  # noqa: E402
from pixel.rwkv8 import ModelConfig, PixelLM  # noqa: E402
from pixel.sample import grid_to_rgba, sample_codes, sequence_to_grid  # noqa: E402
from pixel.tiers import TIERS  # noqa: E402
from pixel.tokens import TokenLayout  # noqa: E402
from pixel.visual import grid_image  # noqa: E402


def load(checkpoint: Path, device: torch.device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    arch, meta = state["arch"], state["meta"]
    layout = TokenLayout(
        n_color=meta["n_color"],
        n_tag=meta["vocab_size"],
        max_run=meta["max_run"],
        n_grid=len(meta["tiers"]),
    )
    model = PixelLM(
        ModelConfig(
            layout=layout,
            d_model=arch["d_model"],
            n_layer=arch["n_layer"],
            n_head=arch["n_head"],
            ffn_ratio=arch["ffn_ratio"],
            deepembed=arch["deepembed"],
            head_dim=arch["head_dim"],
            chunk=arch["chunk"],
            grad_checkpoint=False,
            rosa=arch["rosa"],
            length_weight=arch.get("length_weight", 0.3),
        )
    )
    model.load_state_dict(state["model"])
    model.to(device).eval()
    val_indices = state.get("val_indices")
    if not val_indices:
        raise SystemExit(f"{checkpoint} 里没有验证集划分，无法只取未见过的样本")
    return model, layout, meta, val_indices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage"))
    parser.add_argument("--checkpoint", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("scratch/preview-stage1.png"))
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = resolve_device("auto")
    model, layout, meta, val_indices = load(args.checkpoint, device)
    # 只用验证集：训练集里的图模型见过，拿它做预览看不出是否真的学会生成
    dataset = TokenDataset(args.data, stage=1, indices=np.asarray(val_indices))
    palette = np.load(args.data / "palette.npy")
    print(
        f"设备 {device}，验证集 {len(dataset):,} 条，参数量 "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M",
        flush=True,
    )

    picks = np.random.default_rng(args.seed).choice(len(dataset), size=args.count, replace=False)
    prefixes = []
    targets = []
    tiers_used = []
    for index in picks:
        sequence = dataset.sequence(int(index))
        stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
        prefixes.append(sequence[: stop + 1])
        targets.append(sequence[stop + 1 :])
        # 档位写在条件段里，采样结果只含图像段，因此从原序列取
        tiers_used.append(int(sequence[1]) - layout.grid_start)

    width = max(len(item) for item in prefixes)
    batch = torch.full((args.count, width), layout.pad, dtype=torch.long)
    for row, item in enumerate(prefixes):
        batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))

    # 采样在 CPU 上抽类别，生成器也要放在 CPU 上
    generator = torch.Generator().manual_seed(args.seed)
    sequences = sample_codes(
        model,
        batch.to(device),
        device,
        temperature=args.temperature,
        top_k=args.top_k,
        max_tokens=8192,
        use_amp=True,
        generator=generator,
    )

    generated = []
    originals = []
    for sequence, target, tier_id in zip(sequences, targets, tiers_used, strict=True):
        tier = TIERS[tier_id]
        height, width_px = tier.coarse_height, tier.coarse_width
        codes, rows = sequence_to_grid(sequence, layout, height, width_px)
        scale = max(1, 192 // min(height, width_px))
        generated.append(grid_to_rgba(codes, palette, scale=scale))

        reference = np.concatenate([[layout.img_start], target]).astype(np.int64)
        ref_codes, _ = sequence_to_grid(reference, layout, height, width_px)
        originals.append(grid_to_rgba(ref_codes, palette, scale=scale))
        print(f"档位 {tier_id}（{tier.height}×{tier.width} 的粗网格 {height}×{width_px}），生成 {rows} 行", flush=True)

    paired = []
    for left, right in zip(originals, generated, strict=True):
        paired.extend((left, right))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grid_image(paired, args.output, columns=4)
    print(f"已写出 {args.output}")


if __name__ == "__main__":
    main()
