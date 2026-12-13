"""按算子统计单个训练步的时间，找出可以合并或替换的热点。

整步只跑到峰值算力的百分之几，说明时间花在大量小的访存型算子上，
而不是大矩阵乘。这里按核函数名字聚合计时，给出占比排序。
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, "src")

from pixel.config import load_config  # noqa: E402
from pixel.data import LengthBucketSampler, TokenDataset, collate  # noqa: E402
from pixel.rwkv8 import ModelConfig, PixelLM  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/stage1-5090.yaml"))
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--top", type=int, default=18)
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = TokenDataset(Path(config["data"]), stage=1)
    cfg = ModelConfig(
        layout=dataset.layout,
        d_model=config["d_model"],
        n_layer=config["n_layer"],
        n_head=config["n_head"],
        ffn_ratio=config["ffn_ratio"],
        head_dim=config["head_dim"],
        chunk=config["chunk"],
        deepembed=config.get("deepembed", True),
        rosa=config.get("rosa", True),
        grad_checkpoint=config.get("grad_checkpoint", True),
    )
    device = torch.device("cuda")
    model = PixelLM(cfg).to(device).train()

    sampler = LengthBucketSampler(
        dataset.lengths, args.tokens, shuffle=True, drop_last=True, max_batch=config["max_batch"]
    )
    batches = list(sampler)
    batch = collate([dataset[index] for index in batches[len(batches) // 2]], dataset.layout.pad, 128)
    index = batch["input_ids"].to(device)
    targets = batch["targets"].to(device)
    mask = batch["loss_mask"].to(device)
    rosa = batch["rosa"].to(device) if "rosa" in batch else None
    print(f"单批 {index.shape[0]} 条，{index.numel():,} 个 token")

    def step() -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(index, targets, mask, rosa)
        loss.backward()
        model.zero_grad(set_to_none=True)

    for _ in range(2):
        step()
    torch.cuda.synchronize()

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as recorder:
        for _ in range(args.rounds):
            step()
    torch.cuda.synchronize()

    totals: dict[str, float] = defaultdict(float)
    for event in recorder.key_averages():
        if event.self_device_time_total > 0:
            totals[event.key] += event.self_device_time_total

    overall = sum(totals.values())
    print(f"\n设备侧合计 {overall / 1e3:.0f} 毫秒（{args.rounds} 步，单步 {overall / 1e3 / args.rounds:.0f} 毫秒）")
    print(f"\n{'算子':<58}{'毫秒':>10}{'占比':>8}")
    for name, value in sorted(totals.items(), key=lambda item: -item[1])[: args.top]:
        print(f"{name[:56]:<58}{value / 1e3:>10.1f}{value / overall:>8.1%}")


if __name__ == "__main__":
    main()
