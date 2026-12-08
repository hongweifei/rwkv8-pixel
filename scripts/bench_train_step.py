"""在真实语料上测量训练吞吐与编译开销。

逐个固定形状单独计时，分别记录首次调用（含编译）与稳定后的步时，
用来判断把形状档数压到几个才划算。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402
from pixel.rwkv8 import ModelConfig, PixelLM  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage"))
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--shapes", default="2048,3584,5120")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-layer", type=int, default=12)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    dataset = TokenDataset(args.data, stage=args.stage)
    cfg = ModelConfig(
        layout=dataset.layout,
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=8,
        ffn_ratio=4.0,
        deepembed=True,
        head_dim=args.d_model * 3 // 2,
        chunk=128,
        grad_checkpoint=True,
        rosa=True,
    )
    raw = PixelLM(cfg).cuda()
    optimizer = torch.optim.AdamW(raw.parameters(), lr=1e-4)
    model = torch.compile(raw) if not args.no_compile else raw
    torch._dynamo.config.cache_size_limit = 64

    print(f"词表 {dataset.layout.vocab_size}，参数量 {raw.parameter_count() / 1e6:.1f}M", flush=True)
    pad = dataset.layout.pad
    for text in args.shapes.split(","):
        shape = int(text)
        inputs = torch.full((args.batch, shape), pad, dtype=torch.long, device="cuda")
        targets = torch.full((args.batch, shape), -100, dtype=torch.long, device="cuda")
        targets[:, shape // 2 :] = torch.randint(
            0, dataset.layout.vocab_size, (args.batch, shape - shape // 2), device="cuda"
        )
        masks = (targets != -100).float()
        hints = torch.randint(0, 4, (args.batch, shape), device="cuda")

        started = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(inputs, targets, masks, hints)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        first = time.time() - started

        for _ in range(2):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(inputs, targets, masks, hints)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        started = time.time()
        for _ in range(args.steps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(inputs, targets, masks, hints)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        steady = (time.time() - started) / args.steps
        tokens = args.batch * shape
        print(
            f"T={shape:5d} B={args.batch}  首次 {first:7.1f}s（含编译）  "
            f"稳定 {steady * 1000:6.0f}ms  {tokens / steady / 1e3:6.1f}k tok/s  "
            f"峰值 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB",
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
