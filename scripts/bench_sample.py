"""测量单张图的生成耗时，拆分为模型前向与语法过滤两部分。

约束解码的过滤在 Python 里逐步执行，先量出它占多大比例，
才知道该优化哪一侧。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")

from pixel.sample import Condition, build_prefix, sample_codes  # noqa: E402
from pixel.sampling import load_model  # noqa: E402
from pixel.tiers import TIERS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--checkpoint", type=Path, default=Path("out/stage1/best.pt"))
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--tier", type=int, default=7)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, layout, meta, _ = load_model(args.checkpoint, device)
    tier = TIERS[args.tier]
    height, columns = tier.coarse_height, tier.coarse_width
    prefix = build_prefix(layout, Condition(words=[1, 2, 3], tier=tier.index))
    batch = torch.from_numpy(np.repeat(prefix[None, :], args.count, axis=0)).to(device)

    def timed(**kwargs) -> tuple[float, int]:
        started = time.perf_counter()
        sequences = sample_codes(
            model,
            batch,
            device,
            temperature=0.9,
            top_k=64,
            max_tokens=args.tokens,
            use_amp=True,
            generator=torch.Generator().manual_seed(0),
            **kwargs,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        return elapsed, sum(len(item) for item in sequences)

    for name, kwargs in (
        ("仅掩码", {}),
        ("约束解码", {"height": [height] * args.count, "width": [columns] * args.count}),
    ):
        elapsed, tokens = timed(**kwargs)
        print(
            f"{name:<8} {elapsed:7.2f}s  每张 {elapsed / args.count:6.2f}s  "
            f"{tokens / elapsed / 1e3:6.1f}k token/s"
        )

    # 单 token 前向本身的成本，用于判断瓶颈在模型还是过滤
    states = model.init_state(args.count, device, model.head.weight.dtype)
    column = torch.full((args.count, 1), 5, dtype=torch.long, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            model.step(column, states)
        torch.cuda.synchronize()
        started = time.perf_counter()
        rounds = 100
        for _ in range(rounds):
            model.step(column, states)
        torch.cuda.synchronize()
    per_step = (time.perf_counter() - started) / rounds
    print(f"模型前向 {per_step * 1000:6.2f}ms/步，{args.count / per_step / 1e3:6.1f}k token/s")


if __name__ == "__main__":
    main()
