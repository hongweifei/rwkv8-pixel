"""在真实批次上对比训练吞吐：编译开关与梯度检查点开关的各种组合。

同时统计一批真实批次里出现了多少种形状。形状种类少，编译的开销才能被摊薄。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "src")

from pixel.data import LengthBucketSampler, TokenDataset, make_collate  # noqa: E402
from pixel.rwkv8 import ModelConfig, PixelLM  # noqa: E402


def batches(dataset: TokenDataset, count: int, budget: int, max_batch: int):
    """取若干有代表性的批次。

    分桶采样在不打乱时从头开始读，前几批全是最短的样本，测出的吞吐偏高。
    打乱后长度分布才与训练一致。
    """
    sampler = LengthBucketSampler(
        dataset.lengths,
        budget,
        shuffle=True,
        drop_last=False,
        seed=0,
        max_batch=max_batch,
    )
    collate_fn = make_collate(dataset.layout.pad)
    taken = 0
    for indices in sampler:
        yield collate_fn([dataset[int(index)] for index in indices])
        taken += 1
        if taken >= count:
            return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k"))
    parser.add_argument("--batches", type=int, default=24)
    parser.add_argument("--budget", type=int, default=32768)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--report", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=0, help="块长；给出时只测这一个值")
    args = parser.parse_args()

    dataset = TokenDataset(args.data, stage=1)
    samples = list(batches(dataset, args.batches, args.budget, args.max_batch))
    shapes = {(item["input_ids"].shape[0], item["input_ids"].shape[1]) for item in samples}
    print(f"取 {len(samples)} 个批次，出现 {len(shapes)} 种形状：{sorted(shapes)[:6]}…")

    total = sum(int((item["loss_mask"] > 0).sum()) for item in samples)
    print(f"真实 token 合计 {total:,}，平均每批 {total // len(samples):,}")

    combos = (
        [(False, True, args.chunk)] if args.chunk else
        [(False, True, 128), (False, False, 128), (True, True, 128), (True, False, 128)]
    )

    for compile_on, checkpoint_on, chunk in combos:
        cfg = ModelConfig(
            layout=dataset.layout,
            d_model=512,
            n_layer=12,
            n_head=8,
            ffn_ratio=4.0,
            deepembed=True,
            head_dim=768,
            chunk=chunk,
            grad_checkpoint=checkpoint_on,
            rosa=True,
        )
        raw = PixelLM(cfg).cuda()
        optimizer = torch.optim.AdamW(raw.parameters(), lr=1e-4, betas=(0.9, 0.95))
        torch._dynamo.config.cache_size_limit = 128
        model = torch.compile(raw) if compile_on else raw
        name = f"编译{'开' if compile_on else '关'} 检查点{'开' if checkpoint_on else '关'} 块长{chunk}"

        try:
            torch.cuda.reset_peak_memory_stats()
            started = time.time()
            for index, item in enumerate(samples[: args.report]):
                inputs = item["input_ids"].cuda()
                targets = item["targets"].cuda()
                masks = item["loss_mask"].cuda()
                hints = item["rosa"].cuda() if "rosa" in item else None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(inputs, targets, masks, hints)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if index == 0:
                    torch.cuda.synchronize()
                    first = time.time() - started
            torch.cuda.synchronize()
            elapsed = time.time() - started
            tokens = sum(int((item["loss_mask"] > 0).sum()) for item in samples[: args.report])
            print(
                f"{name}: 首步 {first:6.1f}s（含编译），稳定 {elapsed / args.report:6.2f}s/步，"
                f"{tokens / elapsed / 1e3:6.1f}k tok/s，"
                f"峰值 {torch.cuda.max_memory_allocated() / 2**30:5.1f}GiB"
            )
        except (RuntimeError, torch.OutOfMemoryError) as error:
            print(f"{name}: 失败 —— {str(error).splitlines()[0][:90]}")
        finally:
            del model, raw, optimizer
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
