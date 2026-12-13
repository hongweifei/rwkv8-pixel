"""拆解单个训练步的耗时，找出算子的着力点。

先量出各段占比，再决定做哪个算子。计时用 CUDA 事件，避免同步开销混入。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "src")

from pixel.config import load_config  # noqa: E402
from pixel.data import LengthBucketSampler, TokenDataset, make_collate  # noqa: E402
from pixel.rwkv8 import ModelConfig, PixelLM  # noqa: E402
from pixel.rwkv8.wkv7_chunked import chunked_wkv  # noqa: E402


def timed(method, rounds: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        method()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(rounds):
        method()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / rounds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/stage1-5090.yaml"))
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--tokens", type=int, default=8192, help="每批 token 预算")
    parser.add_argument("--grad-checkpoint", action="store_true", help="与生产训练一致")
    args = parser.parse_args()

    config = load_config(args.config)
    data = Path(config["data"])
    dataset = TokenDataset(data, stage=1)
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
        grad_checkpoint=args.grad_checkpoint,
    )
    device = torch.device("cuda")
    model = PixelLM(cfg).to(device).train()

    sampler = LengthBucketSampler(
        dataset.lengths,
        args.tokens,
        shuffle=True,
        drop_last=True,
        max_batch=config["max_batch"],
    )
    batches = list(sampler)
    collate = make_collate(dataset.layout.pad, 128)
    # 取长度分布中段的批，贴近生产时的批形态
    chosen = batches[len(batches) // 2]
    batch = collate([dataset[index] for index in chosen])
    index = batch["input_ids"].to(device)
    targets = batch["targets"].to(device)
    mask = batch["loss_mask"].to(device)
    rosa = batch["rosa"].to(device) if "rosa" in batch else None
    print(f"单批 {index.shape[0]} 条，{index.numel():,} 个 token")

    def whole() -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(index, targets, mask, rosa)
        loss.backward()
        model.zero_grad(set_to_none=True)

    total = timed(whole, args.rounds)
    tokens = index.numel()
    print(f"整步 {total * 1000:7.1f} 毫秒，{tokens / total / 1e3:6.1f}k token/s")

    # 只跑分块时间混合，输入按真实形状构造
    layers = cfg.n_layer
    batch_size, length = index.shape
    chunk = cfg.chunk
    padded = -(-length // chunk) * chunk

    def wkv_only() -> None:
        for _ in range(layers):
            chunked_wkv(r_, k_, c_, v_, w_, k_, None, chunk)

    shape = (batch_size, cfg.n_head, padded, cfg.d_model // cfg.n_head)
    r_, k_, c_, v_, w_ = (torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(5))
    wkv_time = timed(wkv_only, args.rounds)
    print(f"其中分块时间混合 {wkv_time * 1000:7.1f} 毫秒，占 {wkv_time / total:.1%}")

    # 输出头与损失
    hidden = cfg.head_dim
    features = torch.randn(batch_size, length, hidden, device=device, dtype=torch.bfloat16)
    flat_targets = targets.reshape(-1)

    def head_and_loss() -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.out(features)
        torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            flat_targets,
            ignore_index=-100,
            reduction="none",
        )

    head_time = timed(head_and_loss, args.rounds)
    print(f"其中输出头与损失   {head_time * 1000:7.1f} 毫秒，占 {head_time / total:.1%}")


if __name__ == "__main__":
    main()
