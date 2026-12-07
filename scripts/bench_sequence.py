"""测量长序列下主干的吞吐与显存，为两阶段架构定块大小。

在 5090 上运行。逐档增大序列长度，记录步时、吞吐与显存峰值，用来回答
「阶段二一次细化多大一块」「阶段一能否直接用 256 网格单阶段」这两个问题。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from pixel.rwkv8 import ModelConfig, PixelLM
from pixel.tokens import TokenLayout


def build_layout(meta_path: Path) -> TokenLayout:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return TokenLayout(
        n_color=meta["n_color"],
        n_tag=meta["vocab_size"],
        max_run=meta["max_run"],
        n_grid=len(meta.get("grids") or [16, 32, 64]),
    )


def _train_step(model, optimizer, idx, tgt, mask) -> None:
    """一次前向、反向与更新。放在模块层，避免闭包捕获变量。"""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(idx, tgt, mask)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def bench(
    layout: TokenLayout,
    steps: int,
    batch: int,
    seq: int,
    d_model: int,
    n_layer: int,
    n_head: int,
    chunk: int,
    compile_: bool,
) -> dict:
    cfg = ModelConfig(
        layout=layout,
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        ffn_ratio=4.0,
        deepembed=True,
        head_dim=d_model * 3 // 2,
        chunk=chunk,
        grad_checkpoint=True,
    )
    raw = PixelLM(cfg).cuda()
    optimizer = torch.optim.AdamW(raw.parameters(), lr=1e-4)
    model = torch.compile(raw) if compile_ else raw

    idx = torch.randint(0, layout.vocab_size, (batch, seq), device="cuda")
    tgt = torch.randint(0, layout.vocab_size, (batch, seq), device="cuda")
    mask = torch.ones(batch, seq, device="cuda")

    started = time.time()
    _train_step(model, optimizer, idx, tgt, mask)
    torch.cuda.synchronize()
    compile_seconds = time.time() - started

    for _ in range(2):
        _train_step(model, optimizer, idx, tgt, mask)
    torch.cuda.synchronize()
    started = time.time()
    for _ in range(steps):
        _train_step(model, optimizer, idx, tgt, mask)
    torch.cuda.synchronize()
    elapsed = (time.time() - started) / steps

    result = {
        "seq": seq,
        "batch": batch,
        "compile_seconds": round(compile_seconds, 1),
        "step_ms": round(elapsed * 1000),
        "tokens_per_second": round(batch * seq / elapsed),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    del model, optimizer
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=Path, default=Path("data/encoded/meta.json"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-layer", type=int, default=12)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--cases",
        default="512:16,1024:12,2048:8,4096:4,8192:2",
        help="序列长度:批大小，逗号分隔",
    )
    args = parser.parse_args()

    layout = build_layout(args.meta)
    print(f"设备 {torch.cuda.get_device_name(0)}，布局词表 {layout.vocab_size}", flush=True)
    for case in args.cases.split(","):
        seq_text, batch_text = case.split(":")
        print(
            f"[{args.d_model}x{args.n_layer}x{args.n_head} chunk={args.chunk}] "
            f"T={int(seq_text)} B={int(batch_text)}",
            end=" ",
            flush=True,
        )
        try:
            out = bench(
                layout,
                args.steps,
                int(batch_text),
                int(seq_text),
                args.d_model,
                args.n_layer,
                args.n_head,
                args.chunk,
                not args.no_compile,
            )
            print(
                f"{out['step_ms']}ms {out['tokens_per_second'] / 1000:.1f}k tok/s "
                f"peak={out['peak_gib']}GiB 编译={out['compile_seconds']}s",
                flush=True,
            )
        except RuntimeError as error:
            print(f"失败 {error}", flush=True)


if __name__ == "__main__":
    main()
