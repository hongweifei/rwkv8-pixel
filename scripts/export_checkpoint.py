"""导出可独立推理的检查点。

训练检查点带着优化器与调度器状态，体积是模型本身的三倍；推理只需要权重、
架构与数据元信息。这里去掉训练期状态，并可按需降精度。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dtype", choices=("fp32", "bf16"), default="fp32", help="导出权重的精度"
    )
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    weights = state["model"]
    if args.dtype == "bf16":
        weights = {
            key: (value.to(torch.bfloat16) if value.dtype == torch.float32 else value)
            for key, value in weights.items()
        }
    exported = {
        "arch": state["arch"],
        "meta": state["meta"],
        "model": weights,
    }
    if "val_indices" in state:
        exported["val_indices"] = state["val_indices"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(exported, args.output)
    size = args.output.stat().st_size / 2**20
    print(f"已写出 {args.output}，{size:.0f} MB，权重精度 {args.dtype}")


if __name__ == "__main__":
    main()
