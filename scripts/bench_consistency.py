"""对照均值色一致性项的两版实现：数值一致性与耗时、显存峰值。

旧实现对全部位置开一张 (全部位置 × 颜色数) 的浮点表，覆盖像素数为零的位置并不参与
结果；新实现先筛出颜色位置再算。这里在训练同样的形状下逐一测量。
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, "src")

from pixel.rwkv8 import ModelConfig, PixelLM  # noqa: E402
from pixel.tokens import TokenLayout  # noqa: E402


def old_colour_consistency(rows, shape, area, condition_mean, colour_rgb):
    batch, length = shape
    weights = area.reshape(-1)
    if weights.sum() == 0:
        return rows.new_zeros(())
    colours = rows[: weights.shape[0], : colour_rgb.shape[0]]
    probabilities = torch.softmax(colours.float(), dim=-1)
    expected = probabilities @ colour_rgb
    expected = expected * weights.unsqueeze(-1)
    totals = expected.view(batch, length, 3).sum(dim=1)
    counts = weights.view(batch, length).sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = totals / counts
    return (mean - condition_mean.to(mean.dtype)).norm(dim=-1).mean()


def main() -> None:
    device = torch.device("cuda")
    layout = TokenLayout(n_color=4097, n_tag=4000, max_run=64, n_grid=15)
    cfg = ModelConfig(
        layout=layout, d_model=64, n_layer=1, n_head=2, head_dim=32, chunk=8, rosa=False
    )
    model = PixelLM(cfg).to(device)
    palette = torch.randint(0, 255, (4096, 3), dtype=torch.float32)
    model.colour_rgb[1:4097] = palette
    model.colour_rgb.requires_grad_(False)

    total, length = 32768, 1024
    batch = total // length
    rows = torch.randn(
        total, layout.vocab_size, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    area = torch.zeros(batch, length, device=device)
    slots = area[:, ::3].shape[1]
    area[:, ::3] = torch.randint(1, 20, (batch, slots), device=device).float()
    condition_mean = torch.rand(batch, 3, device=device) * 255

    old_value = old_colour_consistency(rows, (batch, length), area, condition_mean, model.colour_rgb)
    new_value = model._colour_consistency(rows, (batch, length), area, condition_mean)
    print(f"旧实现 {old_value.item():.4f}，新实现 {new_value.item():.4f}，差 {abs(old_value.item() - new_value.item()):.2e}")

    def measure(method, rounds: int = 20) -> tuple[float, float]:
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            method().backward()
            rows.grad = None
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(rounds):
            method().backward()
            rows.grad = None
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) / rounds
        return elapsed, torch.cuda.max_memory_allocated() / 2**20

    old_time, old_memory = measure(
        lambda: old_colour_consistency(
            rows, (batch, length), area, condition_mean, model.colour_rgb
        )
    )
    new_time, new_memory = measure(
        lambda: model._colour_consistency(rows, (batch, length), area, condition_mean)
    )
    print(f"旧实现 {old_time * 1000:7.2f} 毫秒，显存峰值 {old_memory:7.1f} MB")
    print(f"新实现 {new_time * 1000:7.2f} 毫秒，显存峰值 {new_memory:7.1f} MB")
    print(f"提速 {old_time / new_time:.2f} 倍，显存降到 {new_memory / old_memory:.0%}")


if __name__ == "__main__":
    main()
