"""WKV 分块内核的数值测试：分块与串行一致、衰减截断下保持有限、梯度可用。"""

from __future__ import annotations

import math

import pytest
import torch

from pixel.rwkv8.wkv7_chunked import LOG_DECAY_FLOOR, chunked_wkv, wkv_step


def _inputs(batch=2, heads=2, steps=48, width=8, seed=0, dtype=torch.float32) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)

    def randn() -> torch.Tensor:
        return torch.randn(batch, heads, steps, width, generator=generator, dtype=torch.float32)

    kk = torch.nn.functional.normalize(randn(), dim=-1)
    a = torch.sigmoid(randn())
    w = torch.exp(-torch.sigmoid(randn()) / math.sqrt(math.e))
    return tuple(t.to(dtype) for t in (randn(), kk, kk * a, randn(), w))


def _serial(r, k, c, v, w, k_write) -> torch.Tensor:
    """逐时间步递推，作为分块内核的对照。"""
    state = torch.zeros(r.shape[0], r.shape[1], r.shape[-1], r.shape[-1])
    outputs = []
    for t in range(r.shape[2]):
        state = state * w[:, :, t].unsqueeze(-1)
        state = state - (state @ k[:, :, t].unsqueeze(-1)) * c[:, :, t].unsqueeze(-2)
        state = state + v[:, :, t].unsqueeze(-1) * k_write[:, :, t].unsqueeze(-2)
        outputs.append((state @ r[:, :, t].unsqueeze(-1)).squeeze(-1))
    return torch.stack(outputs, dim=2)


@pytest.mark.parametrize("chunk", [1, 4, 16, 48])
def test_chunked_matches_serial(chunk: int) -> None:
    r, k, c, v, w = _inputs(steps=48)
    out, state = chunked_wkv(r, k, c, v, w, k_write=k, chunk=chunk, log_decay_floor=None)
    expected = _serial(r, k, c, v, w, k)
    assert torch.allclose(out, expected, atol=1e-4, rtol=1e-4)
    # 末状态与串行递推的末状态一致
    serial = torch.zeros_like(state)
    for t in range(r.shape[2]):
        serial = serial * w[:, :, t].unsqueeze(-1)
        serial = serial - (serial @ k[:, :, t].unsqueeze(-1)) * c[:, :, t].unsqueeze(-2)
        serial = serial + v[:, :, t].unsqueeze(-1) * k[:, :, t].unsqueeze(-2)
    assert torch.allclose(state, serial, atol=1e-4, rtol=1e-4)


def test_wkv_step_matches_chunked() -> None:
    r, k, c, v, w = _inputs(steps=32)
    out, _ = chunked_wkv(r, k, c, v, w, chunk=8, log_decay_floor=None)
    state = None
    steps = []
    for t in range(r.shape[2]):
        y, state = wkv_step(
            r[:, :, t], k[:, :, t], c[:, :, t], v[:, :, t], w[:, :, t], state=state
        )
        steps.append(y)
    stacked = torch.stack(steps, dim=2)
    assert torch.allclose(stacked, out, atol=1e-4, rtol=1e-4)


def test_padding_does_not_change_result() -> None:
    """序列长度不是块长的整数倍时，补齐不应影响有效部分的输出。"""
    r, k, c, v, w = _inputs(steps=37)
    out, _ = chunked_wkv(r, k, c, v, w, chunk=8, log_decay_floor=None)
    expected = _serial(r, k, c, v, w, k)
    assert torch.allclose(out, expected, atol=1e-4, rtol=1e-4)


def test_decay_floor_keeps_worst_case_finite() -> None:
    """全通道取最短记忆时，截断后输出与梯度都应保持有限。"""
    steps, width = 96, 8
    r = torch.randn(1, 1, steps, width, dtype=torch.float64, requires_grad=True)
    k = torch.nn.functional.normalize(torch.randn(1, 1, steps, width, dtype=torch.float64), dim=-1)
    c = k * 0.5
    v = torch.randn(1, 1, steps, width, dtype=torch.float64)
    w = torch.full((1, 1, steps, width), math.exp(-1 / math.sqrt(math.e)), dtype=torch.float64)
    out, state = chunked_wkv(r, k, c, v, w, chunk=48)
    assert torch.isfinite(out).all()
    assert torch.isfinite(state).all()
    out.sum().backward()
    assert torch.isfinite(r.grad).all()


def test_bfloat16_path_is_finite_and_close() -> None:
    """bf16 的矩阵乘路径必须与 fp32 结果接近，且梯度有限。"""
    r, k, c, v, w = _inputs(steps=128, width=16)
    reference, _ = chunked_wkv(r, k, c, v, w, chunk=64)

    args = [t.to(torch.bfloat16).requires_grad_(True) for t in (r, k, c, v, w)]
    out, _ = chunked_wkv(*args, chunk=64)
    assert torch.isfinite(out).all()
    out.float().pow(2).mean().backward()
    assert all(torch.isfinite(t.grad).all() for t in args)

    scale = reference.abs().clamp_min(1e-3)
    relative = ((reference - out.float()).abs() / scale).mean()
    assert relative < 0.1, f"bf16 与 fp32 的平均相对误差 {relative:.3f}"


def test_decay_floor_default_is_ten() -> None:
    assert LOG_DECAY_FLOOR == -10.0

