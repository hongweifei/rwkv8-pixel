"""计算设备选择与精度控制。

设备按可用性依次尝试 CUDA（含 ROCm）、XPU、MPS、CPU；显式指定时以指定值为准。
混合精度只在设备支持时启用：CUDA、ROCm 与 XPU 用 bf16，MPS 用 fp16，CPU 关闭。
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch


def _directml_device() -> torch.device | None:
    """有 torch-directml 且识别到设备时返回它的设备，否则返回 None。

    这是 Windows 上的 Direct3D 12 后端：AMD 核显在 ROCm 运行时不支持分配显存时，
    可以走这条路径。未安装 torch-directml 时静默跳过，由调用方回退到 CPU。
    """
    try:
        import torch_directml  # noqa: PLC0415
    except ImportError:
        return None
    if torch_directml.device_count() <= 0:
        return None
    return torch_directml.device()


def resolve_device(prefer: str = "auto") -> torch.device:
    if prefer and prefer not in ("auto", "directml", "dml"):
        return torch.device(prefer)
    if prefer in ("directml", "dml"):
        directml = _directml_device()
        if directml is None:
            raise RuntimeError("指定了 DirectML，但当前环境没有可用的 torch-directml 设备")
        return directml
    if torch.cuda.is_available():
        return torch.device("cuda")
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return torch.device("xpu")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    directml = _directml_device()
    if directml is not None:
        return directml
    return torch.device("cpu")


def backend_name(device: torch.device) -> str:
    """返回设备所属的加速后端名称，用于日志与配置核对。

    ROCm 版的 PyTorch 把 AMD 显卡同样暴露在 torch.cuda 命名空间下，设备类型仍是
    "cuda"，只能靠 torch.version.hip 区分。DirectML 的设备类型是 privateuseone。
    """
    if device.type == "cuda":
        return "ROCm" if torch.version.hip else "CUDA"
    if device.type == "xpu":
        return "XPU"
    if device.type == "mps":
        return "MPS"
    if device.type == "privateuseone":
        return "DirectML"
    return "CPU"


def describe_device(device: torch.device) -> str:
    backend = backend_name(device)
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        arch = getattr(properties, "gcnArchName", None) if torch.version.hip else None
        suffix = f"，{arch}" if arch else ""
        return (
            f"{properties.name}（{backend}，{properties.total_memory / 2**30:.1f} GiB，"
            f"{properties.multi_processor_count} CU，bf16={torch.cuda.is_bf16_supported()}{suffix}）"
        )
    if device.type == "xpu":
        properties = torch.xpu.get_device_properties(device)
        return f"{properties.name}（{backend}，{properties.total_memory / 2**30:.1f} GiB）"
    if device.type == "mps":
        return "Apple MPS"
    if device.type == "privateuseone":
        import torch_directml  # noqa: PLC0415

        index = device.index if device.index is not None else 0
        return f"{torch_directml.device_name(index)}（{backend}）"
    return "CPU"


def autocast_dtype(device: torch.device) -> torch.dtype | None:
    """返回该设备上混合精度应使用的目标精度，不支持时返回 None。"""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "xpu":
        supports = getattr(torch.xpu, "is_bf16_supported", None)
        return torch.bfloat16 if supports is None or supports() else torch.float16
    if device.type == "mps":
        return torch.float16
    return None


@contextlib.contextmanager
def maybe_autocast(device: torch.device, enabled: bool) -> Iterator[None]:
    """按设备选择混合精度，enabled 为假或设备不支持时退化为空上下文。"""
    dtype = autocast_dtype(device) if enabled else None
    if dtype is None:
        yield
        return
    with torch.autocast(device_type=device.type, dtype=dtype):
        yield


def synchronize(device: torch.device) -> None:
    """等待设备上的计算完成，计时与显存统计前调用。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu":
        torch.xpu.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def peak_memory(device: torch.device) -> float:
    """返回该设备上已分配的峰值显存，单位 GiB；无该能力时返回 0。"""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**30
    if device.type == "xpu":
        return torch.xpu.max_memory_allocated(device) / 2**30
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / 2**30
    return 0.0
