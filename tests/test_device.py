"""设备解析的测试：DirectML 后端的命名与缺少依赖时的报错。"""

from __future__ import annotations

import importlib.util

import pytest
import torch

from pixel.device import backend_name, resolve_device


def test_backend_name_marks_directml() -> None:
    assert backend_name(torch.device("privateuseone:0")) == "DirectML"
    assert backend_name(torch.device("cpu")) == "CPU"


def test_directml_request_fails_loudly_without_package() -> None:
    if importlib.util.find_spec("torch_directml") is not None:
        pytest.skip("本环境已经装了 torch-directml")
    with pytest.raises(RuntimeError):
        resolve_device("directml")
