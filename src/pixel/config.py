"""配置读取：YAML 文件叠加命令行覆盖。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path} 的内容不是映射表")
    if overrides:
        config.update(overrides)
    return config
