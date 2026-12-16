"""比较数据集取一条样本的耗时：开启与关闭一致性项附加字段。

一致性项要在取样本时解出条件区域的平均色、以及每个颜色 token 覆盖多少像素。
这里量这部分 CPU 开销，判断它是否拖慢训练。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

from pixel.data import TokenDataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/two-stage-100k-mj"))
    parser.add_argument("--count", type=int, default=2000)
    args = parser.parse_args()

    for consistency in (False, True):
        dataset = TokenDataset(args.data, stage=2, consistency=consistency)
        picks = np.random.default_rng(0).choice(len(dataset), size=args.count, replace=False)
        started = time.perf_counter()
        for index in picks:
            dataset.__getitem__(int(index))
        elapsed = time.perf_counter() - started
        print(
            f"一致性 {'开' if consistency else '关'}：{elapsed / args.count * 1000:.2f} 毫秒/条，"
            f"每条 {elapsed / args.count * 1e6:.0f} 微秒"
        )


if __name__ == "__main__":
    main()
