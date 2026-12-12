"""单独测量语法过滤的每步开销，不需要模型与显存。

若这一步就吃掉大半时间，优化应当落在掩码构造上而不是模型前向。
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, "src")

from pixel.sample import RowGrammar, image_mask  # noqa: E402
from pixel.tokens import TokenLayout  # noqa: E402

LAYOUT = TokenLayout(n_color=20480, n_tag=4000, max_run=64, n_grid=15)


def main() -> None:
    device = torch.device("cpu")
    batch = 8
    height, width = 32, 24
    steps = 700

    grammar = RowGrammar(LAYOUT, [height] * batch, [width] * batch, device)
    codes: list[list[int]] = [[] for _ in range(batch)]
    generator = torch.Generator().manual_seed(0)

    started = time.perf_counter()
    for _ in range(steps):
        mask = grammar.allow(codes, 0)
        for row in range(batch):
            allowed = torch.nonzero(mask[row]).flatten()
            pick = int(allowed[torch.randint(len(allowed), (1,), generator=generator)])
            codes[row].append(pick)
    elapsed = time.perf_counter() - started
    print(f"约束解码的过滤：{elapsed / steps * 1000:.2f}ms/步，{elapsed / batch:.2f}s/批")

    # 静态掩码的构造作为对照
    started = time.perf_counter()
    for _ in range(steps):
        image_mask(LAYOUT, device)
    static = time.perf_counter() - started
    print(f"静态掩码对照：  {static / steps * 1000:.2f}ms/步")

    # 掩码本身的规模
    mask = torch.zeros(batch, LAYOUT.vocab_size, dtype=torch.bool)
    print(f"掩码规模 {tuple(mask.shape)}，{mask.numel() / 1e3:.0f} 个布尔值")


if __name__ == "__main__":
    main()
