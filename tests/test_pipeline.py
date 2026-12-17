"""两阶段生成管线的测试。

用极小的随机权重模型在 CPU 上跑完整管线：粗图生成、逐块细化、拼回整图、
以及把图像段解码回网格的往返。
"""

from __future__ import annotations

import numpy as np
import torch

from pixel.palette import PaletteMapper
from pixel.pipeline import decode_grid, generate
from pixel.rwkv8 import ModelConfig, PixelLM
from pixel.sample import Condition
from pixel.tiers import TIERS
from pixel.tokens import TokenLayout
from pixel.twostage import encode_grid

N_COLOR = 33
VOCAB = 16


def _layout() -> TokenLayout:
    return TokenLayout(n_color=N_COLOR, n_tag=VOCAB, max_run=64, n_grid=15)


def _model(layout: TokenLayout) -> PixelLM:
    cfg = ModelConfig(
        layout=layout,
        d_model=32,
        n_layer=1,
        n_head=2,
        ffn_ratio=2.0,
        deepembed=True,
        head_dim=32,
        chunk=8,
        grad_checkpoint=False,
        rosa=False,
    )
    torch.manual_seed(0)
    model = PixelLM(cfg)
    model.eval()
    return model


def _palette() -> np.ndarray:
    """N_COLOR-1 个调色板颜色。"""
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (N_COLOR - 1, 3)).astype(np.uint8)


def test_decode_grid_round_trip() -> None:
    layout = _layout()
    rng = np.random.default_rng(0)
    grid = rng.integers(1, N_COLOR, size=(8, 8))
    sequence = encode_grid(layout, grid)
    got = decode_grid(sequence, layout, 8, 8)
    np.testing.assert_array_equal(got, grid)


def test_generate_returns_fine_grids() -> None:
    layout = _layout()
    model = _model(layout)
    palette = _palette()
    mapper = PaletteMapper(palette, len(palette) - 1, 0)
    tier = TIERS[0]
    conditions = [Condition(words=[1, 2], tier=tier.index)]
    images = generate(
        model,
        model,
        layout,
        torch.device("cpu"),
        mapper,
        palette,
        conditions,
        [tier],
        margin=1,
        seed=0,
        overlap=False,
    )
    assert len(images) == 1
    assert images[0].shape == (tier.height, tier.width)
    assert images[0].dtype == np.int64


def test_generate_overlap_average_shape_and_vocabulary() -> None:
    layout = _layout()
    model = _model(layout)
    palette = _palette()
    mapper = PaletteMapper(palette, len(palette) - 1, 0)
    tier = TIERS[0]
    conditions = [Condition(words=[3], tier=tier.index)]
    images = generate(
        model,
        model,
        layout,
        torch.device("cpu"),
        mapper,
        palette,
        conditions,
        [tier],
        margin=1,
        seed=0,
        overlap=True,
    )
    assert images[0].shape == (tier.height, tier.width)
    assert int(images[0].min()) >= 0
    assert int(images[0].max()) <= N_COLOR - 1


def test_generate_strip_unit_returns_fine_grids() -> None:
    """行带模式下整张细图仍由条带拼回同尺寸成图。"""
    layout = _layout()
    model = _model(layout)
    palette = _palette()
    mapper = PaletteMapper(palette, len(palette) - 1, 0)
    tier = TIERS[0]
    conditions = [Condition(words=[1], tier=tier.index)]
    images = generate(
        model,
        model,
        layout,
        torch.device("cpu"),
        mapper,
        palette,
        conditions,
        [tier],
        margin=1,
        seed=0,
        overlap=False,
        unit="strip",
    )
    assert len(images) == 1
    assert images[0].shape == (tier.height, tier.width)
