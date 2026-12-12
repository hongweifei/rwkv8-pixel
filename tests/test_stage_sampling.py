"""两阶段采样与拼合的测试。

并行细化的正确性取决于拼合：块按记录的起点贴回原位，任何错位都会让整图出现接缝。
这里用不重叠的块验证拼合，并覆盖块尺寸不等、网格非方形两种边界。
"""

from __future__ import annotations

import numpy as np
import pytest

from pixel.sample import build_prefix, build_prefix_stage_two, image_mask, sequence_to_grid
from pixel.tiers import TIERS, tier_for_size
from pixel.tokens import TokenLayout
from pixel.twostage import (
    StageTwoSample,
    assemble,
    block_count,
    encode_grid,
    split_blocks,
    stage_two_sequence,
)


def _layout() -> TokenLayout:
    return TokenLayout(n_color=32, n_tag=8, max_run=64, n_grid=len(TIERS))


def test_image_mask_allows_stop_token() -> None:
    """收尾标记必须可选：掩掉之后模型永远无法结束，只能生成到 token 上限。"""
    import torch

    layout = _layout()
    mask = image_mask(layout, torch.device("cpu"))
    assert bool(mask[layout.img_end]), "IMG_END 被掩掉会让生成永不停止"
    # 零号色表示透明，制备数据里没有透明像素，因此被排除
    assert not bool(mask[0])
    assert bool(mask[1])
    assert bool(mask[layout.n_color])
    assert bool(mask[layout.width_id(16)])
    assert bool(mask[layout.row_end])
    # 其余结构标记与条件标记仍不可选
    assert not bool(mask[layout.bos])
    assert not bool(mask[layout.sep])
    assert not bool(mask[layout.eos])
    assert not bool(mask[layout.grid_id(0)])
    assert not bool(mask[layout.tag_id(0)])


def _grid(height: int, width: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 8, size=(height, width)).astype(np.int64)


def test_assemble_restores_every_pixel_for_square_tier() -> None:
    tier = tier_for_size(576, 576)
    fine = _grid(tier.height, tier.width)
    coarse = _grid(tier.coarse_height, tier.coarse_width, seed=1)
    samples = split_blocks(fine, coarse, tier.ratio, tier.block)
    assert len(samples) == tier.blocks_per_image
    rebuilt = assemble(tier.height, tier.width, samples)
    np.testing.assert_array_equal(rebuilt, fine)


@pytest.mark.parametrize("size", [(576, 432), (432, 576), (576, 288), (288, 576)])
def test_assemble_restores_every_pixel_for_rectangular_tier(size: tuple[int, int]) -> None:
    tier = tier_for_size(*size)
    fine = _grid(tier.height, tier.width)
    coarse = _grid(tier.coarse_height, tier.coarse_width, seed=2)
    samples = split_blocks(fine, coarse, tier.ratio, tier.block)
    assert len(samples) == tier.blocks_per_image
    rebuilt = assemble(tier.height, tier.width, samples)
    np.testing.assert_array_equal(rebuilt, fine)


def test_block_count_matches_split() -> None:
    for tier in TIERS:
        fine = _grid(tier.height, tier.width, seed=3)
        coarse = _grid(tier.coarse_height, tier.coarse_width, seed=4)
        samples = split_blocks(fine, coarse, tier.ratio, tier.block)
        assert len(samples) == block_count(tier.height, tier.width, tier.block)


def test_every_block_carries_its_coarse_region() -> None:
    """每块的条件是它在粗图上覆盖的区域，起点必须对齐。"""
    tier = tier_for_size(576, 432)
    coarse = np.arange(tier.coarse_height * tier.coarse_width).reshape(
        tier.coarse_height, tier.coarse_width
    )
    fine = _grid(tier.height, tier.width, seed=5)
    for sample in split_blocks(fine, coarse, tier.ratio, tier.block):
        top, left = sample.origin
        expected = coarse[
            top // tier.ratio : top // tier.ratio + sample.coarse.shape[0],
            left // tier.ratio : left // tier.ratio + sample.coarse.shape[1],
        ]
        np.testing.assert_array_equal(sample.coarse, expected)


def test_stage_two_prefix_ends_with_img_start() -> None:
    from pixel.sample import Condition

    layout = _layout()
    coarse = encode_grid(layout, _grid(16, 16))
    prefix = build_prefix_stage_two(layout, Condition(words=[1, 2], tier=0), coarse)
    assert prefix[-1] == layout.img_start
    assert prefix[-2] == layout.coarse_end
    assert layout.coarse_start in prefix
    # 粗图的 token 落在两个标记之间
    start = int(np.flatnonzero(prefix == layout.coarse_start)[0])
    end = int(np.flatnonzero(prefix == layout.coarse_end)[0])
    assert end - start - 1 == len(coarse)


def test_stage_one_prefix_has_no_coarse_marker() -> None:
    from pixel.sample import Condition

    layout = _layout()
    prefix = build_prefix(layout, Condition(words=[3], tier=1))
    assert prefix[-1] == layout.img_start
    assert layout.coarse_start not in prefix


def test_sequence_to_grid_uses_fine_block_of_stage_two(tmp_path) -> None:
    """阶段二的序列含两个图像段，解码必须取细块那一段。"""
    layout = _layout()
    tier = tier_for_size(576, 432)
    # 阶段二的目标是一个细块，边长取档位的块边长
    block = tier.block
    fine = _grid(block, block, seed=6)
    coarse = _grid(tier.coarse_height, tier.coarse_width, seed=7)
    sample = StageTwoSample(coarse=coarse, fine=fine, origin=(0, 0))
    sequence = stage_two_sequence(layout, tier.index, [1], sample, max_tags=4)
    codes, rows = sequence_to_grid(sequence, layout, block, block)
    np.testing.assert_array_equal(codes, fine)
    assert rows == block


def test_sequence_to_grid_pads_incomplete_output() -> None:
    """生成中途停止时，缺的行与列保持透明。"""
    layout = _layout()
    sequence = [layout.bos, layout.grid_id(1), layout.sep, layout.img_start]
    sequence.extend(encode_grid(layout, _grid(4, 6)))
    codes, rows = sequence_to_grid(sequence, layout, 8, 6)
    assert codes.shape == (8, 6)
    assert rows == 4
    assert not codes[4:].any()
