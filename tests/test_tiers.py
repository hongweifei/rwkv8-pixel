"""档位系统的测试：展开、选档与块数。"""

from __future__ import annotations

import pytest

from pixel.tiers import (
    ASPECTS,
    COARSE_LONG_SIDES,
    SCALE,
    TIERS,
    tier_by_index,
    tier_for_size,
    tiers_for_size,
)


def test_tier_count_matches_families_times_aspects() -> None:
    assert len(TIERS) == len(COARSE_LONG_SIDES) * len(ASPECTS)


def test_indexes_are_contiguous() -> None:
    assert [tier.index for tier in TIERS] == list(range(len(TIERS)))


def test_square_tiers_are_powers_of_four() -> None:
    squares = [tier for tier in TIERS if tier.aspect == "1:1"]
    assert [tier.width for tier in squares] == [64, 128, 256]
    assert [tier.height for tier in squares] == [64, 128, 256]


def test_coarse_is_quarter_of_fine() -> None:
    for tier in TIERS:
        assert tier.height == tier.coarse_height * SCALE
        assert tier.width == tier.coarse_width * SCALE


def test_aspect_preserved_within_rounding() -> None:
    for tier in TIERS:
        expected = {
            "1:1": 1.0,
            "4:3": 4 / 3,
            "3:4": 3 / 4,
            "2:1": 2.0,
            "1:2": 0.5,
        }[tier.aspect]
        actual = tier.width / tier.height
        assert abs(actual - expected) < 0.08, f"{tier} 比例偏差过大：{actual:.3f}"


def test_block_is_eighth_of_long_side() -> None:
    for tier in TIERS:
        assert tier.block == max(tier.height, tier.width) // 8


def test_blocks_per_image_between_32_and_64() -> None:
    """沿长边恒为八块，宽高比决定短边方向的块数。"""
    for tier in TIERS:
        assert 32 <= tier.blocks_per_image <= 64, f"{tier} 块数 {tier.blocks_per_image} 越界"


def test_square_tier_has_sixty_four_blocks() -> None:
    for tier in TIERS:
        if tier.aspect == "1:1":
            assert tier.blocks_per_image == 64


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (64, 64, (64, 64)),
        (576, 576, (256, 256)),
        (576, 432, (256, 192)),
        (432, 576, (192, 256)),
        (576, 288, (256, 128)),
        (288, 576, (128, 256)),
        (128, 96, (128, 96)),
        (64, 48, (64, 48)),
    ],
)
def test_tier_for_size_picks_resolution_and_aspect(
    width: int, height: int, expected: tuple[int, int]
) -> None:
    tier = tier_for_size(width, height)
    assert (tier.width, tier.height) == expected


def test_tier_for_size_prefers_smaller_family_for_small_images() -> None:
    tier = tier_for_size(48, 48)
    assert max(tier.height, tier.width) == 64


def test_tier_for_size_clamps_oversized() -> None:
    tier = tier_for_size(4096, 4096)
    assert max(tier.height, tier.width) == 256


def test_aspect_is_symmetric_for_landscape_and_portrait() -> None:
    landscape = tier_for_size(576, 288)
    portrait = tier_for_size(288, 576)
    assert landscape.aspect == "2:1"
    assert portrait.aspect == "1:2"
    assert landscape.width == portrait.height


def test_tier_by_index_roundtrip() -> None:
    for tier in TIERS:
        assert tier_by_index(tier.index) is tier


def test_tiers_for_size_covers_every_family() -> None:
    """一张大图应当产出全部三个分辨率档，让每个档位都有样本。"""
    tiers = tiers_for_size(576, 576)
    assert [max(tier.height, tier.width) for tier in tiers] == [256, 128, 64]
    # 比例保持一致
    assert all(tier.aspect == "1:1" for tier in tiers)


def test_tiers_for_size_keeps_aspect_across_families() -> None:
    tiers = tiers_for_size(576, 432)
    assert all(tier.aspect == "4:3" for tier in tiers)
    assert [max(tier.height, tier.width) for tier in tiers] == [256, 128, 64]


def test_tiers_for_size_skips_larger_families() -> None:
    """小图不应被放大到超过自身细节的档位。"""
    tiers = tiers_for_size(96, 96)
    assert [max(tier.height, tier.width) for tier in tiers] == [128, 64]


def test_tiers_for_size_respects_level_limit() -> None:
    assert len(tiers_for_size(576, 576, levels=1)) == 1
    assert [max(tier.height, tier.width) for tier in tiers_for_size(576, 576, levels=2)] == [256, 128]


def test_tiers_for_size_starts_from_native_tier() -> None:
    """第一档必须与单独选档的结果一致。"""
    for width, height in ((576, 576), (576, 432), (432, 576), (576, 288), (288, 576)):
        assert tiers_for_size(width, height)[0] is tier_for_size(width, height)


def test_tier_by_index_rejects_out_of_range() -> None:
    with pytest.raises(IndexError):
        tier_by_index(len(TIERS))
    with pytest.raises(IndexError):
        tier_by_index(-1)
