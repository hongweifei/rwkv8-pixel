"""分辨率档位：按细节量与宽高比共同分档。

档位由粗网格的尺寸定义，细网格是粗网格的四倍，两者成对出现。粗网格的边长取
16、32、64 三档，每档配五种宽高比，共十五个档位::

    粗 16  → 细 64    粗 32 → 细 128    粗 64 → 细 256
    16×16              32×32              64×64        1:1
    16×12              32×24              64×48        4:3
    12×16              24×32              48×64        3:4
    16×8               32×16              64×32        2:1
    8×16               16×32              32×64        1:2

粗网格边长都是块边长的整数倍：块边长取粗网格长边的四分之一，因此每个档位沿长边
恒为四块，块数随宽高比在 8 到 16 之间变化。这样细块在序列里的长度只由档位决定，
同一档内的块长度一致，跨档之间按比例缩放。

选档规则：先按长边定分辨率档，再按源图宽高比选最接近的比例。档位给定精确的
目标尺寸，源图按该尺寸重采样。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# 粗网格长边的三档取值
COARSE_LONG_SIDES: tuple[int, ...] = (16, 32, 64)
# 细网格相对粗网格的倍数
SCALE = 4
# 细网格长边切分的块数
BLOCKS_PER_SIDE = 8
# 每档的五种宽高比，以粗网格的 (高, 宽) 比值表示
ASPECTS: tuple[tuple[float, str], ...] = (
    (1.0, "1:1"),
    (0.75, "4:3"),
    (4 / 3, "3:4"),
    (0.5, "2:1"),
    (2.0, "1:2"),
)


@dataclass(frozen=True)
class Tier:
    """一个分辨率档位。"""

    index: int
    height: int
    width: int
    aspect: str

    @property
    def coarse_height(self) -> int:
        return self.height // SCALE

    @property
    def coarse_width(self) -> int:
        return self.width // SCALE

    @property
    def block(self) -> int:
        """细块的边长，取长边的八分之一。

        实测插画在 256 网格下，块边长 64 时每块三到五千 token，32 时七百到一千四，
        而全图 token 总量恒定在四万六千到七万三千之间，与块边长无关。取八分之一
        让每块落在序列较短、编译与显存开销可控的区间。
        """
        return max(self.height, self.width) // BLOCKS_PER_SIDE

    @property
    def blocks_per_image(self) -> int:
        rows = (self.height + self.block - 1) // self.block
        cols = (self.width + self.block - 1) // self.block
        return rows * cols

    @property
    def ratio(self) -> int:
        return SCALE


def _build_tiers() -> tuple[Tier, ...]:
    """按「先分辨率、后宽高比」的顺序展开全部档位。"""
    out: list[Tier] = []
    index = 0
    for long_side in COARSE_LONG_SIDES:
        for height_ratio, label in ASPECTS:
            coarse_height = max(1, round(long_side * height_ratio))
            coarse_width = long_side
            if height_ratio > 1:
                # 竖图时高度成为长边
                coarse_height = long_side
                coarse_width = max(1, round(long_side / height_ratio))
            out.append(
                Tier(
                    index=index,
                    height=coarse_height * SCALE,
                    width=coarse_width * SCALE,
                    aspect=label,
                )
            )
            index += 1
    return tuple(out)


TIERS: tuple[Tier, ...] = _build_tiers()


def tier_for_size(width: int, height: int) -> Tier:
    """按源图尺寸与宽高比选档位。

    分辨率由长边决定：长边落在哪个档位的长边之下，就取该档；超过最大档时取最大档。
    比例取对数距离最近的一档，这样 2:1 与 1:2 被判为同等偏离 1:1。
    """
    return _tier_at_family(width, height, _family_for(width, height))


def _family_for(width: int, height: int) -> int:
    """长边对应的档位边长。"""
    long_side = max(width, height)
    for tier in TIERS:
        size = max(tier.height, tier.width)
        if long_side <= size:
            return size
    return max(TIERS[-1].height, TIERS[-1].width)


def _tier_at_family(width: int, height: int, family: int) -> Tier:
    """在指定分辨率档里按比例选最接近的一档。"""
    candidates = [tier for tier in TIERS if max(tier.height, tier.width) == family]
    target = math.log(max(width / height, 1e-6))
    return min(candidates, key=lambda tier: abs(math.log(tier.width / tier.height) - target))


def tiers_for_size(width: int, height: int, levels: int | None = None) -> list[Tier]:
    """给出这张图应当产出的全部档位，从最大分辨率往下取 ``levels`` 档。

    同一张插画可以缩放到更小的分辨率档：缩小是真正的降采样，得到的是该尺寸下
    应有的细节量，与源图直接放在那里等价。默认取全部三档，让每个分辨率都有样本。
    """
    chosen: list[Tier] = [tier_for_size(width, height)]
    families = sorted({max(tier.height, tier.width) for tier in TIERS}, reverse=True)
    current = max(chosen[0].height, chosen[0].width)
    for family in families:
        if family >= current:
            continue
        chosen.append(_tier_at_family(width, height, family))
    if levels is not None:
        chosen = chosen[:levels]
    return chosen


def tier_by_index(index: int) -> Tier:
    if not 0 <= index < len(TIERS):
        raise IndexError(f"档位下标 {index} 超出范围 0…{len(TIERS) - 1}")
    return TIERS[index]
