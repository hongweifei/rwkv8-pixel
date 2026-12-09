"""词表布局与结构标记。

所有 token 落在一条线性词表里。布局按「码 → 结构 → 档位 → 词」排列::

    [0, n_color)                       调色板下标，直接查表得 RGB；0 号保留为透明
    [n_color, n_color + n_run)         游程长度 1…64
    [width_start, width_start + n_run) 行宽 1…64，写在该行开头
    width_start + n_run                ROW_END，一行结束
    … + 1                              BOS
    … + 2                              SEP，条件段与图像段的分隔
    … + 3                              EOS
    … + 4                              PAD，补齐用，不参与损失
    … + 5                              IMG_START
    … + 6                              IMG_END
    … + 7                              COARSE_START，阶段二的粗图区域起点
    … + 8                              COARSE_END，粗图区域终点
    …                                  GRID，分辨率档位，每档一个
    …                                  TAG，描述里的词

行宽单独占一段：它与游程长度取值相同但语义不同，混用会让解析产生歧义。
宽度段紧接长度段，使图像段仍是一段连续区间，采样时按 ``image_slice`` 打开即可，
不会把结构标记一并放开。

每行开头写一次行宽，模型每行都能重新确认这一行要铺满多少像素；没有这一项时
实测生成的行内游程总长与列数普遍不符，画面右侧呈阶梯状。

两阶段共用同一份词表与同一个模型，差别只在序列形态。

阶段一生成粗网格整图::

    [BOS, 档位, 词…, SEP, IMG_START, (宽度, 码…, ROW_END)…, IMG_END, EOS]

阶段二以粗图为条件，把一个细块细化到细网格::

    [BOS, 档位, 词…, SEP, COARSE_START, 粗图码…, COARSE_END,
     IMG_START, 细块码…, IMG_END, EOS]

粗图区域是该块在粗网格上对应的区域，按行游程编码后放在前缀里。
模型照常做因果预测，前段提供结构，后段是待生成的目标。
"""

from __future__ import annotations

from dataclasses import dataclass

from .runs import MAX_RUN


@dataclass(frozen=True)
class TokenLayout:
    n_color: int
    n_tag: int
    max_run: int = MAX_RUN
    n_grid: int = 3

    @property
    def width_start(self) -> int:
        return self.n_color + self.max_run

    @property
    def row_end(self) -> int:
        return self.width_start + self.max_run

    @property
    def bos(self) -> int:
        return self.row_end + 1

    @property
    def sep(self) -> int:
        return self.row_end + 2

    @property
    def eos(self) -> int:
        return self.row_end + 3

    @property
    def pad(self) -> int:
        return self.row_end + 4

    @property
    def img_start(self) -> int:
        return self.row_end + 5

    @property
    def img_end(self) -> int:
        return self.row_end + 6

    @property
    def coarse_start(self) -> int:
        return self.row_end + 7

    @property
    def coarse_end(self) -> int:
        return self.row_end + 8

    @property
    def grid_start(self) -> int:
        return self.coarse_end + 1

    @property
    def tag_start(self) -> int:
        return self.grid_start + self.n_grid

    @property
    def vocab_size(self) -> int:
        return self.tag_start + self.n_tag

    def grid_id(self, index: int) -> int:
        if not 0 <= index < self.n_grid:
            raise IndexError(f"档位下标 {index} 超出范围 0…{self.n_grid - 1}")
        return self.grid_start + index

    def tag_id(self, index: int) -> int:
        if not 0 <= index < self.n_tag:
            raise IndexError(f"标签下标 {index} 超出范围 0…{self.n_tag - 1}")
        return self.tag_start + index

    def width_id(self, width: int) -> int:
        if not 1 <= width <= self.max_run:
            raise ValueError(f"行宽 {width} 超出范围 1…{self.max_run}")
        return self.width_start + width - 1

    @property
    def image_slice(self) -> tuple[int, int]:
        """图像段可取值的词表区间 [起, 止)。

        包含颜色、游程长度、行宽与行尾：这四段构成一行的完整描述，且彼此连续，
        因此采样时打开这一段即可，不会放开任何结构标记。
        """
        return 0, self.row_end + 1
