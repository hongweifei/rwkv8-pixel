"""词表布局与结构标记。

所有 token 落在一条线性词表里。布局按「码 → 结构 → 档位 → 词」排列::

    [0, n_color)                   调色板下标，直接查表得 RGB；0 号保留为透明
    [n_color, n_color + n_run)     游程长度 1…64
    n_color + n_run                 ROW_END，一行结束
    … + 1                           BOS
    … + 2                           SEP，条件段与图像段的分隔
    … + 3                           EOS
    … + 4                           PAD，补齐用，不参与损失
    … + 5                           IMG_START
    … + 6                           IMG_END
    … + 7 …                         GRID，分辨率档位，每档一个
    …                               TAG，描述里的词

条件只有描述词与档位两项。分级在单一语料上是常量，放进条件段只会让每个位置喂给
模型同一个值；内容（包括尺度）由描述词表达。

档位作为条件 token 放在 IMG_START 之前。这样图像段仍然只由颜色、长度与行尾三段
组成，采样时把这三段打开即可，解码端不需要额外判断。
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
    def row_end(self) -> int:
        return self.n_color + self.max_run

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
    def grid_start(self) -> int:
        return self.img_end + 1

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

    @property
    def image_slice(self) -> tuple[int, int]:
        """图像段可取值的词表区间 [起, 止)，用于采样时打开全部颜色、长度与行尾。"""
        return 0, self.row_end + 1
