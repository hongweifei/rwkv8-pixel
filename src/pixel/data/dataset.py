"""训练用数据集：从一维 token 数组按批切片，长度不齐的补齐到批内最长。

游程编码后样本长度差异很大（中位数 510，p90 约 900），补齐到全长会浪费大量算力；
按长度分桶出批把补齐代价压到几个百分点以内，同时保持每批内长度接近。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..tokens import TokenLayout


def load_meta(root: Path) -> dict:
    return json.loads((Path(root) / "meta.json").read_text(encoding="utf-8"))


class TokenDataset(Dataset):
    """返回单条样本的输入序列、预测目标与损失掩码。

    掩码只覆盖图像段：条件段（描述词）的损失不计入，那是输入而不是要生成的东西。
    行尾、IMG_END 与 EOS 都计入，模型需要学会在正确的位置收尾。
    """

    def __init__(self, root: Path, indices: np.ndarray | None = None, rosa: bool = False) -> None:
        self.root = Path(root)
        self.meta = load_meta(self.root)
        grids = self.meta.get("grids") or [64]
        self.layout = TokenLayout(
            n_color=self.meta["n_color"],
            n_tag=self.meta["vocab_size"],
            max_run=self.meta["max_run"],
            n_grid=len(grids),
        )
        self.tokens = np.load(self.root / "tokens.npy")
        self.offsets = np.load(self.root / "offsets.npy")
        self.tiers = np.load(self.root / "tiers.npy") if (self.root / "tiers.npy").exists() else None
        self.rosa = rosa
        self.indices = np.arange(len(self.offsets) - 1) if indices is None else np.asarray(indices)
        self.lengths = np.diff(self.offsets)
        # 条件段长度：BOS + 档位 + 最多 max_tags 个词 + SEP + IMG_START，
        # 其后的 token 才计入损失
        self.prefix_len = 2 + self.meta["max_tags"] + 2
        self._rosa_cache: dict[int, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.indices)

    def length(self, index: int) -> int:
        real = int(self.indices[index])
        return int(self.offsets[real + 1] - self.offsets[real])

    def sequence(self, index: int) -> np.ndarray:
        real = int(self.indices[index])
        start, stop = int(self.offsets[real]), int(self.offsets[real + 1])
        return self.tokens[start:stop]

    def tier(self, index: int) -> int:
        """该样本的分辨率档位下标；没有档位文件时按最后一档（最大网格）处理。"""
        if self.tiers is None:
            return self.layout.n_grid - 1
        return int(self.tiers[int(self.indices[index])])

    def grid_of(self, index: int) -> int:
        """该样本的网格边长。"""
        grids = self.meta.get("grids") or [64]
        return int(grids[self.tier(index)])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sequence = self.sequence(index)
        inputs = sequence[:-1]
        targets = sequence[1:].copy()
        # 条件段不计损失；IMG_START 及之前的 token 一律屏蔽
        targets[: self.prefix_len] = -100
        sample = {
            "input_ids": torch.from_numpy(inputs.astype(np.int64)),
            "targets": torch.from_numpy(targets.astype(np.int64)),
            "loss_mask": torch.from_numpy((targets != -100).astype(np.float32)),
        }
        if self.rosa:
            sample["rosa"] = self._rosa_hint(index, inputs)
        return sample

    def _rosa_hint(self, index: int, inputs: np.ndarray) -> torch.Tensor:
        cached = self._rosa_cache.get(index)
        if cached is None:
            from ..rwkv8.rosa import rosa_sequence

            cached = torch.from_numpy(np.asarray(rosa_sequence(inputs.tolist()), dtype=np.int64))
            if len(self._rosa_cache) > 8192:
                self._rosa_cache.clear()
            self._rosa_cache[index] = cached
        return cached


class LengthBucketSampler(Sampler[list[int]]):
    """按长度分桶出批。

    先按长度排序，在 ``bucket_multiplier × batch_size`` 的窗口内打乱再切批，最后打乱批序。
    这样同批长度接近、补齐浪费最小，又不会每批都固定在同一段长度上。
    """

    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 0,
        bucket_multiplier: int = 50,
    ) -> None:
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.bucket_multiplier = bucket_multiplier

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return int(np.ceil(len(self.lengths) / self.batch_size))

    def __iter__(self):
        generator = np.random.default_rng(self.seed)
        order = np.argsort(self.lengths, kind="stable")
        window = self.bucket_multiplier * self.batch_size
        batches: list[list[int]] = []
        for start in range(0, len(order), window):
            piece = order[start : start + window]
            if self.shuffle:
                piece = generator.permutation(piece)
            for offset in range(0, len(piece) - self.batch_size + 1, self.batch_size):
                batches.append(piece[offset : offset + self.batch_size].tolist())
        if not self.drop_last:
            # 尾部不足一批的样本单独成一批，验证集用得到
            consumed = sum(len(batch) for batch in batches)
            remainder = [int(index) for index in order[consumed:]]
            if remainder:
                batches.append(remainder)
        if self.shuffle:
            batches = [batches[index] for index in generator.permutation(len(batches))]
        yield from batches


def make_collate(pad: int, shapes: tuple[int, ...] | None = None):
    """返回一个可被 pickle 的补齐函数。

    Windows 的多进程用 spawn 启动子进程，DataLoader 要把 collate_fn 序列化后传给
    子进程，因此不能传 lambda 或闭包。

    ``shapes`` 给出固定的目标长度，``None`` 表示补到批内最长。固定形状是为了让
    ``torch.compile`` 不必为每个新长度重新编译；超出最大档的批次按最大档截断，
    截断部分的损失同样不计入。
    """

    def fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return collate(batch, pad, shapes)

    return fn


def collate(
    batch: list[dict[str, torch.Tensor]], pad: int, shapes: tuple[int, ...] | None = None
) -> dict[str, torch.Tensor]:
    """把一批长短不一的样本补齐到统一宽度。

    补齐位置的 targets 设成 −100、掩码设 0，损失与梯度都不计入，因此补齐不改变结果。
    ``shapes`` 为空时补到批内最长；给出时补到能容纳该批的最小固定档，超出最大档的部分
    截断（截断处不改 targets，只是不再有对应的输入，等价于该样本被截短）。
    """
    longest = max(len(item["input_ids"]) for item in batch)
    if shapes:
        width = next((size for size in shapes if size >= longest), shapes[-1])
    else:
        width = longest
    inputs = torch.full((len(batch), width), pad, dtype=torch.long)
    targets = torch.full((len(batch), width), -100, dtype=torch.long)
    masks = torch.zeros((len(batch), width), dtype=torch.float32)
    for row, item in enumerate(batch):
        # 固定档小于样本长度时截断，尾部不参与训练
        length = min(len(item["input_ids"]), width)
        inputs[row, :length] = item["input_ids"][:length]
        targets[row, :length] = item["targets"][:length]
        masks[row, :length] = item["loss_mask"][:length]
    out = {"input_ids": inputs, "targets": targets, "loss_mask": masks}
    if "rosa" in batch[0]:
        # ROSA 无匹配的位置是 −1，补齐位置同样取 −1，模型按无匹配屏蔽
        hints = torch.full((len(batch), width), -1, dtype=torch.long)
        for row, item in enumerate(batch):
            length = min(len(item["rosa"]), width)
            hints[row, :length] = item["rosa"][:length]
        out["rosa"] = hints
    return out
