"""训练用数据集：从一维 token 数组按批切片，长度不齐的补齐到批内最长。

游程编码后样本长度差异很大，补齐到全长会浪费大量算力；按长度分桶出批把补齐代价
压到几个百分点以内，同时保持每批内长度接近。

两阶段共用同一套读取逻辑，差别只在损失从哪里开始算。阶段二的序列里粗图段也是
条件，只有细块那段才是要生成的目标，因此掩码起点由序列中最后一个 IMG_START 决定，
不能按固定的前缀长度计算。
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


def build_layout(meta: dict) -> TokenLayout:
    return TokenLayout(
        n_color=meta["n_color"],
        n_tag=meta["vocab_size"],
        max_run=meta.get("max_run", 64),
        n_grid=len(meta.get("tiers") or [1, 2, 3]),
    )


class TokenDataset(Dataset):
    """返回单条样本的输入序列、预测目标与损失掩码。

    掩码覆盖图像段，条件段不计入：描述词是输入而不是要生成的东西，阶段二的粗图
    同样是条件。行尾、IMG_END 与 EOS 都计入，模型需要学会在正确的位置收尾。

    ``stage`` 取 1 或 2，对应产物目录下的子目录。
    """

    def __init__(
        self,
        root: Path,
        stage: int = 1,
        indices: np.ndarray | None = None,
        rosa: bool = False,
        coarse_mix: float = 0.0,
        consistency: bool = False,
    ) -> None:
        self.root = Path(root)
        self.stage = stage
        self.meta = load_meta(self.root)
        self.layout = build_layout(self.meta)
        self.directory = self.root / f"stage{stage}"
        self.tokens = np.load(self.directory / "tokens.npy")
        self.offsets = np.load(self.directory / "offsets.npy")
        self.rosa = rosa
        self.indices = np.arange(len(self.offsets) - 1) if indices is None else np.asarray(indices)
        self.lengths = np.diff(self.offsets)
        self._rosa_cache: dict[int, torch.Tensor] = {}
        self.coarse_mix = coarse_mix
        self._predicted = _PredictedCoarse.load(self.directory) if coarse_mix > 0 else None
        if coarse_mix > 0 and self._predicted is None:
            raise FileNotFoundError(
                f"{self.directory} 下没有预测粗图，先用 scripts/predict_coarse.py 生成"
            )
        if self._predicted is not None:
            self.lengths = self._spliced_lengths(self.lengths)
        # 一致性约束需要条件区域的均值色，以及每个颜色 token 覆盖多少像素
        self.consistency = consistency and stage == 2
        if self.consistency:
            palette = np.load(self.root / "palette.npy").astype(np.float32)
            self.palette_rgb = np.concatenate(
                [np.zeros((1, 3), dtype=np.float32), palette], axis=0
            )

    def __len__(self) -> int:
        return len(self.indices)

    def length(self, index: int) -> int:
        real = int(self.indices[index])
        return int(self.offsets[real + 1] - self.offsets[real])

    def sequence(self, index: int) -> np.ndarray:
        real = int(self.indices[index])
        start, stop = int(self.offsets[real]), int(self.offsets[real + 1])
        sequence = self.tokens[start:stop]
        if self._predicted is not None and self._use_predicted(real):
            sequence = self._splice(sequence, real)
        return sequence

    def _spliced_lengths(self, lengths: np.ndarray) -> np.ndarray:
        """按替换后的条件段调整长度。

        预测出的区域与真值区域长度不同，替换之后序列长度随之变化。分批的 token 预算
        与长度分桶都读这张表，用原长度会让每批的 token 数算错。只处理有预测的样本，
        代价与覆盖量成正比。
        """
        adjusted = lengths.copy()
        covered = np.flatnonzero(np.diff(self._predicted.offsets) > 0)
        for index in covered:
            segment = self.tokens[int(self.offsets[index]) : int(self.offsets[index + 1])]
            begin = int(np.flatnonzero(segment == self.layout.coarse_start)[0])
            end = int(np.flatnonzero(segment == self.layout.coarse_end)[0])
            adjusted[index] += self._predicted.length(index) - (end - begin - 1)
        return adjusted

    def _use_predicted(self, real: int) -> bool:
        """按固定的比例挑出一部分样本改用预测粗图。

        选择由样本下标决定，同一份数据每次运行挑中的样本一致，
        训练与验证的可比性因此不受影响。
        """
        if real >= self._predicted.count or self._predicted.length(real) == 0:
            return False
        return bool(np.random.default_rng(real).random() < self.coarse_mix)

    def _splice(self, sequence: np.ndarray, real: int) -> np.ndarray:
        """把粗图段换成模型自己的预测。

        自由生成时粗图来自模型而非真值，误差会沿着条件段传下去。按比例混入预测
        粗图，模型才能学会在不完美的条件下细化。
        """
        layout = self.layout
        begin = int(np.flatnonzero(sequence == layout.coarse_start)[0])
        end = int(np.flatnonzero(sequence == layout.coarse_end)[0])
        predicted = self._predicted.segment(real)
        return np.concatenate([sequence[: begin + 1], predicted, sequence[end:]])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sequence = self.sequence(index)
        inputs = sequence[:-1]
        targets = sequence[1:].copy()
        # 损失只从图像段的目标开始：targets 相对 inputs 右移一位，
        # 因此 images 段起点的下一个位置才是第一个要预测的 token
        start = self.image_start(sequence)
        targets[: start + 1] = -100
        sample = {
            "input_ids": torch.from_numpy(inputs.astype(np.int64)),
            "targets": torch.from_numpy(targets.astype(np.int64)),
            "loss_mask": torch.from_numpy((targets != -100).astype(np.float32)),
        }
        if self.rosa:
            sample["rosa"] = self._rosa_hint(index, inputs)
        if self.consistency:
            sample["area"] = torch.from_numpy(self._areas(targets))
            sample["condition_mean"] = torch.from_numpy(self._condition_mean(sequence))
        return sample

    def _areas(self, targets: np.ndarray) -> np.ndarray:
        """每个颜色 token 覆盖多少个像素，其余位置为零。

        游程编码下颜色后面紧跟它的游程长度，因此直接从目标序列读出覆盖面积。
        """
        layout = self.layout
        areas = np.zeros(targets.shape, dtype=np.float32)
        values = np.flatnonzero((targets >= 1) & (targets < layout.n_color))
        if values.size == 0:
            return areas
        shifted = np.minimum(values + 1, targets.shape[0] - 1)
        follower = targets[shifted]
        valid = (follower >= layout.n_color) & (follower < layout.n_color + layout.max_run)
        areas[values[valid]] = (follower[valid] - layout.n_color + 1).astype(np.float32)
        return areas

    def _condition_mean(self, sequence: np.ndarray) -> np.ndarray:
        """条件区域的平均颜色，作为一致性约束的目标。"""
        from ..runs import decode_rows, parse_rows

        layout = self.layout
        begin = int(np.flatnonzero(sequence == layout.coarse_start)[0]) + 1
        end = int(np.flatnonzero(sequence == layout.coarse_end)[0])
        grid = decode_rows(
            parse_rows(
                sequence[begin:end].tolist(), layout.n_color, layout.max_run, layout.width_start
            ),
            0,
        )
        return self.mean_colour(grid)

    def mean_colour(self, grid: np.ndarray) -> np.ndarray:
        """网格中不透明像素的平均颜色，返回 (3,) 的 float32。"""
        keep = grid > 0
        if not keep.any():
            return np.zeros(3, dtype=np.float32)
        return self.palette_rgb[grid[keep].astype(np.int64)].mean(axis=0)

    def image_start(self, sequence: np.ndarray) -> int:
        """序列里最后一个 IMG_START 的下标。

        阶段一只有一个 IMG_START；阶段二有两个，前一个是粗图的起点，后一个是细块的
        起点。取后一个，粗图段整个屏蔽。
        """
        positions = np.flatnonzero(sequence == self.layout.img_start)
        if positions.size == 0:
            raise ValueError("序列里没有 IMG_START，样本格式不符")
        return int(positions[-1])

    def _rosa_hint(self, index: int, inputs: np.ndarray) -> torch.Tensor:
        cached = self._rosa_cache.get(index)
        if cached is None:
            from ..rwkv8.rosa import rosa_sequence

            cached = torch.from_numpy(np.asarray(rosa_sequence(inputs.tolist()), dtype=np.int64))
            if len(self._rosa_cache) > 8192:
                self._rosa_cache.clear()
            self._rosa_cache[index] = cached
        return cached


class _PredictedCoarse:
    """预测出的粗图区域，逐条阶段二样本存放。

    每条样本的条件是它那一块对应的粗图区域，因此按阶段二的下标存放；
    没有预测的样本留空段，长度为零。
    """

    def __init__(self, tokens: np.ndarray, offsets: np.ndarray, count: int) -> None:
        self.tokens = tokens
        self.offsets = offsets
        self.count = count

    def length(self, index: int) -> int:
        """该阶段二样本有没有预测区域；为零表示没有。"""
        return int(self.offsets[index + 1] - self.offsets[index])

    def segment(self, index: int) -> np.ndarray:
        start, stop = int(self.offsets[index]), int(self.offsets[index + 1])
        return self.tokens[start:stop]

    @classmethod
    def load(cls, directory: Path) -> _PredictedCoarse | None:
        meta_path = directory / "predicted.json"
        if not meta_path.exists():
            return None
        settings = json.loads(meta_path.read_text(encoding="utf-8"))
        tokens = np.load(directory / "predicted.npy")
        offsets = np.load(directory / "predicted-offsets.npy")
        return cls(tokens, offsets, int(settings["count"]))


class LengthBucketSampler(Sampler[list[int]]):
    """按长度分桶、按 token 预算出批。

    先按长度排序，在相邻窗口内打乱，再按「每批 token 数大致恒定」切批：
    短样本的批更大，长样本的批更小。GPU 的算力利用率由每步的 token 数决定，
    固定样本数会让短样本的批吃不满算力。实测序列一千、批四只有 14.0k tok/s，
    批十六到 34.9k，因此按 token 预算出批是短样本上提速的关键。

    ``max_batch`` 限制单批样本数，避免极短样本把批撑得过大而拖慢单步；
    ``min_batch`` 保证长样本也有足够并行度。
    """

    def __init__(
        self,
        lengths: np.ndarray,
        token_budget: int,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 0,
        bucket_multiplier: int = 50,
        max_batch: int = 32,
        min_batch: int = 1,
    ) -> None:
        self.lengths = np.asarray(lengths)
        self.token_budget = max(1, int(token_budget))
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.bucket_multiplier = bucket_multiplier
        self.max_batch = max_batch
        self.min_batch = min_batch

    def _batches(self, order: np.ndarray, generator: np.random.Generator) -> list[list[int]]:
        """在打乱后的顺序上按 token 预算切批。"""
        window = max(1, len(order) // max(1, self.bucket_multiplier))
        batches: list[list[int]] = []
        for start in range(0, len(order), window):
            piece = order[start : start + window]
            if self.shuffle:
                piece = generator.permutation(piece)
            current: list[int] = []
            tokens = 0
            for index in piece:
                length = int(self.lengths[index])
                # 加入这一条会超出预算时先收批；单条超过预算时自成一批
                if current and (
                    tokens + length > self.token_budget or len(current) >= self.max_batch
                ):
                    if len(current) >= self.min_batch or not self.drop_last:
                        batches.append(current)
                    current = []
                    tokens = 0
                current.append(int(index))
                tokens += length
            if current and (len(current) >= self.min_batch or not self.drop_last):
                batches.append(current)
        return batches

    def __len__(self) -> int:
        """批数与样本长度分布有关，按一次遍历的实际结果给出。

        必须与 ``__iter__`` 走同一条路径：切批前先按长度排序。按原始下标顺序估算会
        得到不同的批数，训练轮的进度条与学习率调度都会与实际步数脱节。
        """
        order = np.argsort(self.lengths, kind="stable")
        return len(self._batches(order, np.random.default_rng(self.seed)))

    def __iter__(self):
        generator = np.random.default_rng(self.seed)
        order = np.argsort(self.lengths, kind="stable")
        batches = self._batches(order, generator)
        if self.shuffle:
            batches = [batches[index] for index in generator.permutation(len(batches))]
        yield from batches


def make_collate(pad: int, multiple: int = 128):
    """返回一个可被 pickle 的补齐函数。

    Windows 的多进程用 spawn 启动子进程，DataLoader 要把 collate_fn 序列化后传给
    子进程，因此不能传 lambda 或闭包。

    ``multiple`` 给出补齐的粒度：每批补到批内最长向上取整到该值的整数倍。
    比起补齐到少数几个固定档，细粒度补齐让短批不必撑到远长于自身的长度；
    实测阶段一从 1.28 倍浪费降到 1.04 倍，阶段二从 1.39 倍降到 1.12 倍。
    ``multiple`` 为 0 表示补到批内最长。
    """

    def fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return collate(batch, pad, multiple)

    return fn


def collate(
    batch: list[dict[str, torch.Tensor]], pad: int, multiple: int = 128
) -> dict[str, torch.Tensor]:
    """把一批长短不一的样本补齐到统一宽度。

    补齐位置的 targets 设成 −100、掩码设 0，损失与梯度都不计入，因此补齐不改变结果。
    ``multiple`` 为 0 时补到批内最长，否则向上取整到该值的整数倍。
    同一批内补齐后的宽度足以容纳全部样本，因此不存在截断。
    """
    longest = max(len(item["input_ids"]) for item in batch)
    width = longest if not multiple else (longest + multiple - 1) // multiple * multiple
    inputs = torch.full((len(batch), width), pad, dtype=torch.long)
    targets = torch.full((len(batch), width), -100, dtype=torch.long)
    masks = torch.zeros((len(batch), width), dtype=torch.float32)
    for row, item in enumerate(batch):
        length = len(item["input_ids"])
        inputs[row, :length] = item["input_ids"]
        targets[row, :length] = item["targets"]
        masks[row, :length] = item["loss_mask"]
    out = {"input_ids": inputs, "targets": targets, "loss_mask": masks}
    if "rosa" in batch[0]:
        # ROSA 无匹配的位置是 −1，补齐位置同样取 −1，模型按无匹配屏蔽
        hints = torch.full((len(batch), width), -1, dtype=torch.long)
        for row, item in enumerate(batch):
            length = len(item["rosa"])
            hints[row, :length] = item["rosa"]
        out["rosa"] = hints
    if "area" in batch[0]:
        # 覆盖像素数，补齐位置为零，一致性约束按权重自然忽略
        areas = torch.zeros((len(batch), width), dtype=torch.float32)
        for row, item in enumerate(batch):
            length = len(item["area"])
            areas[row, :length] = item["area"]
        out["area"] = areas
    if "condition_mean" in batch[0]:
        out["condition_mean"] = torch.stack([item["condition_mean"] for item in batch])
    return out
