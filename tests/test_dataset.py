"""数据集与出批的测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pixel.data import LengthBucketSampler, TokenDataset, collate

N_COLOR = 16
VOCAB = 8
MAX_RUN = 64


def _make_dataset(root: Path, samples: int = 12, seed: int = 0) -> Path:
    """造一份最小数据集：每条样本为 BOS、一个词、SEP、IMG_START、若干行、IMG_END、EOS。"""
    from pixel.runs import encode_image
    from pixel.tokens import TokenLayout

    layout = TokenLayout(n_color=N_COLOR, n_tag=VOCAB, max_run=MAX_RUN)
    rng = np.random.default_rng(seed)
    chunks = []
    offsets = [0]
    for index in range(samples):
        codes = np.zeros((64, 64), dtype=np.int64)
        height = int(rng.integers(1, 64))
        width = int(rng.integers(1, 64))
        codes[:height, :width] = int(rng.integers(1, N_COLOR))
        sequence = [layout.bos, layout.tag_id(index % VOCAB), layout.sep, layout.img_start]
        for row in encode_image(codes, N_COLOR, MAX_RUN):
            sequence.extend(row)
            sequence.append(layout.row_end)
        sequence.extend((layout.img_end, layout.eos))
        chunks.append(np.asarray(sequence, dtype=np.int32))
        offsets.append(offsets[-1] + len(sequence))
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "tokens.npy", np.concatenate(chunks))
    np.save(root / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    meta = {
        "samples": samples,
        "n_color": N_COLOR,
        "vocab_size": VOCAB,
        "max_tags": 4,
        "max_run": MAX_RUN,
        "length_max": int(max(np.diff(offsets))),
        "rows": 64,
        "cols": 64,
    }
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def test_dataset_shapes_and_mask(tmp_path: Path) -> None:
    dataset = TokenDataset(_make_dataset(tmp_path / "d"))
    item = dataset[0]
    length = item["input_ids"].numel()
    assert item["targets"].shape == item["input_ids"].shape == item["loss_mask"].shape
    # 条件段不计损失
    prefix = dataset.prefix_len
    assert torch.all(item["targets"][:prefix] == -100)
    assert torch.all(item["loss_mask"][:prefix] == 0)
    # 图像段之后的标记都计入
    assert item["loss_mask"][prefix:].sum() > 0
    assert item["loss_mask"].max() == 1.0
    assert length == dataset.length(0) - 1


def test_dataset_subset_uses_real_indices(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path / "d")
    full = TokenDataset(root)
    subset = TokenDataset(root, np.array([3, 7]))
    assert len(subset) == 2
    np.testing.assert_array_equal(subset[0]["input_ids"].numpy(), full[3]["input_ids"].numpy())
    np.testing.assert_array_equal(subset[1]["input_ids"].numpy(), full[7]["input_ids"].numpy())


def test_length_bucket_sampler_covers_everything_once(tmp_path: Path) -> None:
    lengths = np.arange(1, 101)
    sampler = LengthBucketSampler(lengths, batch_size=10, shuffle=False, drop_last=True)
    seen = [index for batch in sampler for index in batch]
    assert len(seen) == 100
    assert sorted(seen) == list(range(100))
    assert len(sampler) == 10


def test_length_bucket_sampler_groups_similar_lengths(tmp_path: Path) -> None:
    lengths = np.arange(1, 201)
    sampler = LengthBucketSampler(
        lengths, batch_size=10, shuffle=True, drop_last=True, seed=0, bucket_multiplier=2
    )
    for batch in sampler:
        spread = lengths[batch].max() - lengths[batch].min()
        assert spread < 30, f"同批长度跨度 {spread} 过大"


def test_length_bucket_sampler_keeps_remainder(tmp_path: Path) -> None:
    lengths = np.arange(1, 106)
    sampler = LengthBucketSampler(lengths, batch_size=10, shuffle=False, drop_last=False)
    seen = [index for batch in sampler for index in batch]
    assert sorted(seen) == list(range(105))
    assert len(sampler) == 11


def test_collate_pads_and_masks(tmp_path: Path) -> None:
    dataset = TokenDataset(_make_dataset(tmp_path / "d"))
    batch = [dataset[index] for index in range(3)]
    pad = dataset.layout.pad
    out = collate(batch, pad)
    width = out["input_ids"].shape[1]
    assert width == max(len(item["input_ids"]) for item in batch)
    for row, item in enumerate(batch):
        length = len(item["input_ids"])
        # 补齐位置写 pad，目标和掩码都不计入
        assert torch.all(out["input_ids"][row, length:] == pad)
        assert torch.all(out["targets"][row, length:] == -100)
        assert torch.all(out["loss_mask"][row, length:] == 0)
        assert torch.equal(out["input_ids"][row, :length], item["input_ids"])


def test_collate_with_rosa(tmp_path: Path) -> None:
    dataset = TokenDataset(_make_dataset(tmp_path / "d"), rosa=True)
    batch = [dataset[index] for index in range(2)]
    out = collate(batch, dataset.layout.pad)
    assert "rosa" in out
    assert out["rosa"].shape == out["input_ids"].shape
    # 补齐位置的 hint 为 −1，模型按无匹配屏蔽
    for row, item in enumerate(batch):
        length = len(item["rosa"])
        assert torch.all(out["rosa"][row, length:] == -1)


def test_collate_snaps_to_fixed_shapes(tmp_path: Path) -> None:
    """给出固定档时宽度取能容纳该批的最小档，与批内最长无关。"""
    dataset = TokenDataset(_make_dataset(tmp_path / "d"))
    batch = [dataset[index] for index in range(3)]
    longest = max(len(item["input_ids"]) for item in batch)
    shapes = (longest + 50, longest + 500)
    out = collate(batch, dataset.layout.pad, shapes)
    assert out["input_ids"].shape[1] == shapes[0]


def test_collate_truncates_past_largest_shape(tmp_path: Path) -> None:
    """超出最大档的样本被截断，截断处的目标不计损失。"""
    dataset = TokenDataset(_make_dataset(tmp_path / "d"))
    batch = [dataset[index] for index in range(2)]
    assert max(len(item["input_ids"]) for item in batch) > 8
    out = collate(batch, dataset.layout.pad, (8,))
    assert out["input_ids"].shape[1] == 8
    # 补齐与截断都不产生额外的监督信号
    assert torch.all(out["targets"][:, : dataset.prefix_len] == -100)
    assert out["loss_mask"].sum() <= 8 * len(batch)
