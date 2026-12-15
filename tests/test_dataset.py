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


def _make_dataset(root: Path, samples: int = 12, seed: int = 0, stage: int = 1) -> Path:
    """造一份最小数据集。

    阶段一的样本为 BOS、档位、一个词、SEP、IMG_START、若干行、IMG_END、EOS。
    阶段二在前缀里插入粗图段，因此有 COARSE_START 与 COARSE_END。
    """
    from pixel.runs import encode_image
    from pixel.tokens import TokenLayout

    layout = TokenLayout(n_color=N_COLOR, n_tag=VOCAB, max_run=MAX_RUN, n_grid=3)
    rng = np.random.default_rng(seed)
    chunks = []
    offsets = [0]
    for index in range(samples):
        codes = np.zeros((64, 64), dtype=np.int64)
        height = int(rng.integers(1, 64))
        width = int(rng.integers(1, 64))
        codes[:height, :width] = int(rng.integers(1, N_COLOR))
        sequence = [layout.bos, layout.grid_id(2), layout.tag_id(index % VOCAB), layout.sep]
        if stage == 2:
            coarse = np.zeros((16, 16), dtype=np.int64)
            coarse[: height // 4 + 1, : width // 4 + 1] = int(rng.integers(1, N_COLOR))
            sequence.extend((layout.coarse_start,))
            for row in encode_image(coarse, N_COLOR, MAX_RUN):
                sequence.extend(row)
                sequence.append(layout.row_end)
            sequence.append(layout.coarse_end)
        sequence.append(layout.img_start)
        for row in encode_image(codes, N_COLOR, MAX_RUN):
            sequence.extend(row)
            sequence.append(layout.row_end)
        sequence.extend((layout.img_end, layout.eos))
        chunks.append(np.asarray(sequence, dtype=np.int32))
        offsets.append(offsets[-1] + len(sequence))

    directory = root / f"stage{stage}"
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "tokens.npy", np.concatenate(chunks))
    np.save(directory / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    meta = {
        "n_color": N_COLOR,
        "vocab_size": VOCAB,
        "max_tags": 4,
        "max_run": MAX_RUN,
        "n_grid": 3,
    }
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def test_dataset_shapes_and_mask(tmp_path: Path) -> None:
    dataset = TokenDataset(_make_dataset(tmp_path / "d"))
    item = dataset[0]
    length = item["input_ids"].numel()
    assert item["targets"].shape == item["input_ids"].shape == item["loss_mask"].shape
    # 条件段不计损失：从 BOS 到 IMG_START（含）都是输入
    start = dataset.image_start(dataset.sequence(0))
    assert torch.all(item["targets"][: start + 1] == -100)
    assert torch.all(item["loss_mask"][: start + 1] == 0)
    # 图像段及其后的标记都计入
    assert item["loss_mask"][start + 1 :].sum() > 0
    assert item["loss_mask"].max() == 1.0
    assert length == dataset.length(0) - 1


def test_stage_two_mask_starts_at_fine_block(tmp_path: Path) -> None:
    """阶段二的粗图段是条件，损失只从细块的目标算起。"""
    root = _make_dataset(tmp_path / "d", stage=2)
    dataset = TokenDataset(root, stage=2)
    sequence = dataset.sequence(0)
    item = dataset[0]
    coarse_end = int(np.flatnonzero(sequence == dataset.layout.coarse_end)[0])
    fine_start = dataset.image_start(sequence)
    assert coarse_end < fine_start
    # 粗图段整个屏蔽
    assert torch.all(item["loss_mask"][: fine_start + 1] == 0)
    assert item["loss_mask"][fine_start + 1 :].sum() > 0


def test_dataset_subset_uses_real_indices(tmp_path: Path) -> None:
    root = _make_dataset(tmp_path / "d")
    full = TokenDataset(root)
    subset = TokenDataset(root, stage=1, indices=np.array([3, 7]))
    assert len(subset) == 2
    np.testing.assert_array_equal(subset[0]["input_ids"].numpy(), full[3]["input_ids"].numpy())
    np.testing.assert_array_equal(subset[1]["input_ids"].numpy(), full[7]["input_ids"].numpy())


def test_length_bucket_sampler_covers_everything_once(tmp_path: Path) -> None:
    lengths = np.arange(1, 101)
    sampler = LengthBucketSampler(lengths, token_budget=10 * 50, shuffle=False, drop_last=True)
    seen = [index for batch in sampler for index in batch]
    assert len(seen) == 100
    assert sorted(seen) == list(range(100))


def test_length_bucket_sampler_keeps_batches_compact(tmp_path: Path) -> None:
    """同批样本长度接近：窗口内打乱后切批，批内不会出现跨度极大的组合。"""
    lengths = np.arange(100, 2101, 10)
    budget = 4000
    sampler = LengthBucketSampler(lengths, token_budget=budget, shuffle=True, seed=0)
    for batch in sampler:
        longest = int(lengths[batch].max())
        shortest = int(lengths[batch].min())
        assert longest <= budget, f"单条 {longest} 超过预算 {budget}"
        # 窗口取总样本数的五十分之一，跨度受此约束
        assert longest - shortest <= budget, f"批内跨度 {longest - shortest} 过大"


def test_length_bucket_sampler_keeps_remainder() -> None:
    lengths = np.arange(1, 106)
    sampler = LengthBucketSampler(lengths, token_budget=10 * 50, shuffle=False, drop_last=False)
    seen = [index for batch in sampler for index in batch]
    assert sorted(seen) == list(range(105))


def test_token_budget_keeps_batches_near_budget() -> None:
    """按 token 预算出批：每批 token 数不超过预算，短样本的批更大。"""
    lengths = np.array([64] * 100 + [2048] * 20)
    sampler = LengthBucketSampler(lengths, token_budget=2048, shuffle=False, max_batch=64)
    sizes = []
    for batch in sampler:
        tokens = int(lengths[batch].sum())
        assert tokens <= 2048 + 2048, f"批 token {tokens} 超出预算"
        sizes.append((int(lengths[batch].max()), len(batch)))
    short = [size for longest, size in sizes if longest == 64]
    long = [size for longest, size in sizes if longest == 2048]
    assert short and long
    assert min(short) > max(long), "短样本的批应当比长样本大"


def test_token_budget_covers_every_sample_once() -> None:
    lengths = np.array([100, 900, 1500, 60, 2100, 30, 700, 1200])
    sampler = LengthBucketSampler(lengths, token_budget=2000, shuffle=False)
    seen = [index for batch in sampler for index in batch]
    assert sorted(seen) == list(range(len(lengths)))


def test_max_batch_caps_very_short_samples() -> None:
    """极短样本不应把批撑到过大而拖慢单步。"""
    lengths = np.full(500, 8)
    sampler = LengthBucketSampler(lengths, token_budget=100_000, shuffle=False, max_batch=16)
    assert all(len(batch) <= 16 for batch in sampler)


def test_collate_pads_and_masks(tmp_path: Path) -> None:
    dataset = TokenDataset(_make_dataset(tmp_path / "d"))
    batch = [dataset[index] for index in range(3)]
    pad = dataset.layout.pad
    out = collate(batch, pad, multiple=0)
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
    out = collate(batch, dataset.layout.pad, multiple=0)
    assert "rosa" in out
    assert out["rosa"].shape == out["input_ids"].shape
    # 补齐位置的 hint 为 −1，模型按无匹配屏蔽
    for row, item in enumerate(batch):
        length = len(item["rosa"])
        assert torch.all(out["rosa"][row, length:] == -1)


def test_collate_snaps_to_multiple(tmp_path: Path) -> None:
    """补齐粒度给定时，宽度向上取整到该值的整数倍。"""
    dataset = TokenDataset(_make_dataset(tmp_path / "d"))
    batch = [dataset[index] for index in range(3)]
    longest = max(len(item["input_ids"]) for item in batch)
    out = collate(batch, dataset.layout.pad, multiple=128)
    width = out["input_ids"].shape[1]
    assert width % 128 == 0
    assert width >= longest
    assert width < longest + 128


def test_collate_multiple_never_truncates(tmp_path: Path) -> None:
    """补齐只向上取整，同一批内任何样本都不会被截断。"""
    dataset = TokenDataset(_make_dataset(tmp_path / "d"))
    batch = [dataset[index] for index in range(4)]
    out = collate(batch, dataset.layout.pad, multiple=256)
    for row, item in enumerate(batch):
        length = len(item["input_ids"])
        assert torch.equal(out["input_ids"][row, :length], item["input_ids"])
        assert out["loss_mask"][row, :length].sum() == item["loss_mask"].sum()


def test_collate_keeps_loss_out_of_padding(tmp_path: Path) -> None:
    dataset = TokenDataset(_make_dataset(tmp_path / "d"))
    batch = [dataset[index] for index in range(3)]
    longest = max(len(item["input_ids"]) for item in batch)
    out = collate(batch, dataset.layout.pad, multiple=128)
    assert out["loss_mask"][:, longest:].sum() == 0
    assert torch.all(out["targets"][:, longest:] == -100)


def _write_predicted(root: Path, groups: int, segments: list[list[int]]) -> None:
    """把预测粗图写到阶段二目录，格式与 predict_coarse.py 一致。"""
    from pixel.tokens import TokenLayout
    from pixel.twostage import encode_grid

    layout = TokenLayout(n_color=N_COLOR, n_tag=VOCAB, max_run=MAX_RUN, n_grid=3)
    directory = root / "stage2"
    directory.mkdir(parents=True, exist_ok=True)
    encoded = [np.asarray(encode_grid(layout, np.asarray(grid, dtype=np.int64)), dtype=np.int32) for grid in segments]
    offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
    np.cumsum([len(item) for item in encoded], out=offsets[1:])
    np.save(directory / "predicted.npy", np.concatenate(encoded))
    np.save(directory / "predicted-offsets.npy", offsets)
    (directory / "predicted.json").write_text(json.dumps({"groups": groups, "count": len(encoded)}), encoding="utf-8")


def test_coarse_mix_replaces_condition_for_selected_samples(tmp_path) -> None:
    """被选中的样本，粗图段换成预测内容；其余样本保持原样。"""
    root = _make_dataset(tmp_path, samples=4, stage=2)
    # 每组两条样本，共两组，预测粗图全填 3
    _write_predicted(root, groups=2, segments=[[[3] * 16 for _ in range(16)] for _ in range(2)])

    from pixel.runs import parse_rows

    plain = TokenDataset(root, stage=2)
    mixed = TokenDataset(root, stage=2, coarse_mix=1.0)
    layout = plain.layout

    for index in range(len(plain)):
        original = plain.sequence(index)
        replaced = mixed.sequence(index)
        begin = int(np.flatnonzero(original == layout.coarse_start)[0])
        end = int(np.flatnonzero(original == layout.coarse_end)[0])
        # 前缀不变；后缀按各自的分界点对齐后比较
        np.testing.assert_array_equal(original[: begin + 1], replaced[: begin + 1])
        moved = int(np.flatnonzero(replaced == layout.coarse_end)[0])
        np.testing.assert_array_equal(original[end:], replaced[moved:])
        # 粗图段解出来全是 3
        segment = replaced[begin + 1 : moved]
        rows = parse_rows(segment.tolist(), layout.n_color, layout.max_run, layout.width_start)
        colours = {colour for row in rows for colour, _ in row.runs}
        assert colours == {3}, f"第 {index} 条的条件没有被替换"


def test_coarse_mix_zero_keeps_every_sample(tmp_path) -> None:
    root = _make_dataset(tmp_path, samples=4, stage=2)
    _write_predicted(root, groups=2, segments=[[[3] * 16 for _ in range(16)] for _ in range(2)])
    plain = TokenDataset(root, stage=2)
    mixed = TokenDataset(root, stage=2, coarse_mix=0.0)
    for index in range(len(plain)):
        np.testing.assert_array_equal(plain.sequence(index), mixed.sequence(index))


def test_coarse_mix_requires_prediction_file(tmp_path) -> None:
    """要求混入预测却没有预测文件时直接报错，不静默退回真值。"""
    root = _make_dataset(tmp_path, samples=2, stage=2)
    try:
        TokenDataset(root, stage=2, coarse_mix=0.5)
    except FileNotFoundError as error:
        assert "predict_coarse" in str(error)
    else:
        raise AssertionError("缺少预测文件时应直接报错")


def test_coarse_mix_selection_is_stable_across_runs(tmp_path) -> None:
    """同一份数据两次构造，挑中的样本一致。"""
    root = _make_dataset(tmp_path, samples=6, stage=2)
    _write_predicted(root, groups=2, segments=[[[3] * 16 for _ in range(16)] for _ in range(3)])
    first = TokenDataset(root, stage=2, coarse_mix=0.5)
    second = TokenDataset(root, stage=2, coarse_mix=0.5)
    for index in range(len(first)):
        np.testing.assert_array_equal(first.sequence(index), second.sequence(index))


def test_sampler_length_matches_iteration() -> None:
    """报出的批数必须与真实产出的批数一致。

    两者切批路径不同时，训练轮的进度条与学习率调度都会与实际步数脱节，
    调度走完之后模型会带着零学习率继续空转。
    """
    rng = np.random.default_rng(0)
    # 长短悬殊，让排序前后切出的批数明显不同
    lengths = rng.integers(50, 4000, size=500)
    sampler = LengthBucketSampler(
        lengths, token_budget=8192, shuffle=True, drop_last=False, seed=3, max_batch=8
    )
    assert len(sampler) == len(list(iter(sampler)))
    assert sum(len(batch) for batch in sampler) == len(lengths)


def test_predicted_coarse_keeps_index_alignment(tmp_path) -> None:
    """预测按阶段一下标存放，中间留空不应让后续样本错位。

    预测只在训练集上进行，跳过的验证样本会留下空段；若按压缩后的顺序存，
    后面的样本会拿到别的图的条件。
    """
    root = _make_dataset(tmp_path, samples=6, stage=2)
    from pixel.tokens import TokenLayout
    from pixel.twostage import encode_grid

    layout = TokenLayout(n_color=N_COLOR, n_tag=VOCAB, max_run=MAX_RUN, n_grid=3)
    directory = root / "stage2"
    # 组 0 与组 2 有预测，组 1 留空
    filled = {0: 3, 2: 5}
    pieces = [
        np.asarray(encode_grid(layout, np.full((16, 16), colour, dtype=np.int64)), dtype=np.int32)
        for colour in filled.values()
    ]
    slots = 3
    offsets = np.zeros(slots + 1, dtype=np.int64)
    cursor = 0
    for index in range(slots):
        piece = filled.get(index)
        if piece is not None:
            cursor += len(next(iter(pieces)))
        offsets[index + 1] = cursor
    np.save(directory / "predicted.npy", np.concatenate(pieces))
    np.save(directory / "predicted-offsets.npy", offsets)
    (directory / "predicted.json").write_text(
        json.dumps({"groups": 2, "count": slots, "predicted": len(filled)}), encoding="utf-8"
    )

    from pixel.runs import parse_rows

    mixed = TokenDataset(root, stage=2, coarse_mix=1.0)
    plain = TokenDataset(root, stage=2)
    assert mixed._predicted is not None
    assert mixed._predicted.length(0) > 0
    assert mixed._predicted.length(1) == 0
    assert mixed._predicted.length(2) > 0

    for index in range(len(plain)):
        group = int(plain.indices[index]) // 2
        replaced = mixed.sequence(index)
        begin = int(np.flatnonzero(replaced == layout.coarse_start)[0]) + 1
        stop = int(np.flatnonzero(replaced == layout.coarse_end)[0])
        rows = parse_rows(
            replaced[begin:stop].tolist(), layout.n_color, layout.max_run, layout.width_start
        )
        colours = {colour for row in rows for colour, _ in row.runs}
        if group in filled:
            assert colours == {filled[group]}, f"第 {index} 条没有拿到自己那一组的预测"
        else:
            assert colours != {3} and colours != {5}, f"第 {index} 条不属于有预测的组"


def test_spliced_lengths_reflect_replacement(tmp_path) -> None:
    """替换条件之后，报出的长度要按替换后的内容算。

    预测粗图比真值粗图长得多，分批的 token 预算读这张表；用原长度会让每批
    实际塞进数倍的 token。
    """
    root = _make_dataset(tmp_path, samples=4, stage=2)
    _write_predicted(root, groups=2, segments=[[[3] * 16 for _ in range(16)] for _ in range(2)])

    plain = TokenDataset(root, stage=2)
    mixed = TokenDataset(root, stage=2, coarse_mix=1.0)

    for index in range(len(plain)):
        replaced = len(mixed.sequence(index))
        assert mixed.lengths[int(mixed.indices[index])] == replaced, f"第 {index} 条长度不符"

    # 未覆盖到的组保持原长度
    for index in range(len(plain)):
        real = int(plain.indices[index])
        if real // 2 >= 2:
            assert mixed.lengths[real] == plain.lengths[real]
