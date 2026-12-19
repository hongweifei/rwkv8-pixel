"""数据整理解码侧的测试：下采样取众数、透明码平局、尺寸精确。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pixel.data.prepare import _Encoder, _spread


def test_downsample_takes_mode_not_mean() -> None:
    """下采样取众数：码是调色板下标，求均值没有意义。"""
    codes = np.zeros((4, 4), dtype=np.int64)
    codes[:2, :2] = 7
    codes[:2, 2:] = 7
    # 左上 2×2 全是 7，右下 2×2 混合
    codes[2:, 2:] = 3
    out = _Encoder._downsample(codes, 2, 2)
    assert out[0, 0] == 7
    assert out[1, 1] == 3


def test_downsample_prefers_opaque_on_tie() -> None:
    """众数平局时不透明码胜出，不留下细碎的透明洞。

    透明码 0 是最小下标，``argmax`` 平局时取最前面的，会让一半的块被挖空。
    """
    codes = np.array([[0, 5], [5, 0]], dtype=np.int64)
    # 2×2 块里 0 与 5 各出现两次
    out = _Encoder._downsample(codes, 1, 1)
    assert out[0, 0] == 5, "平局时不应让透明码胜出"


def test_downsample_prefers_opaque_across_many_codes() -> None:
    """多码平局同样优先不透明。"""
    codes = np.array([[0, 9], [9, 0]], dtype=np.int64)
    out = _Encoder._downsample(codes, 1, 1)
    assert out[0, 0] == 9


def test_downsample_keeps_clear_majority() -> None:
    """透明码确实占多数时仍然保留透明。"""
    codes = np.array([[0, 0], [0, 5]], dtype=np.int64)
    out = _Encoder._downsample(codes, 1, 1)
    assert out[0, 0] == 0


def test_downsample_handles_non_integer_ratio() -> None:
    """源尺寸不是目标整数倍时用最近邻取点，形状正确。"""
    codes = np.arange(12, dtype=np.int64).reshape(3, 4)
    out = _Encoder._downsample(codes, 2, 3)
    assert out.shape == (2, 3)


def test_downsample_preserves_shape_for_repeated_codes() -> None:
    codes = np.full((8, 8), 4, dtype=np.int64)
    out = _Encoder._downsample(codes, 4, 4)
    assert out.shape == (4, 4)
    assert (out == 4).all()


def test_spread_keeps_all_when_under_limit() -> None:
    items = list(range(10))
    assert _spread(items, None) == items
    assert _spread(items, 10) == items
    assert _spread(items, 20) == items


def test_spread_picks_evenly_across_the_range() -> None:
    """等距抽取让留下的块覆盖整个区域，而不是只留左上角。"""
    items = list(range(100))
    picked = _spread(items, 10)
    assert len(picked) == 10
    assert picked == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    # 首尾都要覆盖到
    assert picked[0] == items[0]
    assert picked[-1] >= items[-10]


def test_spread_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError, match="上限"):
        _spread(list(range(5)), 0)


def _reference_downsample(codes: np.ndarray, height: int, width: int) -> np.ndarray:
    """逐格计数取众数的参考实现，用于核对向量化版本。"""
    source_height, source_width = codes.shape
    if source_height % height or source_width % width:
        rows = (np.arange(height) * source_height // height).clip(0, source_height - 1)
        cols = (np.arange(width) * source_width // width).clip(0, source_width - 1)
        return codes[np.ix_(rows, cols)]
    fy, fx = source_height // height, source_width // width
    blocks = (
        codes.reshape(height, fy, width, fx)
        .transpose(0, 2, 1, 3)
        .reshape(height, width, fy * fx)
    )
    limit = int(codes.max()) + 1
    counts = np.zeros((height, width, limit), dtype=np.float32)
    for row in range(height):
        for col in range(width):
            counts[row, col] = np.bincount(blocks[row, col], minlength=limit)
    counts[..., 0] -= 0.5
    return counts.argmax(axis=2).astype(codes.dtype)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_downsample_matches_reference_on_random_data(seed: int) -> None:
    """向量化实现与逐格计数在随机数据上逐元素一致。"""
    rng = np.random.default_rng(seed)
    # 取值种类刻意很少，制造大量平局
    codes = rng.integers(0, 5, size=(64, 64)).astype(np.int64)
    for height, width in ((64, 64), (32, 32), (16, 16)):
        got = _Encoder._downsample(codes, height, width)
        expect = _reference_downsample(codes, height, width)
        np.testing.assert_array_equal(got, expect)


@pytest.mark.parametrize("seed", [4, 5])
def test_downsample_matches_reference_with_wide_code_range(seed: int) -> None:
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 20480, size=(128, 96)).astype(np.int64)
    got = _Encoder._downsample(codes, 32, 24)
    expect = _reference_downsample(codes, 32, 24)
    np.testing.assert_array_equal(got, expect)


def test_downsample_prefers_opaque_when_tied_against_zero() -> None:
    """透明码与不透明码次数相同时取不透明码。"""
    codes = np.array([[0, 7], [7, 0]], dtype=np.int64)
    assert _Encoder._downsample(codes, 1, 1)[0, 0] == 7


def test_downsample_keeps_zero_when_it_dominates() -> None:
    codes = np.array([[0, 0], [0, 7]], dtype=np.int64)
    assert _Encoder._downsample(codes, 1, 1)[0, 0] == 0


def _synthetic_source(root: Path, count: int) -> None:
    """造一个最小的清单类数据源：图片放 images/，清单位于 tags.jsonl。"""
    import json

    from PIL import Image

    (root / "images").mkdir(parents=True, exist_ok=True)
    with (root / "tags.jsonl").open("w", encoding="utf-8") as handle:
        for index in range(count):
            rng = np.random.default_rng(index)
            pixels = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
            Image.fromarray(pixels, mode="RGB").save(root / "images" / f"{index}.png")
            handle.write(json.dumps({"post_id": index, "tags": ["test", "sample"]}) + "\n")


def test_prepare_chunks_and_merges(tmp_path, monkeypatch) -> None:
    """分块编码要把每个分片按固定行数切完，不多不少。

    循环若不以处理行数推进，就会一直向前读到文件末尾，产出远超预期的分片。
    """
    import pixel.data.prepare as module
    from pixel.data.prepare import resolve_sources

    images = tmp_path / "source"
    _synthetic_source(images, 5)
    monkeypatch.setattr(module, "CHUNK", 2)

    output = tmp_path / "out"
    module.prepare(
        resolve_sources(
            [
                {
                    "root": str(images),
                    "pattern": "*.jsonl",
                    "image_column": "post_id",
                    "image_dir": "images",
                    "image_suffix": ".png",
                    "caption_column": "tags",
                    "caption_is_tags": True,
                    "is_illustration": True,
                    "stage_two_blocks": 2,
                }
            ]
        ),
        output,
        n_exact=512,
        vocab_size=16,
        limit=5,
        palette_samples=5,
        workers=1,
    )

    # 每张图的档位数由尺寸决定，阶段二每档位留 2 块
    from pixel.tiers import tiers_for_size

    per_image = len(tiers_for_size(96, 96))
    assert len(np.load(output / "stage1" / "offsets.npy")) - 1 == 5 * per_image
    assert len(np.load(output / "stage2" / "offsets.npy")) - 1 == 5 * per_image * 2
    # 中间分片文件必须清理干净，只留合并后的两份
    leftovers = [
        item.name
        for item in (output / "stage1").iterdir()
        if item.name not in ("tokens.npy", "offsets.npy")
    ]
    assert leftovers == []


def test_origin_jitter_snaps_to_ratio_multiples() -> None:
    """起点偏移取粗格的整数倍，块内像素与粗格保持整齐对应。"""
    for seed in range(20):
        top, left = _Encoder._origin_jitter(32, 4, seed)
        assert top % 4 == 0 and left % 4 == 0
        assert 0 <= top < 32 and 0 <= left < 32


def test_origin_jitter_zero_when_no_room() -> None:
    assert _Encoder._origin_jitter(4, 4, 1) == (0, 0)
