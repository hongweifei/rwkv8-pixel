"""调色板与映射测试。"""

from __future__ import annotations

import numpy as np
import pytest

from pixel.palette import UNIFORM_BITS, PaletteMapper, build_palette, uniform_grid


def _mapper(exact: np.ndarray, bits: int = UNIFORM_BITS) -> PaletteMapper:
    palette = np.concatenate([exact, uniform_grid(bits)], axis=0)
    return PaletteMapper(palette, len(exact), bits)


def test_uniform_grid_shape_and_order() -> None:
    grid = uniform_grid(4)
    assert grid.shape == (4096, 3)
    # 字典序：r 变化最慢，b 变化最快
    assert grid[0].tolist() == [8, 8, 8]
    assert grid[15].tolist() == [8, 8, 248]
    assert grid[16].tolist() == [8, 24, 8]
    assert grid[4095].tolist() == [248, 248, 248]


def test_mapper_exact_hit_is_lossless() -> None:
    exact = np.array([[10, 20, 30], [200, 100, 50], [0, 255, 0]], dtype=np.uint8)
    mapper = _mapper(exact)
    assert mapper(exact).tolist() == [0, 1, 2]


def test_mapper_falls_back_to_uniform_cell() -> None:
    exact = np.array([[10, 20, 30]], dtype=np.uint8)
    mapper = _mapper(exact)
    palette = np.concatenate([exact, uniform_grid(UNIFORM_BITS)], axis=0)
    probe = np.array([[130, 126, 129]], dtype=np.uint8)
    index = int(mapper(probe)[0])
    assert index >= len(exact)
    # 回退误差不超过半个格，三维即 sqrt(3)×8 ≈ 13.9
    error = np.abs(probe[0].astype(np.int32) - palette[index].astype(np.int32))
    assert error.max() <= 8, f"单通道误差 {error.max()} 超过半格"
    assert np.sqrt((error**2).sum()) <= 14.0


def test_mapper_cell_index_matches_grid_order() -> None:
    """下标必须与 uniform_grid 的排列一致，否则颜色会整体偏移。"""
    full = uniform_grid(4)
    # 精确段为空，网格中心色应各自映射到它所在的格子
    mapper = PaletteMapper(full, 0, 4)
    np.testing.assert_array_equal(mapper(full), np.arange(len(full)))


def test_mapper_is_chunk_free_and_vectorized() -> None:
    rng = np.random.default_rng(1)
    exact = rng.integers(0, 256, size=(64, 3)).astype(np.uint8)
    mapper = _mapper(exact)
    colors = rng.integers(0, 256, size=(1000, 3)).astype(np.uint8)
    once = mapper(colors)
    twice = mapper(colors)
    np.testing.assert_array_equal(once, twice)


def test_build_palette_from_tiny_dataset(tmp_path) -> None:
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    blobs = []
    for colors in ([[255, 0, 0], [0, 0, 255]], [[255, 0, 0], [0, 255, 0]]):
        pixels = np.zeros((4, 4, 4), dtype=np.uint8)
        pixels[..., 3] = 255
        pixels[:, :2, :3] = colors[0]
        pixels[:, 2:, :3] = colors[1]
        buffer = io.BytesIO()
        Image.fromarray(pixels, mode="RGBA").save(buffer, format="PNG")
        blobs.append({"bytes": buffer.getvalue(), "path": None})

    table = pa.table({"image": blobs, "caption": ["a", "b"]})
    pq.write_table(table, tmp_path / "part.parquet")

    palette = build_palette(tmp_path, n_exact=3, patterns="*.parquet", bits=2)
    # 精确段 3 色 + 2 bit 均匀段 64 色
    assert palette.shape == (3 + 64, 3)
    # 精确段按频次排序：红出现两次，排第一
    assert palette[0].tolist() == [255, 0, 0]
    found = {tuple(int(value) for value in row) for row in palette[:3]}
    assert {(255, 0, 0), (0, 0, 255), (0, 255, 0)} == found


def test_build_palette_rejects_insufficient_colors(tmp_path) -> None:
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    pixels = np.zeros((4, 4, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    pixels[..., :3] = [1, 2, 3]
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="RGBA").save(buffer, format="PNG")
    table = pa.table({"image": [{"bytes": buffer.getvalue(), "path": None}], "caption": ["a"]})
    pq.write_table(table, tmp_path / "part.parquet")

    with pytest.raises(ValueError, match="精确色"):
        build_palette(tmp_path, n_exact=10, patterns="*.parquet", bits=2)
