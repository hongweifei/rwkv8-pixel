"""数据集整理：把源数据转成调色板、词表与按档位分组的游程编码缓存。

产物落在输出目录下::

    palette.npy      (n_color, 3) 的 uint8 调色板
    vocab.json       描述用的词表
    tokens.npy       全部样本的 token 拼接成一维 int32 数组
    offsets.npy      (N + 1,) 的分段起点
    tiers.npy        (N,) 每张样本的档位下标
    meta.json        整理参数与统计

样本按档位分组排列：先所有 16 档，再 32 档，最后 64 档。这样训练时按档位取区间
即可，不必每批再筛选，也让长度分桶天然落在同一档内。

编码按分片分派给多个进程：单张图要解码 PNG、映射调色板、做游程编码，全是单线程
的 CPU 计算，串行跑 10 万张要十几分钟而 16 个核只用了 1 个。
"""

from __future__ import annotations

import io
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from ..convert import PixelizeOptions, pixelize
from ..palette import UNIFORM_BITS, PaletteMapper, palette_from_counts, save_palette
from ..runs import MAX_RUN, encode_image
from ..tiers import GRID_SIZES, crop_to_content, detect_pixel_scale, fit_to_tier, native_pixels, tier_for
from ..tokens import TokenLayout

# 词表规模。AMBER 的 10 万条描述合计约 4.7 万种词形，取 4,000 个最高频的足以覆盖
# 绝大多数表述，低频专名退化为忽略，不影响「按描述生成精灵图」这件事
VOCAB_SIZE = 4000
MAX_TAGS = 32
# 精确段容量。实测 1,024 个最常用色能无损覆盖 44% 的像素，再往上边际收益很小
N_EXACT = 1024

_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class SourceSpec:
    """一种数据源的读取方式。不同数据集的列名与形态不一样，这里统一成同一种行结构。"""

    pattern: str
    # 图像列：parquet 里的内嵌字节，或磁盘上的文件路径列
    image_column: str = "image"
    # 图像来自文件系统时，文件所在的子目录
    image_dir: str | None = None
    image_suffix: str = ""
    caption_column: str = "caption"
    # 描述列可以是整串文本，也可以是空格分隔的标签串
    caption_is_tags: bool = False
    # 普通插画在读取时转成像素画；为空表示数据本身已是像素画
    convert_grid: int | None = None
    convert_colors: int = 32


def tokenize(text: str) -> list[str]:
    """描述按小写字母数字切词。标点只起分隔作用，不单独成 token。"""
    return _TOKEN.findall(text.lower())


def tokenize_tags(text: str) -> list[str]:
    """Danbooru 的标签串按空格切分，下划线换成空格以便与 AMBER 的描述共用词表。"""
    return [piece.replace("_", " ") for piece in text.split() if piece]


def _collect_colors(
    resolved: list[tuple[Path, SourceSpec, list[Path]]], limit_per_file: int | None, n_exact: int
) -> Counter[int]:
    """统计所有来源的精确颜色频次。

    转换类来源必须先转成像素画再统计，否则调色板会被插画里那几万种过渡色撑满，
    而实际编码的对象是转换后的少量离散色。
    """
    counts: Counter[int] = Counter()
    for root, spec, paths in resolved:
        for path in paths:
            rows = _rows(root, path, spec, limit_per_file)
            for row in rows:
                image = row["image"]
                if isinstance(image, dict):
                    payload = image.get("bytes")
                    if payload is None:
                        continue
                    image = Image.open(io.BytesIO(payload))
                pixels = np.asarray(image.convert("RGBA")).reshape(-1, 4)
                opaque = pixels[:, 3] > 0
                if not opaque.any():
                    continue
                keys = (
                    (pixels[opaque, 0].astype(np.int64) << 16)
                    | (pixels[opaque, 1].astype(np.int64) << 8)
                    | pixels[opaque, 2]
                )
                tally = Counter(keys.tolist())
                counts.update(tally)
    return counts


def _palette_from_counts(counts: Counter[int], n_exact: int, bits: int) -> np.ndarray:
    """按频次取精确段，再接均匀格。"""
    return palette_from_counts(counts, n_exact, bits)


def _read_table(path: Path, columns: list[str], limit: int | None) -> dict[str, list]:
    """读取一个分片，返回按列组织的列表。

    parquet 是主格式；JSONL 用于标签与文件名分离的清单，逐行解析后转成同样的列结构。
    """
    if path.suffix == ".jsonl":
        rows: list[dict] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        if limit is not None:
            rows = rows[:limit]
        return {name: [row.get(name) for row in rows] for name in columns}

    table = pq.read_table(path, columns=columns)
    if limit is not None:
        table = table.slice(0, limit)
    return {name: table[name].to_pylist() for name in columns}


def _rows(root: Path, path: Path, spec: SourceSpec, limit: int | None) -> list[dict]:
    """读取一个分片，返回统一的 {image, text} 列表。

    ``image`` 是 PIL 图，或 parquet 内嵌的字节字典。转换在读取时完成，
    这样下游只面对一种输入。
    """
    columns = _read_table(path, [spec.image_column, spec.caption_column], limit)
    images = columns[spec.image_column]
    texts = columns[spec.caption_column]
    out: list[dict] = []
    for blob, text in zip(images, texts, strict=True):
        image = blob
        if spec.image_dir is not None:
            # 图像在磁盘上，列里存的是文件名
            image = Image.open(root / spec.image_dir / f"{blob}{spec.image_suffix}")
        if isinstance(image, Image.Image) and spec.convert_grid is not None:
            image = pixelize(image, PixelizeOptions(grid=spec.convert_grid, colors=spec.convert_colors))
        caption = text or ""
        if spec.caption_is_tags and isinstance(caption, list):
            # JSONL 里的标签是列表，拼接成空格分隔的串以复用同一条分词路径
            caption = " ".join(str(tag) for tag in caption)
        out.append({"image": image, "text": caption})
    return out


class _Encoder:
    """子进程侧的编码器：调色板与词表在进程内初始化一次，之后逐张复用。"""

    palette: np.ndarray | None = None
    mapper: PaletteMapper | None = None
    layout: TokenLayout | None = None
    word_index: dict[str, int] | None = None

    @classmethod
    def setup(cls, palette: np.ndarray, n_exact: int, bits: int, vocab: list[str], layout: TokenLayout) -> None:
        cls.palette = palette
        cls.mapper = PaletteMapper(palette, n_exact, bits)
        cls.layout = layout
        cls.word_index = {word: index for index, word in enumerate(vocab)}

    @classmethod
    def encode_shard(
        cls, root: str, path: str, limit: int | None, spec: SourceSpec
    ) -> tuple[np.ndarray, list[int], list[int], int]:
        """编码一个分片，返回 (token, 长度, 档位, 张数)。"""
        if cls.mapper is None or cls.layout is None or cls.word_index is None:
            raise RuntimeError("编码器尚未初始化")
        mapper, layout, word_index = cls.mapper, cls.layout, cls.word_index
        rows = _rows(Path(root), Path(path), spec, limit)

        chunks: list[np.ndarray] = []
        lengths: list[int] = []
        tier_ids: list[int] = []
        for row in rows:
            codes = cls._codes(row["image"], mapper)
            if codes is None:
                continue
            scale = detect_pixel_scale(codes)
            tier = tier_for(scale)
            # 还原到原生尺寸再按整数倍放回该档，避免把放大后的画布当内容
            native = native_pixels(crop_to_content(codes), scale)
            grid = fit_to_tier(native, tier)

            sequence: list[int] = [layout.bos, layout.grid_id(tier.index)]
            words = tokenize_tags(row["text"]) if spec.caption_is_tags else tokenize(row["text"])
            tag_ids = [word_index[word] for word in words if word in word_index]
            sequence.extend(layout.tag_id(index) for index in tag_ids[:MAX_TAGS])
            sequence.extend((layout.sep, layout.img_start))
            for runs in encode_image(grid, layout.n_color, MAX_RUN):
                sequence.extend(runs)
                sequence.append(layout.row_end)
            sequence.extend((layout.img_end, layout.eos))

            chunks.append(np.asarray(sequence, dtype=np.int32))
            lengths.append(len(sequence))
            tier_ids.append(tier.index)

        if not chunks:
            return np.empty(0, dtype=np.int32), [], [], 0
        return np.concatenate(chunks), lengths, tier_ids, len(chunks)

    @classmethod
    def _codes(cls, image, mapper: PaletteMapper) -> np.ndarray | None:
        """把一行图像数据解成调色板下标图，0 表示透明。"""
        if isinstance(image, dict):
            payload = image.get("bytes")
            if payload is None:
                return None
            image = Image.open(io.BytesIO(payload))
        if not isinstance(image, Image.Image):
            return None
        pixels = np.asarray(image.convert("RGBA"))
        opaque = pixels[..., 3] > 0
        codes = np.zeros(pixels.shape[:2], dtype=np.int64)
        if opaque.any():
            # 下标 0 留给透明，调色板下标整体加 1
            codes[opaque] = mapper(pixels[opaque, :3].reshape(-1, 3)).reshape(-1) + 1
        return codes


def _encode_worker(args: tuple[str, str, int | None, list, int, int, list[str], TokenLayout, SourceSpec]):
    root, path, limit, palette, n_exact, bits, vocab, layout, spec = args
    _Encoder.setup(palette, n_exact, bits, vocab, layout)
    return _Encoder.encode_shard(root, path, limit, spec) + (Path(path).name,)


# 内置的数据源描述，CLI 与配置按名字引用
SOURCE_PRESETS: dict[str, dict] = {
    "amber": {
        "pattern": "train-*.parquet",
        "image_column": "image",
        "caption_column": "caption",
        "caption_is_tags": False,
    },
    "danbooru": {
        "pattern": "*.parquet",
        "image_column": "image",
        "caption_column": "tag_string_general",
        "caption_is_tags": True,
    },
    # 普通插画，读取时转成像素画。图像以文件形式存放，列里是文件名
    "illustration": {
        "pattern": "*.parquet",
        "image_column": "post_id",
        "image_dir": "images",
        "image_suffix": ".jpg",
        "caption_column": "tags",
        "caption_is_tags": True,
    },
}


def resolve_sources(entries: list[dict]) -> list[dict]:
    """把 ``{root, preset}`` 展开成完整的数据源描述。

    ``preset`` 取 ``SOURCE_PRESETS`` 里的名字，其余字段逐个覆盖。
    """
    out: list[dict] = []
    for entry in entries:
        preset = entry.get("preset")
        base = dict(SOURCE_PRESETS.get(preset, {})) if preset else {}
        base.update({key: value for key, value in entry.items() if key != "preset"})
        out.append(base)
    return out


def build_vocab(specs: list[tuple[Path, SourceSpec, list[Path]]], size: int) -> list[str]:
    """按词频截取词表。多个数据源共用一份，避免同义词各占一份下标。"""
    counts: Counter[str] = Counter()
    for _, spec, paths in specs:
        for path in paths:
            column = _read_table(path, [spec.caption_column], None)[spec.caption_column]
            for text in column:
                if not text:
                    continue
                if isinstance(text, list):
                    # JSONL 里的标签是列表
                    counts.update(str(tag).replace("_", " ") for tag in text)
                elif spec.caption_is_tags:
                    counts.update(tokenize_tags(text))
                else:
                    counts.update(tokenize(text))
    ordered = [word for word, _ in counts.most_common(size)]
    if not ordered:
        raise ValueError("描述语料为空，无法建立词表")
    return ordered


def prepare(
    sources: list[dict],
    output: Path,
    n_exact: int = N_EXACT,
    bits: int = UNIFORM_BITS,
    vocab_size: int = VOCAB_SIZE,
    limit: int | None = None,
    palette_samples: int | None = 3000,
    workers: int | None = None,
) -> dict:
    """整理多个数据源，返回写进 meta.json 的统计。

    ``sources`` 每项是 ``{root, pattern, image_column, caption_column, ...}``，
    描述与读取方式由 ``SourceSpec`` 决定。
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    resolved: list[tuple[Path, SourceSpec, list[Path]]] = []
    for entry in sources:
        spec = SourceSpec(
            pattern=entry.get("pattern", "*.parquet"),
            image_column=entry.get("image_column", "image"),
            image_dir=entry.get("image_dir"),
            image_suffix=entry.get("image_suffix", ""),
            caption_column=entry.get("caption_column", "caption"),
            caption_is_tags=entry.get("caption_is_tags", False),
            convert_grid=entry.get("convert_grid"),
            convert_colors=entry.get("convert_colors", 32),
        )
        root = Path(entry["root"])
        paths = sorted(root.glob(spec.pattern))
        if not paths:
            raise FileNotFoundError(f"{root} 下没有匹配 {spec.pattern} 的文件")
        resolved.append((root, spec, paths))

    print(f"[1/4] 统计全局调色板（精确段 {n_exact} 色 + {bits} bit 均匀段）", flush=True)
    counts = _collect_colors(resolved, palette_samples, n_exact)
    palette = _palette_from_counts(counts, n_exact, bits)
    save_palette(palette, output / "palette.npy")
    print(f"      统计到 {len(counts)} 种精确色，调色板共 {len(palette)} 色", flush=True)

    print(f"[2/4] 建立描述词表（上限 {vocab_size} 词，{len(resolved)} 个来源）", flush=True)
    vocab = build_vocab(resolved, vocab_size)
    (output / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    layout = TokenLayout(n_color=len(palette), n_tag=len(vocab), n_grid=len(GRID_SIZES))
    jobs: list[tuple] = []
    for root, spec, paths in resolved:
        jobs.extend(
            (str(root), str(path), None, palette, n_exact, bits, vocab, layout, spec) for path in paths
        )

    # limit 是全局预算，按均分给每个分片一份
    if limit is not None:
        per_shard = max(1, limit // max(1, len(jobs)))
        jobs = [(job[0], job[1], per_shard, *job[3:]) for job in jobs]

    worker_count = workers if workers is not None else min(len(jobs), os.cpu_count() or 1)
    worker_count = max(1, worker_count)
    print(f"[3/4] 编码图像（{len(jobs)} 个分片，{worker_count} 个进程）", flush=True)

    results: list[tuple] = []
    if worker_count == 1:
        for job in jobs:
            results.append(_encode_worker(job))
            print(f"  {results[-1][-1]}: {results[-1][3]} 张", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            for result in pool.map(_encode_worker, jobs):
                results.append(result)
                done = sum(item[3] for item in results)
                print(f"  {result[-1]}: {result[3]} 张，累计 {done} 张", flush=True)

    # 拼成样本级的扁平序列：每个样本在 token 流里占区间的 [起, 止)
    lengths_all: list[int] = []
    tiers_all: list[int] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for item in results:
        for length, tier in zip(item[1], item[2], strict=True):
            lengths_all.append(length)
            tiers_all.append(tier)
            spans.append((cursor, cursor + length))
            cursor += length

    tokens = np.concatenate([item[0] for item in results if item[0].size])
    if cursor != len(tokens):
        raise RuntimeError(f"样本长度合计 {cursor} 与 token 总数 {len(tokens)} 不一致")

    # 按档位稳定排序：同档内保持原有顺序，跨分片的样本归到一起
    order = sorted(range(len(lengths_all)), key=lambda index: (tiers_all[index], index))
    pieces = [tokens[spans[index][0] : spans[index][1]] for index in order]
    lengths_sorted = [lengths_all[index] for index in order]
    tiers_sorted = [tiers_all[index] for index in order]

    merged = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int32)
    offsets = np.zeros(len(lengths_sorted) + 1, dtype=np.int64)
    np.cumsum(lengths_sorted, out=offsets[1:])

    np.save(output / "tokens.npy", merged)
    np.save(output / "offsets.npy", offsets)
    np.save(output / "tiers.npy", np.asarray(tiers_sorted, dtype=np.int8))

    tier_hist = Counter(tiers_sorted)
    stats = {
        "samples": len(lengths_sorted),
        "n_color": len(palette),
        "n_exact": n_exact,
        "uniform_bits": bits,
        "vocab_size": len(vocab),
        "max_tags": MAX_TAGS,
        "max_run": MAX_RUN,
        "vocab_total": layout.vocab_size,
        "grids": list(GRID_SIZES),
        "tier_counts": {str(grid): tier_hist.get(index, 0) for index, grid in enumerate(GRID_SIZES)},
        "length_mean": float(np.mean(lengths_sorted)),
        "length_median": float(np.median(lengths_sorted)),
        "length_p90": float(np.percentile(lengths_sorted, 90)),
        "length_max": int(max(lengths_sorted)),
    }
    (output / "meta.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[4/4] 完成：{stats['samples']} 张，平均 {stats['length_mean']:.0f} token，"
        f"档位分布 {stats['tier_counts']}",
        flush=True,
    )
    return stats
