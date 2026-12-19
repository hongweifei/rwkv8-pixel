"""数据集整理：把源数据转成调色板、词表与两阶段的游程编码缓存。

产物落在输出目录下::

    palette.npy        (n_color, 3) 的 uint8 调色板
    vocab.json         描述用的词表
    stage1/tokens.npy  阶段一的整图序列，拼接成一维 int32
    stage1/offsets.npy (N + 1,) 的分段起点
    stage2/tokens.npy  阶段二的块序列
    stage2/offsets.npy (M + 1,) 的分段起点
    meta.json          整理参数与统计

阶段一的样本是整张 64 网格图；阶段二把同一张图的 256 网格切成 64 见方的块，
每块配上它在粗图上对应的区域作为条件。一张图产出一条阶段一样本与十六条阶段二样本，
两者共用同一份调色板与词表。

编码按分片分派给多个进程：单张图要解码、像素化、映射调色板、做游程编码，
全是单线程的 CPU 计算，串行跑 31 万张要几小时而全部核心只用一个。
"""

from __future__ import annotations

import io
import json
import os
import re
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from ..convert import PixelizeOptions, pixelize
from ..palette import UNIFORM_BITS, PaletteMapper, palette_from_counts, save_palette
from ..runs import MAX_RUN
from ..tiers import TIERS, tiers_for_size
from ..tokens import TokenLayout
from ..twostage import (
    split_blocks,
    split_strips,
    stage_one_sequence,
    stage_two_sequence,
)

# 词表规模。描述语料按词频截取，低频专名退化为忽略
VOCAB_SIZE = 4000
MAX_TAGS = 32
# 调色板精确段容量。实测插画像素化后 4000 张就有 869 万种精确颜色，
# 容量从 4096 提到 16384 时平均最近邻距离从 6.66 降到 4.51
N_EXACT = 3584
# 每个子进程一次处理多少张图像。每处理完一块就落盘并释放序列，
# 单进程的内存占用因此与分片大小无关。取值偏大是因为清单类数据源
# 每次都从文件开头按行跳过，块太小会让重复扫描成为主要开销
CHUNK = 1500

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
    # 数据是普通插画，需要在编码时先转成像素画。
    # 本身画在像素网格上的数据（如精灵图）保持原样，直接规整到档位网格
    is_illustration: bool = False
    # 插画转像素画时的每图颜色上限，0 表示交给全局调色板
    convert_colors: int = 0
    # 每张图产出几个分辨率档。1 表示只取源尺寸对应的档，None 表示全部
    tier_levels: int | None = None
    # 每个档位最多取几个细块进阶段二。None 表示全部；按条带切分时这个数是条带的上限。
    # 一张图的全部分块在三个档位下约一百五十个，数据量上万后阶段二会膨胀到
    # 上千万条；按等距抽取可以保留跨图的多样性，同时把总量控制在可训练的规模
    stage_two_blocks: int | None = None
    # 阶段二的目标单位：block 逐块，strip 整行条带。条带把同一行内的所有块放进一条
    # 序列，游程可以跨过原先的块边界，横向的块缝因此消失
    stage_two_unit: str = "block"
    # 阶段二的条件区域向四周各扩展几个粗格。相邻块因此共享粗格，
    # 接缝两侧拿到同一片信息；0 表示只取块自身对应的区域
    stage_two_margin: int = 0
    # 切块起点的随机偏移开关。开启后每张图按内容散列取一个粗格整数倍的偏移，
    # 块的对齐方式随之错开但粗格对应保持整齐；关闭时全部从零开始对齐
    stage_two_jitter: int = 0


def tokenize(text: str) -> list[str]:
    """描述按小写字母数字切词。标点只起分隔作用，不单独成 token。"""
    return _TOKEN.findall(text.lower())


def tokenize_tags(text: str) -> list[str]:
    """Danbooru 的标签串按空格切分，下划线换成空格以便与 AMBER 的描述共用词表。"""
    return [piece.replace("_", " ") for piece in text.split() if piece]


def _collect_colors(
    resolved: list[tuple[Path, SourceSpec, list[Path]]], limit_per_file: int | None
) -> Counter[int]:
    """统计所有来源的精确颜色频次。

    插画先按档位转成像素画再统计：直接统计原图会让调色板被几万种过渡色撑满，
    而实际编码的对象是转换之后的离散色。每个档位都要统计，小档位的颜色分布
    与大档位不同，漏掉会让该档位编码时找不到合适的代表色。
    """
    counts: Counter[int] = Counter()
    for root, spec, paths in resolved:
        for path in paths:
            rows = _rows(root, path, spec, limit_per_file)
            for row in rows:
                pixels = row["pixels"]
                if not spec.is_illustration:
                    opaque = pixels[..., 3] > 0
                    if opaque.any():
                        values = pixels[opaque][:, :3].astype(np.int64)
                        keys = (values[:, 0] << 16) | (values[:, 1] << 8) | values[:, 2]
                        counts.update(Counter(keys.tolist()))
                    continue

                image = Image.fromarray(pixels, mode="RGBA")
                for tier in tiers_for_size(*image.size, levels=spec.tier_levels):
                    small = pixelize(
                        image,
                        PixelizeOptions(
                            size=(tier.width, tier.height), colors=spec.convert_colors
                        ),
                    )
                    array = np.asarray(small)
                    opaque = array[..., 3] > 0
                    if not opaque.any():
                        continue
                    values = array[opaque][:, :3].astype(np.int64)
                    keys = (values[:, 0] << 16) | (values[:, 1] << 8) | values[:, 2]
                    counts.update(Counter(keys.tolist()))
    return counts


def _palette_from_counts(counts: Counter[int], n_exact: int, bits: int) -> np.ndarray:
    """按频次取精确段，再接均匀格。"""
    return palette_from_counts(counts, n_exact, bits)

def _read_table(
    path: Path, columns: list[str], limit: int | None, skip: int = 0
) -> dict[str, list]:
    """读取一个分片的一段，返回按列组织的列表。

    parquet 是主格式；JSONL 用于标签与文件名分离的清单，逐行解析后转成同样的列结构。
    ``skip`` 与 ``limit`` 一起划出本进程负责的行区间：JSONL 只有单个文件，
    按行分段才能让多个进程并行，否则每个进程都要从头解析整个清单。
    """
    if path.suffix == ".jsonl":
        rows: list[dict] = []
        seen = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                seen += 1
                if seen <= skip:
                    continue
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
        return {name: [row.get(name) for row in rows] for name in columns}

    table = pq.read_table(path, columns=columns)
    if skip:
        table = table.slice(skip)
    if limit is not None:
        table = table.slice(0, limit)
    return {name: table[name].to_pylist() for name in columns}


def _segments(path: Path, total: int | None, parts: int) -> list[tuple[int, int | None]]:
    """把一份数据的行区间切成若干段，返回 (起点, 行数) 的列表。

    清单类文件（JSONL）按行切分，让多个进程各读一段；parquet 本身可以按行切片，
    同样适用。
    """
    if parts <= 1:
        return [(0, total)]
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            lines = sum(1 for line in handle if line.strip())
    else:
        lines = int(pq.ParquetFile(path).metadata.num_rows)
    if total is not None:
        lines = min(lines, total)
    if lines == 0:
        return []
    size = (lines + parts - 1) // parts
    return [(skip, min(size, lines - skip)) for skip in range(0, lines, size)]


def _rows(root: Path, path: Path, spec: SourceSpec, limit: int | None, skip: int = 0) -> list[dict]:
    """读取一个分片的一段，返回统一的 {pixels, text} 列表。

    ``pixels`` 是已经解码进内存的 RGBA 数组，文件句柄在读取后立即释放：
    分片动辄上万张图，惰性打开的句柄会撞上系统的打开文件上限。
    """
    columns_in = _read_table(path, [spec.image_column, spec.caption_column], limit, skip)
    images = columns_in[spec.image_column]
    texts = columns_in[spec.caption_column]
    out: list[dict] = []
    for blob, text in zip(images, texts, strict=True):
        if spec.image_dir is not None:
            # 图像在磁盘上，列里存的是文件名
            with Image.open(root / spec.image_dir / f"{blob}{spec.image_suffix}") as handle:
                pixels = np.asarray(handle.convert("RGBA"))
        elif isinstance(blob, dict) and blob.get("bytes") is not None:
            with Image.open(io.BytesIO(blob["bytes"])) as handle:
                pixels = np.asarray(handle.convert("RGBA"))
        else:
            continue
        caption = text or ""
        if spec.caption_is_tags and isinstance(caption, list):
            # JSONL 里的标签是列表，拼接成空格分隔的串以复用同一条分词路径
            caption = " ".join(str(tag) for tag in caption)
        out.append({"pixels": pixels, "text": caption})
    return out


def _spread(items: list, limit: int | None) -> list:
    """按等距抽取把列表裁到 ``limit`` 项，保持覆盖整个区域。

    顺序截断只会留下左上角的一块，抽出的样本在空间上偏斜；等距抽取让留下的块
    均匀分布，跨图的多样性也不受影响。
    """
    if limit is None or len(items) <= limit:
        return items
    if limit <= 0:
        raise ValueError(f"阶段二的块数上限必须为正数，收到 {limit}")
    step = len(items) / limit
    return [items[int(index * step)] for index in range(limit)]


class _Encoder:
    """子进程侧的编码器：调色板与词表在进程内初始化一次，之后逐张复用。

    每张图按其源尺寸进入对应的档位，产出两套样本：阶段一的整图序列，
    与阶段二的一批块序列。两套共用同一份调色板与词表。
    """

    palette: np.ndarray | None = None
    mapper: PaletteMapper | None = None
    layout: TokenLayout | None = None
    word_index: dict[str, int] | None = None

    @classmethod
    def setup(
        cls, palette: np.ndarray, n_exact: int, bits: int, vocab: list[str], layout: TokenLayout
    ) -> None:
        cls.palette = palette
        cls.mapper = PaletteMapper(palette, n_exact, bits)
        cls.layout = layout
        cls.word_index = {word: index for index, word in enumerate(vocab)}

    @staticmethod
    def _origin_jitter(block: int, ratio: int, seed: int) -> tuple[int, int]:
        """按粗格整数倍取一个随机起点偏移，让模型见到粗格对齐的各种偏移。

        偏移必须是 ratio 的整数倍，块在粗图上的对应区域才与块内像素保持整齐的
        逐格对应；任意像素偏移会让条件与目标错开半格，模型学到的对齐随之含糊。
        种子由图像内容与档位散列得到，重建数据时结果可复现，与分片顺序无关。
        """
        steps = max(1, block // max(1, ratio))
        if steps <= 1:
            return (0, 0)
        generator = np.random.default_rng(seed)
        return (
            int(generator.integers(0, steps)) * ratio,
            int(generator.integers(0, steps)) * ratio,
        )

    @classmethod
    def encode_rows(
        cls, rows: list[dict], spec: SourceSpec
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """把一批已解码的图像行编码成两阶段的序列，返回 (阶段一, 阶段二)。"""
        if cls.layout is None or cls.word_index is None or cls.mapper is None:
            raise RuntimeError("编码器尚未初始化")
        mapper, layout, word_index = cls.mapper, cls.layout, cls.word_index

        stage_one: list[np.ndarray] = []
        stage_two: list[np.ndarray] = []
        for row in rows:
            pixels = row["pixels"]
            image = Image.fromarray(pixels, mode="RGBA")
            words = tokenize_tags(row["text"]) if spec.caption_is_tags else tokenize(row["text"])
            tag_ids = [word_index[word] for word in words if word in word_index]

            # 一张图产出多个分辨率档：缩小是真正的降采样，得到的是该尺寸应有的细节量。
            # 这样每个档位都有样本，多分辨率才真正生效
            for tier in tiers_for_size(*image.size, levels=spec.tier_levels):
                source = image
                if spec.is_illustration:
                    # 直接给目标尺寸，一步缩到位。先按长边对齐再缩到档位会产生
                    # 二次重采样，短边差几像素时还会被判成放大而插值出假细节
                    source = pixelize(
                        image,
                        PixelizeOptions(
                            size=(tier.width, tier.height),
                            colors=spec.convert_colors,
                        ),
                    )
                fine = cls._codes(source, mapper, tier.width, tier.height)
                # 粗图由细图按块取代表色得到，阶段一在粗网格上整图生成
                coarse = cls._downsample(fine, tier.coarse_height, tier.coarse_width)

                stage_one.append(
                    np.asarray(
                        stage_one_sequence(layout, tier.index, tag_ids, coarse, MAX_TAGS),
                        dtype=np.int32,
                    )
                )
                if spec.stage_two_unit == "strip":
                    blocks = split_strips(
                        fine, coarse, tier.ratio, tier.block, spec.stage_two_margin
                    )
                    if (
                        spec.stage_two_blocks is not None
                        and len(blocks) > spec.stage_two_blocks
                    ):
                        # 等距抽取会总是拿到最左一列；按图像内容散列取随机子集，各列覆盖均衡
                        generator = np.random.default_rng(
                            zlib.crc32(pixels.tobytes()) + tier.index
                        )
                        chosen = generator.choice(
                            len(blocks), size=spec.stage_two_blocks, replace=False
                        )
                        blocks = [blocks[int(index)] for index in sorted(chosen)]
                else:
                    origin = (
                        cls._origin_jitter(
                            tier.block, tier.ratio, zlib.crc32(pixels.tobytes()) + tier.index
                        )
                        if spec.stage_two_jitter
                        else (0, 0)
                    )
                    blocks = split_blocks(
                        fine, coarse, tier.ratio, tier.block, spec.stage_two_margin, origin
                    )
                for sample in _spread(blocks, spec.stage_two_blocks):
                    stage_two.append(
                        np.asarray(
                            stage_two_sequence(layout, tier.index, tag_ids, sample, MAX_TAGS),
                            dtype=np.int32,
                        )
                    )

        return stage_one, stage_two

    @staticmethod
    def _downsample(codes: np.ndarray, height: int, width: int) -> np.ndarray:
        """把网格图缩到 ``height × width``，每个目标单元取源区域里出现最多的码。

        取众数而不是均值：码是调色板下标，下标做平均没有意义。源尺寸是目标尺寸的
        整数倍时按块统计；否则用最近邻取点，避免块边界不对齐产生的伪影。

        众数出现平局时优先取不透明码：透明码 0 是最小下标，平局若取最小下标会让
        透明码胜出，画面被挖出细碎的洞。
        """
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
        # 每个单元的候选值先升序排出，再两两比较得到各自的出现次数。排序让
        # argmax 在次数相同时自然取到较小的码；把非透明码的分数抬高一档，
        # 平局时不透明码胜出
        ordered = np.sort(blocks, axis=-1)
        counts = (ordered[..., :, None] == ordered[..., None, :]).sum(axis=-1)
        score = counts.astype(np.int64) * 2 + (ordered != 0)
        winner = score.argmax(axis=-1)
        return np.take_along_axis(ordered, winner[..., None], axis=-1)[..., 0].astype(codes.dtype)

    @staticmethod
    def _codes(image: Image.Image, mapper: PaletteMapper, width: int, height: int) -> np.ndarray:
        """把图像解成 ``height × width`` 的调色板下标图，0 表示透明。

        缩放一律用面积平均。``pixelize`` 已按档位尺寸输出，正常不会走到缩放这一步；
        保留它是为了让本函数对任意输入尺寸都成立。
        """
        rgba = image.convert("RGBA")
        if rgba.size != (width, height):
            rgba = rgba.resize((width, height), Image.BOX)
        pixels = np.asarray(rgba)
        opaque = pixels[..., 3] > 0
        codes = np.zeros(pixels.shape[:2], dtype=np.int64)
        if opaque.any():
            # 下标 0 留给透明，调色板下标整体加 1
            codes[opaque] = mapper(pixels[opaque, :3].reshape(-1, 3)).reshape(-1) + 1
        return codes


def _encode_worker(args: tuple):
    (root, path, limit, skip, palette, n_exact, bits, vocab, layout, spec, output, tag) = args
    _Encoder.setup(palette, n_exact, bits, vocab, layout)
    directory = Path(output)

    # 按小块处理并即时落盘：一个分片的全部序列在内存里会占到数 GB，
    # 多个进程并行时足以把内存耗尽。分块让单进程占用与分片大小无关
    processed = 0
    written = 0
    parts: list[str] = []
    while limit is None or processed < limit:
        take = CHUNK if limit is None else min(CHUNK, limit - processed)
        rows = _rows(Path(root), Path(path), spec, take, skip + processed)
        if not rows:
            break
        stage_one, stage_two = _Encoder.encode_rows(rows, spec)
        name = f"{tag}-{len(parts):04d}"
        one = _write_shard(directory / "stage1", name, stage_one)
        _write_shard(directory / "stage2", name, stage_two)
        processed += len(rows)
        written += one[0]
        del stage_one, stage_two
        parts.append(name)

    return processed, written, written, Path(path).name, parts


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
    # 普通插画，编码时先转成像素画。图像以文件形式存放，列里是文件名
    "illustration": {
        "pattern": "*.jsonl",
        "image_column": "post_id",
        "image_dir": "images",
        "image_suffix": ".jpg",
        "caption_column": "tags",
        "caption_is_tags": True,
        "is_illustration": True,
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


def build_vocab(
    specs: list[tuple[Path, SourceSpec, list[Path]]], size: int, sample: int = 20000
) -> list[str]:
    """按词频截取词表。多个数据源共用一份，避免同义词各占一份下标。

    词频只需要有代表性的样本：描述用词的长尾极长，数万条之后新增的词形基本都是
    低频专名，落在截断之外。``sample`` 给出每个来源最多统计多少条。
    """
    counts: Counter[str] = Counter()
    for _, spec, paths in specs:
        per_file = max(1, sample // max(1, len(paths)))
        for path in paths:
            column = _read_table(path, [spec.caption_column], per_file)[spec.caption_column]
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
    描述与读取方式由 ``SourceSpec`` 决定。图像按自身尺寸进入对应档位，
    见 ``tiers``。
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
            is_illustration=entry.get("is_illustration", False),
            convert_colors=entry.get("convert_colors", 0),
            tier_levels=entry.get("tier_levels"),
            stage_two_blocks=entry.get("stage_two_blocks"),
            stage_two_margin=entry.get("stage_two_margin", 0),
            stage_two_jitter=entry.get("stage_two_jitter", 0),
            stage_two_unit=entry.get("stage_two_unit", "block"),
        )
        root = Path(entry["root"])
        paths = sorted(root.glob(spec.pattern))
        if not paths:
            raise FileNotFoundError(f"{root} 下没有匹配 {spec.pattern} 的文件")
        resolved.append((root, spec, paths))

    print(f"[1/4] 统计全局调色板（精确段 {n_exact} 色）", flush=True)
    counts = _collect_colors(resolved, palette_samples)
    palette = palette_from_counts(counts, n_exact, bits)
    save_palette(palette, output / "palette.npy")
    print(f"      统计到 {len(counts):,} 种精确色，调色板共 {len(palette):,} 色", flush=True)

    print(f"[2/4] 建立描述词表（上限 {vocab_size} 词，{len(resolved)} 个来源）", flush=True)
    vocab = build_vocab(resolved, vocab_size)
    (output / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    # 码 0 表示透明，调色板的第 i 个颜色用码 i+1，因此最大码等于调色板容量。
    # 颜色段必须留出这一个位置，否则最大码会与长度码 1 撞在同一个 token 上，
    # 那一像素在解码时会被读成长度而使整行少一个像素
    layout = TokenLayout(n_color=len(palette) + 1, n_tag=len(vocab), n_grid=len(TIERS))
    if len(palette) >= layout.n_color:
        raise ValueError(
            f"调色板的 {len(palette)} 个颜色需要码 1…{len(palette)}，"
            f"超出颜色段容量 {layout.n_color}"
        )
    worker_count = max(1, workers if workers is not None else (os.cpu_count() or 1))

    # 任务按「文件 × 行区间」切分。清单类数据源只有一个文件，按行切成多段才能
    # 让多个进程并行；parquet 有多个文件时每片本身已经足够大，不再细分
    jobs: list[tuple] = []
    for root, spec, paths in resolved:
        per_file = None if limit is None else max(1, limit // max(1, len(paths)))
        for path in paths:
            for skip, take in _segments(path, per_file, worker_count):
                tag = f"part-{len(jobs):03d}"
                jobs.append(
                    (
                        str(root),
                        str(path),
                        take,
                        skip,
                        palette,
                        n_exact,
                        bits,
                        vocab,
                        layout,
                        spec,
                        str(output),
                        tag,
                    )
                )

    print(f"[3/4] 编码图像（{len(jobs)} 个分片，{worker_count} 个进程）", flush=True)

    tags: list[str] = []
    done = 0

    def collect(result: tuple) -> None:
        nonlocal done
        count, _, _, name, parts = result
        tags.extend(parts)
        done += count
        print(f"  {name}: {count} 张，累计 {done} 张", flush=True)

    if worker_count == 1:
        for job in jobs:
            collect(_encode_worker(job))
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            for result in pool.map(_encode_worker, jobs):
                collect(result)

    if not tags:
        raise RuntimeError("没有编码出任何样本")

    stats = {
        "n_color": layout.n_color,
        "palette_size": len(palette),
        "n_exact": n_exact,
        "uniform_bits": bits,
        "vocab_size": len(vocab),
        "max_tags": MAX_TAGS,
        "max_run": MAX_RUN,
        "vocab_total": layout.vocab_size,
        # 阶段二每个档位保留的细块数，None 表示全部。复核脚本据此还原取样
        "stage_two_blocks": resolved[0][1].stage_two_blocks,
        "stage_two_margin": resolved[0][1].stage_two_margin,
        "stage_two_jitter": resolved[0][1].stage_two_jitter,
        "stage_two_unit": resolved[0][1].stage_two_unit,
        "tiers": [
            {
                "height": tier.height,
                "width": tier.width,
                "coarse_height": tier.coarse_height,
                "coarse_width": tier.coarse_width,
                "block": tier.block,
                "aspect": tier.aspect,
            }
            for tier in TIERS
        ],
    }
    stats.update(_merge_stage(output / "stage1", tags, "stage1"))
    stats.update(_merge_stage(output / "stage2", tags, "stage2"))
    (output / "meta.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[4/4] 完成：阶段一 {stats['stage1_samples']:,} 条（中位 {stats['stage1_length_median']:.0f} token），"
        f"阶段二 {stats['stage2_samples']:,} 条（中位 {stats['stage2_length_median']:.0f} token）",
        flush=True,
    )
    return stats


def _write_shard(directory: Path, tag: str, sequences: list[np.ndarray]) -> tuple[int, int]:
    """把一个分片的序列就地写成文件，返回样本数与 token 总数。

    分片直接落盘而不是回传给父进程：十万张图的规模下，所有分片的序列在内存里
    聚齐需要数 GB，父进程会因内存耗尽被系统终止。
    """
    directory.mkdir(parents=True, exist_ok=True)
    lengths = np.fromiter((len(item) for item in sequences), dtype=np.int64, count=len(sequences))
    merged = np.concatenate(sequences).astype(np.int32) if sequences else np.zeros(0, np.int32)
    np.save(directory / f"{tag}.tokens.npy", merged)
    np.save(directory / f"{tag}.lengths.npy", lengths)
    return len(lengths), int(lengths.sum())


def _merge_stage(directory: Path, tags: list[str], prefix: str) -> dict:
    """按分片顺序拼成单个 tokens 与 offsets 文件，返回该阶段的统计。"""
    directory.mkdir(parents=True, exist_ok=True)
    lengths = np.concatenate([np.load(directory / f"{tag}.lengths.npy") for tag in tags])
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])

    # 先按总量分配，再逐片填入，任一时刻只多驻留一个分片
    merged = np.empty(int(offsets[-1]), dtype=np.int32)
    cursor = 0
    for tag in tags:
        part = np.load(directory / f"{tag}.tokens.npy")
        merged[cursor : cursor + len(part)] = part
        cursor += len(part)
        (directory / f"{tag}.tokens.npy").unlink()
        (directory / f"{tag}.lengths.npy").unlink()

    np.save(directory / "tokens.npy", merged)
    np.save(directory / "offsets.npy", offsets)

    values = np.asarray(lengths)
    return {
        f"{prefix}_samples": len(lengths),
        f"{prefix}_length_mean": float(values.mean()),
        f"{prefix}_length_median": float(np.median(values)),
        f"{prefix}_length_p90": float(np.percentile(values, 90)),
        f"{prefix}_length_max": int(values.max()),
    }
