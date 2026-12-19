"""命令行入口。"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(add_completion=False, help="像素画文本到图像模型")


@app.command()
def prepare(
    source: Annotated[
        list[str],
        typer.Option(
            "--source",
            "-s",
            help="数据源，格式 名字=目录，可重复。名字取 amber、illustration 或 danbooru",
        ),
    ] = ["amber=data/amber"],
    output: Annotated[Path, typer.Option(help="产物目录")] = Path("data/encoded"),
    n_exact: Annotated[
        int | None, typer.Option(help="调色板精确段容量，缺省按数据形态取默认值")
    ] = None,
    vocab_size: Annotated[int, typer.Option(help="描述词表容量")] = 4000,
    limit: Annotated[int | None, typer.Option(help="最多处理多少张，用于快速试跑")] = None,
    palette_samples: Annotated[int | None, typer.Option(help="统计调色板时每个分片最多取多少张")] = 3000,
    stage_two_blocks: Annotated[
        int | None, typer.Option(help="每个档位最多取几个细块进阶段二，缺省取全部")
    ] = None,
    stage_two_margin: Annotated[
        int, typer.Option(help="阶段二条件区域向四周扩展几个粗格，相邻块因此共享粗格")
    ] = 0,
    stage_two_jitter: Annotated[
        int, typer.Option(help="切块起点按粗格整数倍随机偏移的开关")
    ] = 0,
    stage_two_unit: Annotated[
        str, typer.Option(help="阶段二目标单位：block 逐块，strip 整行条带")
    ] = "block",
    workers: Annotated[int | None, typer.Option(help="编码进程数，缺省按 CPU 核数")] = None,
) -> None:
    """整理数据集：调色板、描述词表与两阶段的游程编码缓存。"""
    from .data.prepare import N_EXACT, resolve_sources
    from .data.prepare import prepare as run

    entries = [_parse_source(text) for text in source]
    for entry in entries:
        if stage_two_blocks is not None:
            entry["stage_two_blocks"] = stage_two_blocks
        entry["stage_two_margin"] = stage_two_margin
        entry["stage_two_jitter"] = stage_two_jitter
        entry["stage_two_unit"] = stage_two_unit
    run(
        resolve_sources(entries),
        output,
        n_exact=N_EXACT if n_exact is None else n_exact,
        vocab_size=vocab_size,
        limit=limit,
        palette_samples=palette_samples,
        workers=workers,
    )


def _parse_source(text: str) -> dict:
    """解析 ``名字=目录`` 或 ``名字=目录:通配``。"""
    if "=" not in text:
        raise typer.BadParameter(f"数据源要写成 名字=目录，收到 {text}")
    name, rest = text.split("=", 1)
    pattern = None
    if ":" in rest:
        rest, pattern = rest.rsplit(":", 1)
    entry: dict = {"root": rest, "preset": name}
    if pattern:
        entry["pattern"] = pattern
    return entry


@app.command()
def train(
    config: Annotated[Path, typer.Option("--config", "-c", help="配置文件")] = Path("configs/stage1-5090.yaml"),
    epochs: Annotated[int | None, typer.Option(help="覆盖配置里的轮数")] = None,
    stage: Annotated[int, typer.Option(help="阶段：1 生成粗网格整图，2 细化细块")] = 1,
) -> None:
    """训练自回归主干。"""
    from .train_ar import train as run

    run(config, epochs=epochs, stage=stage)


@app.command()
def resume(
    config: Annotated[Path, typer.Option("--config", "-c", help="配置文件")] = Path("configs/stage1-5090.yaml"),
    checkpoint: Annotated[Path, typer.Option(help="断点文件")] = Path("out/stage1/last.pt"),
    epochs: Annotated[int | None, typer.Option(help="本段要跑多少轮")] = None,
    weights_only: Annotated[bool, typer.Option(help="只载入权重，优化器与调度从零开始")] = False,
    stage: Annotated[int, typer.Option(help="阶段：1 生成粗网格整图，2 细化细块")] = 1,
) -> None:
    """从断点续训。"""
    from .train_ar import train as run

    run(config, resume=checkpoint, weights_only=weights_only, epochs=epochs, stage=stage)


@app.command()
def sample(
    config: Annotated[Path, typer.Option("--config", "-c", help="配置文件")] = Path("configs/stage1-5090.yaml"),
    checkpoint: Annotated[Path, typer.Option(help="权重文件")] = Path("out/stage1/best.pt"),
    prompt: Annotated[str, typer.Option(help="描述")] = "1girl long hair blue eyes smile",
    num: Annotated[int, typer.Option(help="生成张数")] = 8,
    temperature: Annotated[float, typer.Option(help="采样温度")] = 0.9,
    top_k: Annotated[int, typer.Option(help="截断到概率最高的前 k 个")] = 64,
    seed: Annotated[int, typer.Option(help="随机种子")] = 0,
    output: Annotated[Path, typer.Option(help="输出文件")] = Path("out/sample.png"),
    length: Annotated[int, typer.Option(help="目标长边，取 64、128 或 256")] = 256,
    aspect: Annotated[str, typer.Option(help="宽高比，取 1:1、4:3、3:4、2:1 或 1:2")] = "1:1",
) -> None:
    """按描述生成像素画。"""
    from .config import load_config
    from .sampling import run_sample

    run_sample(
        load_config(config),
        checkpoint,
        prompt,
        num=num,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        output=output,
        length=length,
        aspect=aspect,
    )


@app.command()
def imagine(
    stage1: Annotated[Path, typer.Option(help="阶段一权重")] = Path("out/stage1/best.pt"),
    stage2: Annotated[Path, typer.Option(help="阶段二权重")] = Path("out/stage2/best.pt"),
    config: Annotated[Path, typer.Option("--config", "-c", help="配置文件")] = Path("configs/local-sample.yaml"),
    prompt: Annotated[str, typer.Option(help="描述")] = "1girl long hair blue eyes smile",
    num: Annotated[int, typer.Option(help="生成张数")] = 4,
    temperature: Annotated[float, typer.Option(help="采样温度")] = 0.9,
    top_k: Annotated[int, typer.Option(help="截断到概率最高的前 k 个")] = 64,
    seed: Annotated[int, typer.Option(help="随机种子")] = 0,
    overlap: Annotated[bool, typer.Option(help="开启后按两个起点各生成一次并取平均，耗时翻倍")] = False,
    output: Annotated[Path, typer.Option(help="输出文件")] = Path("out/imagine.png"),
    length: Annotated[int, typer.Option(help="目标长边，取 64、128 或 256")] = 256,
    aspect: Annotated[str, typer.Option(help="宽高比，取 1:1、4:3、3:4、2:1 或 1:2")] = "3:4",
) -> None:
    """按描述生成像素画，跑完整的两阶段管线。"""
    from .config import load_config
    from .pipeline import run_imagine

    run_imagine(
        load_config(config),
        stage1,
        stage2,
        prompt,
        num=num,
        length=length,
        aspect=aspect,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        overlap=overlap,
        output=output,
    )


@app.command()
def reconstruct(
    config: Annotated[Path, typer.Option("--config", "-c", help="配置文件")] = Path("configs/stage1-5090.yaml"),
    count: Annotated[int, typer.Option(help="重建多少张")] = 8,
    seed: Annotated[int, typer.Option(help="随机种子")] = 0,
    output: Annotated[Path, typer.Option(help="输出文件")] = Path("out/reconstruct.png"),
) -> None:
    """把数据集的游程编码解回像素图，检验编码是否无损。"""
    from .config import load_config
    from .sampling import run_reconstruct

    run_reconstruct(load_config(config), count=count, seed=seed, output=output)


@app.command()
def gui(
    config: Annotated[Path, typer.Option("--config", "-c", help="配置文件")] = Path("configs/local-sample.yaml"),
) -> None:
    """打开文生图界面。"""
    from .gui import main as run_gui

    run_gui(config)


if __name__ == "__main__":
    app()
