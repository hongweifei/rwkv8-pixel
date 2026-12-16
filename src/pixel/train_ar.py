"""训练自回归主干。

时间步上的循环是 Python 的：分块并行的 WKV 每块一次迭代，块长 128 时一条 800 token
的序列只有 7 次迭代，开销可忽略；真正的成本在 8 个块的矩阵乘上。
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

# 显存分配策略必须在导入 torch 之前设置。序列长度在一轮之内变化，反复申请与释放
# 大块显存会产生碎片；可扩展显存段让分配器把相邻的空闲块合并，避免总量够用却
# 申请不到连续空间
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config
from .data import LengthBucketSampler, TokenDataset, make_collate
from .device import autocast_dtype, describe_device, maybe_autocast, peak_memory, resolve_device
from .rwkv8 import ModelConfig, PixelLM
from .visual import grid_image


def build_model(config: dict, dataset: TokenDataset) -> PixelLM:
    arch = ModelConfig(
        layout=dataset.layout,
        d_model=config["d_model"],
        n_layer=config["n_layer"],
        n_head=config["n_head"],
        ffn_ratio=config["ffn_ratio"],
        deepembed=config.get("deepembed", True),
        head_dim=config.get("head_dim", 512),
        chunk=config.get("chunk", 128),
        grad_checkpoint=config.get("grad_checkpoint", True),
        rosa=config.get("rosa", False),
        length_weight=config.get("length_weight", 0.3),
        colour_consistency=float(config.get("colour_consistency", 0.0)),
    )
    return PixelLM(arch)


def _loader(
    dataset: TokenDataset,
    token_budget: int,
    shuffle: bool,
    workers: int,
    seed: int,
    max_batch: int,
    multiple: int,
) -> DataLoader:
    """按 token 预算出批的数据加载器。

    每批的 token 数大致恒定，批大小随样本长度浮动：短样本给大批，长样本给小批。
    GPU 的算力利用率由每步 token 数决定，固定样本数会让短样本吃不满算力。
    """
    pad = dataset.layout.pad
    sampler = LengthBucketSampler(
        dataset.lengths[dataset.indices],
        token_budget,
        shuffle=shuffle,
        drop_last=shuffle,
        seed=seed,
        max_batch=max_batch,
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        # Windows 的多进程要用 spawn，collate_fn 必须可被 pickle，不能传 lambda
        collate_fn=make_collate(pad, multiple),
        persistent_workers=workers > 0,
    )

def _compile(model: PixelLM, device: torch.device) -> tuple[object, bool]:
    """在 CUDA 上编译模型。

    编译把固定形状的批次提速一倍以上，代价是每个新形状要编译一次。词表两万四千余、
    参数两亿四千万时，单个数千 token 的形状编译八分钟以上仍未完成，因此本项目的
    配置都关闭编译。

    不加约束的 ``torch.compile`` 会为每个新的序列长度重新编译。放开动态形状
    （``dynamic=True``）在本模型的梯度检查点与自定义 autograd 组合下会触发 dynamo
    内部断言，这条路走不通。
    """
    if device.type != "cuda" or torch.version.hip:
        print("compile 只在 CUDA 上启用，当前后端跳过")
        return model, False
    torch._dynamo.config.cache_size_limit = 64
    return torch.compile(model), True


def train(
    config_path: Path,
    resume: Path | None = None,
    weights_only: bool = False,
    epochs: int | None = None,
    stage: int = 1,
) -> None:
    config = load_config(config_path)
    if epochs is not None:
        # 从权重续训时按实际需要追加轮次，不必改配置文件
        config["epochs"] = epochs
    device = resolve_device(config.get("device", "auto"))
    use_amp = bool(config.get("bf16", False))
    data_root = Path(config["data"])
    out_dir = Path(config["output"])
    out_dir.mkdir(parents=True, exist_ok=True)

    full = TokenDataset(data_root, stage=stage, rosa=config.get("rosa", False))
    total = len(full)
    generator = np.random.default_rng(config.get("split_seed", 0))
    order = generator.permutation(total)
    val_size = max(1, int(total * config.get("val_ratio", 0.02)))
    val_indices = np.sort(order[:val_size])
    train_indices = np.sort(order[val_size:])
    # 限定训练样本数，用于在小范围上验证一类改动；预测粗图只覆盖靠前的样本组，
    # 因此取排序后的前缀，落在这个范围里的样本才有预测可用
    limit = config.get("max_samples")
    if limit is not None:
        train_indices = train_indices[: int(limit)]
    # 只有训练集混入模型自己的粗图预测，验证集始终用真值条件，指标才可比
    coarse_mix = float(config.get("coarse_mix", 0.0)) if stage == 2 else 0.0
    consistency = float(config.get("colour_consistency", 0.0)) > 0
    train_set = TokenDataset(
        data_root,
        stage=stage,
        indices=train_indices,
        rosa=config.get("rosa", False),
        coarse_mix=coarse_mix,
        consistency=consistency,
    )
    val_set = TokenDataset(data_root, stage=stage, indices=val_indices, rosa=config.get("rosa", False))
    lengths = train_set.lengths

    workers = config.get("num_workers", 0)
    # 每批的 token 预算与单批样本上限。预算按实测吞吐取：每步约三万两千 token 时
    # 吞吐接近峰值，批再大收益很小而显存吃紧
    token_budget = int(config.get("token_budget", 32768))
    max_batch = int(config.get("max_batch", 32))
    multiple = int(config.get("pad_multiple", 128))
    loader = _loader(
        train_set,
        token_budget,
        True,
        workers,
        config.get("split_seed", 0),
        max_batch,
        multiple,
    )
    val_loader = _loader(
        val_set,
        token_budget,
        False,
        min(workers, 2),
        config.get("split_seed", 0),
        max_batch,
        multiple,
    )

    model = build_model(config, full).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], betas=(0.9, 0.95), weight_decay=config["weight_decay"]
    )
    accumulate = max(1, int(config.get("accumulate", 1)))
    # 调度器按参数更新的次数计：梯度累积若干小批才算一次更新。
    # 每个轮次末尾可能留下不足一次累积的批次，跨轮次累计后实际更新次数会略多于
    # epochs × len(loader) // accumulate，因此向上取整再留出余量，
    # 否则最后一个轮次会因「尝试步进超过总步数」而中断
    updates_per_epoch = -(-len(loader) // accumulate)
    total_steps = config["epochs"] * (updates_per_epoch + 1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config["lr"],
        total_steps=total_steps,
        pct_start=config["warmup_ratio"],
        final_div_factor=config["final_div_factor"],
    )

    start_epoch = 0
    best_val = float("inf")
    if resume is not None:
        # 断点文件含优化器状态，在 CPU 上读取再逐张量拷回，避免占用显存
        state = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        best_val = state.get("val_loss", float("inf"))
        if weights_only:
            print(f"仅载入 {resume} 的权重，优化器与学习率调度从零开始")
        else:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            # 恢复进度后以本次运行算出的总步数为准：轮次或累积设置变化后，
            # 断点里的旧总步数会让调度器与实际的更新次数脱节
            scheduler.total_steps = total_steps
            start_epoch = state["epoch"] + 1
        del state

    # 一致性约束需要调色板的 RGB，零号下标是透明，保持全零
    if model.cfg.colour_consistency > 0:
        palette = np.load(data_root / "palette.npy").astype(np.float32)
        model.colour_rgb[1 : len(palette) + 1].copy_(torch.from_numpy(palette))
        print(
            f"均值色一致性约束权重 {model.cfg.colour_consistency}，调色板 {len(palette):,} 色"
        )

    # torch.compile 只在 CUDA 上开：实测同一配置 16.3k → 52.3k tok/s。
    # ROCm 侧的 bf16 三角求解会退回通用求解器，编译直接失败，因此按后端判断。
    # 参数量要在包装前统计，OptimizedModule 走不通自定义方法
    parameters = model.parameter_count()
    arch = model.cfg
    model, compiled = _compile(model, device) if config.get("compile", False) else (model, False)

    print(
        f"设备: {describe_device(device)}，参数量 {parameters / 1e6:.2f}M，"
        f"词表 {full.layout.vocab_size}，序列长度 {lengths.min()}~{lengths.max()}"
        f"（中位 {int(np.median(lengths))}），训练 {len(train_indices)} / 验证 {len(val_indices)}，"
        f"每轮 {len(loader)} 步，编译={compiled}"
    )

    def evaluate() -> float:
        model.eval()
        total_loss = 0.0
        batches = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)
                loss_mask = batch["loss_mask"].to(device, non_blocking=True)
                predicted = batch["rosa"].to(device, non_blocking=True) if "rosa" in batch else None
                with maybe_autocast(device, use_amp):
                    _, loss = model(
                        input_ids,
                        targets,
                        loss_mask,
                        predicted,
                        (batch["area"].to(device, non_blocking=True) if "area" in batch else None),
                        (batch["condition_mean"].to(device, non_blocking=True) if "condition_mean" in batch else None),
                    )
                total_loss += loss.item()
                batches += 1
        return total_loss / max(batches, 1)

    scaler = torch.amp.GradScaler(device.type, enabled=autocast_dtype(device) == torch.float16)

    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        started = time.time()
        total_loss = 0.0
        window_loss = 0.0
        window_tokens = 0
        bad_steps = 0
        progress = tqdm(loader, desc=f"第 {epoch + 1}/{config['epochs']} 轮", unit="步")
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        for step, batch in enumerate(progress, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            loss_mask = batch["loss_mask"].to(device, non_blocking=True)
            predicted = batch["rosa"].to(device, non_blocking=True) if "rosa" in batch else None

            with maybe_autocast(device, use_amp):
                _, loss = model(
                    input_ids,
                    targets,
                    loss_mask,
                    predicted,
                    (batch["area"].to(device, non_blocking=True) if "area" in batch else None),
                    (batch["condition_mean"].to(device, non_blocking=True) if "condition_mean" in batch else None),
                )

            # 分块时间混合在极端序列上可能出现非有限值。跳过该步并计数，
            # 连续出现即停止。梯度累积中途遇到非有限值要整批作废：
            # 只清梯度会让后半段的梯度失去前半段的配对，等价于用半个批更新
            if not torch.isfinite(loss):
                bad_steps += 1
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                progress.set_postfix(nan=bad_steps, lr=f"{scheduler.get_last_lr()[0]:.2e}")
                if bad_steps >= 5:
                    raise SystemExit(f"连续 {bad_steps} 步损失非有限值：降低 lr 或把 chunk 调小")
                continue
            bad_steps = 0

            # 梯度累积：把若干个小批的梯度加在一起再更新一次，显存按单批占用，
            # 有效批大小按累积步数放大。除以累积步数让损失尺度与单批一致
            scaler.scale(loss / accumulate).backward()
            pending += 1
            if pending >= accumulate:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                # 调度器走完预定步数后保持最后一档学习率，不再步进：
                # 批次数的估算与实际可能差一步，不该因此中断整个训练
                if scheduler.last_epoch < scheduler.total_steps:
                    scheduler.step()
                pending = 0

            total_loss += loss.item()
            window_loss += loss.item()
            window_tokens += int(loss_mask.sum().item())
            if step % config["log_interval"] == 0:
                progress.set_postfix(
                    loss=f"{window_loss / config['log_interval']:.4f}",
                    tok_s=f"{window_tokens / config['log_interval']:.0f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    mem=f"{peak_memory(device):.1f}G",
                )
                window_loss = 0.0
                window_tokens = 0

        epoch_loss = total_loss / step
        val_loss = evaluate()
        model.train()
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "train_loss": epoch_loss,
            "val_loss": val_loss,
            "arch": {
                "d_model": arch.d_model,
                "n_layer": arch.n_layer,
                "n_head": arch.n_head,
                "ffn_ratio": arch.ffn_ratio,
                "deepembed": arch.deepembed,
                "head_dim": arch.head_dim,
                "chunk": arch.chunk,
                "rosa": arch.rosa,
                "length_weight": arch.length_weight,
                "colour_consistency": arch.colour_consistency,
            },
            "meta": full.meta,
            "stage": stage,
            "val_indices": val_indices.tolist(),
        }
        torch.save(state, out_dir / "last.pt")
        if math.isfinite(val_loss) and val_loss < best_val:
            best_val = val_loss
            torch.save(state, out_dir / "best.pt")
        print(
            f"第 {epoch + 1} 轮耗时 {time.time() - started:.0f}s，"
            f"训练损失 {epoch_loss:.4f}，验证损失 {val_loss:.4f}，"
            f"验证集每 token 比特 {val_loss / math.log(2):.3f}"
        )
        preview(model, full, out_dir, epoch + 1, device, use_amp, count=4)


@torch.no_grad()
def preview(
    model: PixelLM,
    dataset: TokenDataset,
    out_dir: Path,
    epoch: int,
    device: torch.device,
    use_amp: bool,
    count: int = 4,
) -> None:
    """每轮末用训练集的几条样本生成图像。

    阶段一从条件段续写整张粗网格图，产物是该档位的粗网格尺寸。阶段二续写细块，
    粗图条件来自样本自身的前缀，产物是细块的尺寸。两者都按各自的真实尺寸渲染，
    便于直接看出训练进展。
    """
    from .sample import grid_to_rgba, sample_codes, sequence_to_grid

    layout = dataset.layout
    palette = np.load(dataset.root / "palette.npy")
    picks = np.random.default_rng(epoch).choice(len(dataset), size=count, replace=False)
    prefixes = []
    sizes = []
    for index in picks:
        sequence = dataset.sequence(int(index))
        tier = tier_of(dataset, sequence)
        stop = int(np.flatnonzero(sequence == layout.img_start)[-1])
        if dataset.stage == 1:
            # 阶段一：条件段到最后一条 IMG_START 为止，目标是整张粗网格图
            prefixes.append(sequence[: stop + 1])
            sizes.append((tier.coarse_height, tier.coarse_width))
        else:
            # 阶段二：连粗图段一起作为条件，目标是细块
            coarse_end = int(np.flatnonzero(sequence == layout.coarse_end)[0])
            prefixes.append(sequence[: coarse_end + 2])
            block = min(tier.block, tier.width)
            sizes.append((min(tier.block, tier.height), block))

    width = max(len(item) for item in prefixes)
    batch = torch.full((count, width), layout.pad, dtype=torch.long)
    for row, item in enumerate(prefixes):
        batch[row, : len(item)] = torch.from_numpy(item.astype(np.int64))
    sequences = sample_codes(
        model,
        batch.to(device),
        device,
        temperature=0.9,
        top_k=64,
        max_tokens=4096,
        use_amp=use_amp,
        height=[height for height, _ in sizes],
        width=[width for _, width in sizes],
    )
    images = []
    for sequence, (height_px, width_px) in zip(sequences, sizes, strict=True):
        codes, _ = sequence_to_grid(sequence, layout, height_px, width_px)
        # 放大到短边约二百像素，各档位的图在预览里尺寸接近，便于横向比较
        scale = max(1, 192 // min(height_px, width_px))
        images.append(grid_to_rgba(codes, palette, scale=scale))
    grid_image(images, out_dir / f"stage{dataset.stage}-epoch{epoch:03d}.png")


def tier_of(dataset: TokenDataset, sequence: np.ndarray):
    """从序列的档位 token 反查档位。"""
    from .tiers import TIERS

    layout = dataset.layout
    positions = np.flatnonzero(
        (sequence >= layout.grid_start) & (sequence < layout.grid_start + layout.n_grid)
    )
    if positions.size == 0:
        return TIERS[-1]
    return TIERS[int(sequence[int(positions[0])]) - layout.grid_start]
