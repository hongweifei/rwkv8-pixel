"""像素画自回归模型：以文本描述为条件，逐 token 生成游程编码的图像。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as _checkpoint

from ..tokens import TokenLayout
from .block import RWKV8Block
from .rosa import EmbedROSA, ROSAState, rosa_batch

# 计算损失时一次处理多少个 token。整批一次算完的显存峰值集中在交叉熵对
# logits 的上转上，按块累加把这块峰值摊平，结果与整批计算一致
LOSS_CHUNK = 4096


@dataclass(frozen=True)
class ModelConfig:
    layout: TokenLayout
    d_model: int = 256
    n_layer: int = 8
    n_head: int = 4
    ffn_ratio: float = 4.0
    deepembed: bool = True
    head_dim: int = 512
    # 块内并行的时间步长。实测 128 是本机最优：更小块长带来更多小块矩阵乘，
    # 这块只有 4 个 CU 的核显吃不满；更大块长让三角求解与注意力矩阵的开销超过收益
    chunk: int = 128
    grad_checkpoint: bool = True
    rosa: bool = False
    # 长度码在损失里的权重。游程编码下长游程只需两个 token 就覆盖整行，
    # 不降权时模型会偏好大游程，输出退化为大块单色
    length_weight: float = 0.3
    # 均值色一致性约束的权重。取零表示不加这一项
    colour_consistency: float = 0.0

    @property
    def head_size(self) -> int:
        return self.d_model // self.n_head


class PixelLM(nn.Module):
    """RWKV-8 主干 + 输出头。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.layout.vocab_size, cfg.d_model)
        # 输出头比隐藏维宽：图像段要在这段词表上做 1024 类的选择，加宽投影能在
        # 不增加主干深度的前提下提高这一段的判别力，代价只有 head_dim×d_model 的参数
        self.head = nn.Linear(cfg.d_model, cfg.head_dim, bias=False)
        self.out = nn.Linear(cfg.head_dim, cfg.layout.vocab_size, bias=False)
        # 调色板各下标对应的 RGB，供一致性约束把颜色分布折算成平均色。
        # 零号下标是透明，保持全零
        self.register_buffer(
            "colour_rgb", torch.zeros(cfg.layout.n_color, 3), persistent=False
        )
        self.blocks = nn.ModuleList(
            RWKV8Block(
                cfg.d_model,
                cfg.n_head,
                cfg.ffn_ratio,
                vocab_size=cfg.layout.vocab_size if cfg.deepembed else 0,
                chunk=cfg.chunk,
            )
            for _ in range(cfg.n_layer)
        )
        self.ln_out = nn.LayerNorm(cfg.d_model)
        self.rosa_emb = EmbedROSA(cfg.layout.vocab_size, cfg.d_model) if cfg.rosa else None

    @property
    def eos_target(self) -> int:
        return self.cfg.layout.eos

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        predicted: torch.Tensor | None = None,
        area: torch.Tensor | None = None,
        condition_mean: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self.emb(idx)
        if self.rosa_emb is not None:
            # predicted 为 ROSA 给出的下一 token 预测；训练时由数据集预先算好并缓存
            x = x + self.rosa_emb(rosa_batch(idx) if predicted is None else predicted)
        recompute = self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled()
        for block in self.blocks:
            if recompute:
                x = _checkpoint(block, x, idx, use_reentrant=False)
            else:
                x = block(x, idx)
        logits = self.out(torch.nn.functional.silu(self.head(self.ln_out(x))))
        if targets is None:
            return logits

        # 逐 token 的交叉熵按 token 分块累加。整批一次算完好比把全部位置抬到
        # float32：一万六千个 token 配八千个类别就要五百多兆，显存峰值集中在这里
        rows = logits.reshape(-1, logits.shape[-1])
        flat_targets = targets.reshape(-1)
        if loss_mask is not None:
            # 长度码降权：游程编码下一条游程长度很长的游程只占两个 token，
            # 却覆盖几十个像素，不降权时模型会倾向用少数大游程铺满整行，
            # 输出退化为大块单色。真实数据的单色行只占百分之一上下。
            weights = (loss_mask * self._length_weight(targets)).reshape(-1)
            denom = weights.sum().clamp(min=1)
        else:
            weights = (targets != -100).reshape(-1).to(rows.dtype)
            denom = weights.sum().clamp(min=1)

        loss = rows.new_zeros(())
        for start in range(0, rows.shape[0], LOSS_CHUNK):
            piece = F.cross_entropy(
                rows[start : start + LOSS_CHUNK],
                flat_targets[start : start + LOSS_CHUNK],
                ignore_index=-100,
                reduction="none",
            )
            loss = loss + (piece * weights[start : start + LOSS_CHUNK]).sum()
        loss = loss / denom

        if area is not None and condition_mean is not None and self.cfg.colour_consistency > 0:
            loss = loss + self.cfg.colour_consistency * self._colour_consistency(
                rows, targets.shape, area, condition_mean
            )
        return logits, loss

    def _colour_consistency(
        self,
        rows: torch.Tensor,
        shape: torch.Size,
        area: torch.Tensor,
        condition_mean: torch.Tensor,
    ) -> torch.Tensor:
        """生成块的平均颜色应当等于条件区域的平均颜色。

        逐样本取颜色位置的期望颜色（按模型分布加权），以该颜色覆盖的像素数为权重
        求平均，再与条件区域的平均色求距离。这一步直接约束自由生成时的颜色漂移：
        实测生成块的均值色离条件二十四个色距单位，真实块只离七个。
        """
        batch, length = shape
        weights = area.reshape(-1)
        positions = (weights > 0).nonzero().flatten()
        if positions.numel() == 0:
            return rows.new_zeros(())
        # 只对颜色位置算分布与期望色：覆盖像素数为零的位置不参与结果，
        # 全量算一遍要多开一张 (全部位置 × 颜色数) 的浮点表
        colours = rows[positions][:, : self.colour_rgb.shape[0]]
        probabilities = torch.softmax(colours.float(), dim=-1)
        expected = (probabilities @ self.colour_rgb).to(probabilities.dtype)
        expected = expected * weights[positions].to(expected.dtype).unsqueeze(-1)
        sample = positions // length
        totals = expected.new_zeros((batch, 3)).index_add(0, sample, expected)
        counts = expected.new_zeros((batch, 1)).index_add(
            0, sample, weights[positions].to(expected.dtype).unsqueeze(-1)
        )
        mean = totals / counts.clamp(min=1.0)
        return (mean - condition_mean.to(mean.dtype)).norm(dim=-1).mean()

    def _length_weight(self, targets: torch.Tensor) -> torch.Tensor:
        """长度码的损失权重，其余 token 为一。

        长度码落在 ``[n_color, n_color + max_run)``。权重越小，模型越不能靠
        单条长游程取巧，必须把行拆成更多段才能拟合细节。
        补齐位置的目标是 −100，不落在长度码区间，权重保持为一，
        由调用方乘上的 ``loss_mask`` 负责屏蔽。
        """
        layout = self.cfg.layout
        is_length = (targets >= layout.n_color) & (targets < layout.row_end)
        return torch.where(is_length, self.cfg.length_weight, 1.0)

    def init_state(self, batch: int, device, dtype) -> list[dict]:
        return [block.init_state(batch, device, dtype) for block in self.blocks]

    def step(self, tokens: torch.Tensor, states: list[dict], rosa_out: torch.Tensor | None = None) -> torch.Tensor:
        """单 token 前向。tokens 形状 (B, 1)，返回 (B, 1, vocab) 的 logits。"""
        x = self.emb(tokens)
        if self.rosa_emb is not None:
            if rosa_out is None:
                rosa_out = rosa_batch(tokens)
            x = x + self.rosa_emb(rosa_out)
        for block, state in zip(self.blocks, states):
            x = block.step(x, tokens, state)
        return self.out(F.silu(self.head(self.ln_out(x))))

    @torch.no_grad()
    def generate_batch(
        self,
        prefix: torch.Tensor,
        n_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
        generator: torch.Generator | None = None,
        stop_tokens: set[int] | None = None,
        allowed_tokens: torch.Tensor | None = None,
        min_tokens: dict[int, int] | None = None,
        sample_rows: int = 32,
        token_filter=None,
    ) -> list[list[int]]:
        """按批做增量采样，每个样本在遇到停止符后停止记录，返回各自的 token 序列。

        allowed_tokens 是词表长度的布尔掩码，用于纯图像段采样时屏蔽文本与结构标记。
        token_filter 是 (已生成序列, 步数) 到 (批, 词表) 掩码的函数，用于按格式逐步
        收紧可选范围；两者可同时给出，掩码取交。
        状态只前进一次，逐 token 的代价与已有长度无关；同批样本共享前缀长度。

        采样在概率最高的 ``sample_rows`` 个候选上做：每次抽样都要把概率传到 CPU，
        逐词表传一次是单步开销的大头，截断到几十个候选后 softmax 与多项式抽样
        都便宜一个量级。调用方用 ``top_k`` 控制这个截断宽度。
        """
        stop = set(stop_tokens) if stop_tokens is not None else {self.eos_target}
        self.eval()
        device = prefix.device
        batch, prefix_len = prefix.shape
        states = self.init_state(batch, device, self.head.weight.dtype)

        rosa = ROSAState() if self.rosa_emb is not None else None
        codes: list[list[int]] = [[] for _ in range(batch)]
        finished = [False] * batch

        def advance(column: torch.Tensor, hint: torch.Tensor | None) -> torch.Tensor:
            return self.step(column, states, hint)

        rosa_hints = [rosa.push(int(token)) for token in prefix[:, 0].tolist()] if rosa else None
        hint = torch.tensor(rosa_hints, dtype=torch.long, device=device).unsqueeze(1) if rosa else None
        logits = None
        for position in range(prefix_len):
            column = prefix[:, position : position + 1]
            logits = advance(column, hint)
            if rosa is not None and position + 1 < prefix_len:
                values = [rosa.push(int(token)) for token in prefix[:, position + 1].tolist()]
                hint = torch.tensor(values, dtype=torch.long, device=device).unsqueeze(1)

        for step in range(n_tokens):
            scores = logits[:, -1].float()
            if allowed_tokens is not None:
                scores = scores.masked_fill(~allowed_tokens, float("-inf"))
            if token_filter is not None:
                scores = scores.masked_fill(~token_filter(codes, step), float("-inf"))
            if min_tokens:
                for token, minimum in min_tokens.items():
                    active = torch.tensor([len(codes[row]) < minimum for row in range(batch)], device=device)
                    if not bool(active.any()):
                        continue
                    scores[active, token] = float("-inf")
            scores = scores / max(temperature, 1e-5)
            # 训练早期可能出现 nan 分数，直接送进 softmax 会得到全 nan 的概率，
            # 采样端随即崩溃。含 nan 的行整体置为均匀分布，让预览继续完成。
            # 被掩码屏蔽的 token 是负无穷，属于正常值，不能当成坏值处理
            bad_rows = torch.isnan(scores).any(dim=-1)
            if bool(bad_rows.any()):
                scores = torch.where(
                    bad_rows.unsqueeze(-1), torch.zeros_like(scores), scores
                )
            rows = min(sample_rows, scores.shape[-1])
            values, indices = torch.topk(scores, rows, dim=-1)
            probs = F.softmax(values, dim=-1)
            probs = torch.where(torch.isnan(probs), torch.full_like(probs, 1.0 / rows), probs)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            picked = torch.multinomial(probs.cpu(), num_samples=1, generator=generator).to(device)
            nxt = indices.gather(1, picked)
            for row, token in enumerate(nxt[:, 0].tolist()):
                if finished[row]:
                    continue
                # 停止符记入序列，调用方据此判断样本是否正常收尾
                codes[row].append(token)
                if token in stop:
                    finished[row] = True
            if all(finished):
                break
            hint = None
            if rosa is not None:
                values = [rosa.push(int(token)) for token in nxt[:, 0].tolist()]
                hint = torch.tensor(values, dtype=torch.long, device=device).unsqueeze(1)
            logits = advance(nxt, hint)

        return codes

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
