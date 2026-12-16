"""主干与模型的形状、因果性与增量推理测试。"""

from __future__ import annotations

import pytest
import torch

from pixel.rwkv8 import ModelConfig, PixelLM
from pixel.tokens import TokenLayout


def _layout() -> TokenLayout:
    return TokenLayout(n_color=32, n_tag=16, max_run=64)


def _model(
    rosa: bool = False, grad_checkpoint: bool = False, colour_consistency: float = 0.0
) -> PixelLM:
    cfg = ModelConfig(
        layout=_layout(),
        d_model=32,
        n_layer=2,
        n_head=2,
        ffn_ratio=2.0,
        deepembed=True,
        head_dim=64,
        chunk=8,
        grad_checkpoint=grad_checkpoint,
        rosa=rosa,
        colour_consistency=colour_consistency,
    )
    torch.manual_seed(0)
    return PixelLM(cfg)


def test_forward_shapes_and_loss() -> None:
    model = _model()
    layout = _layout()
    tokens = torch.randint(0, layout.vocab_size, (3, 17))
    targets = torch.randint(0, layout.vocab_size, (3, 17))
    mask = torch.ones(3, 17)
    logits, loss = model(tokens, targets, mask)
    assert logits.shape == (3, 17, layout.vocab_size)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_padding_is_ignored_in_loss() -> None:
    """补齐位置的 targets 为 −100，补多少都不应改变损失。"""
    model = _model()
    model.eval()
    layout = _layout()
    tokens = torch.randint(0, layout.vocab_size, (2, 12))
    targets = torch.randint(0, layout.vocab_size, (2, 12))
    with torch.no_grad():
        # 两侧都用掩码，避免把「有无掩码」的差异算成补齐的差异
        _, base = model(tokens, targets, torch.ones(2, 12))

        padded_tokens = torch.cat([tokens, torch.full((2, 5), layout.pad)], dim=1)
        padded_targets = torch.cat([targets, torch.full((2, 5), -100)], dim=1)
        padded_mask = torch.cat([torch.ones(2, 12), torch.zeros(2, 5)], dim=1)
        _, padded = model(padded_tokens, padded_targets, padded_mask)
    assert torch.allclose(base, padded, atol=1e-6)


def test_length_tokens_are_downweighted() -> None:
    """长度码在损失里的权重低于其他 token。

    游程编码下一条长游程只占两个 token 却覆盖整行，不降权时模型会偏好大游程，
    输出退化为大块单色。
    """
    layout = _layout()
    cfg = ModelConfig(
        layout=layout,
        d_model=32,
        n_layer=1,
        n_head=2,
        ffn_ratio=2.0,
        head_dim=64,
        chunk=8,
        grad_checkpoint=False,
        length_weight=0.25,
    )
    model = PixelLM(cfg)
    length_token = layout.n_color + 10
    colour_token = 5
    targets = torch.tensor([[colour_token, length_token, colour_token, length_token]])
    weights = model._length_weight(targets)
    assert weights[0, 0] == 1.0
    assert weights[0, 1] == pytest.approx(0.25)
    assert weights[0, 2] == 1.0
    assert weights[0, 3] == pytest.approx(0.25)


def test_row_end_is_not_downweighted() -> None:
    """行尾不是长度码，权重保持为一。"""
    layout = _layout()
    cfg = ModelConfig(
        layout=layout, d_model=32, n_layer=1, n_head=2, ffn_ratio=2.0,
        head_dim=64, chunk=8, grad_checkpoint=False, length_weight=0.25,
    )
    model = PixelLM(cfg)
    targets = torch.tensor([[layout.row_end, layout.img_end, layout.eos]])
    weights = model._length_weight(targets)
    assert torch.all(weights == 1.0)


def test_downweighting_changes_loss() -> None:
    """长游程占多数的序列，降权后损失与不降权不同。"""
    layout = _layout()
    common = dict(
        layout=layout, d_model=32, n_layer=1, n_head=2, ffn_ratio=2.0,
        head_dim=64, chunk=8, grad_checkpoint=False,
    )
    torch.manual_seed(0)
    plain = PixelLM(ModelConfig(length_weight=1.0, **common))
    weighted = PixelLM(ModelConfig(length_weight=0.05, **common))
    weighted.load_state_dict(plain.state_dict())

    tokens = torch.randint(0, layout.vocab_size, (1, 10))
    # 目标以长度码为主
    targets = torch.full((1, 10), layout.n_color + 20)
    mask = torch.ones(1, 10)
    with torch.no_grad():
        _, without = plain(tokens, targets, mask)
        _, with_weight = weighted(tokens, targets, mask)
    assert not torch.allclose(without, with_weight, atol=1e-4)


def test_causality_prefix_does_not_change() -> None:
    """改变序列尾部不应影响前面位置的输出。"""
    model = _model()
    model.eval()
    layout = _layout()
    tokens = torch.randint(0, layout.vocab_size, (1, 24))
    altered = tokens.clone()
    altered[0, 16:] = torch.randint(0, layout.vocab_size, (8,))
    with torch.no_grad():
        left = model(tokens)
        right = model(altered)
    assert torch.allclose(left[:, :16], right[:, :16], atol=1e-5), "前缀位置的输出被后续 token 影响"


def test_incremental_matches_full_forward() -> None:
    model = _model()
    model.eval()
    layout = _layout()
    tokens = torch.randint(0, layout.vocab_size, (2, 20))
    with torch.no_grad():
        full = model(tokens)
        states = model.init_state(2, tokens.device, model.head.weight.dtype)
        steps = []
        for position in range(tokens.shape[1]):
            steps.append(model.step(tokens[:, position : position + 1], states))
        incremental = torch.cat(steps, dim=1)
    assert torch.allclose(full, incremental, atol=1e-4), (
        f"增量推理与整段前向的最大偏差 {(full - incremental).abs().max():.2e}"
    )


def test_incremental_with_rosa() -> None:
    model = _model(rosa=True)
    model.eval()
    layout = _layout()
    tokens = torch.randint(0, layout.vocab_size, (2, 16))
    with torch.no_grad():
        full = model(tokens)
        states = model.init_state(2, tokens.device, model.head.weight.dtype)
        steps = []
        for position in range(tokens.shape[1]):
            steps.append(model.step(tokens[:, position : position + 1], states))
        incremental = torch.cat(steps, dim=1)
    assert torch.allclose(full, incremental, atol=1e-4)


def test_rosa_embedding_starts_as_noop() -> None:
    """嵌入表零初始化，带 ROSA 与不带 ROSA 的初始输出应一致。"""
    plain = _model(rosa=False)
    with_rosa = _model(rosa=True)
    with_rosa.load_state_dict(plain.state_dict(), strict=False)
    layout = _layout()
    tokens = torch.randint(0, layout.vocab_size, (1, 12))
    plain.eval()
    with_rosa.eval()
    with torch.no_grad():
        assert torch.allclose(plain(tokens), with_rosa(tokens), atol=1e-6)


def test_parameter_count_grows_with_deepembed() -> None:
    layout = _layout()
    small = PixelLM(
        ModelConfig(layout=layout, d_model=32, n_layer=1, n_head=2, ffn_ratio=2.0, deepembed=False, head_dim=32)
    )
    large = PixelLM(
        ModelConfig(layout=layout, d_model=32, n_layer=1, n_head=2, ffn_ratio=2.0, deepembed=True, head_dim=32)
    )
    difference = large.parameter_count() - small.parameter_count()
    assert difference == layout.vocab_size * 32, "DeepEmbed 应恰好贡献 vocab_size × d_model 个参数"


def test_generate_batch_respects_allowed_tokens() -> None:
    model = _model()
    layout = _layout()
    start, stop = layout.image_slice
    mask = torch.zeros(layout.vocab_size, dtype=torch.bool)
    mask[start:stop] = True
    prefix = torch.tensor([[layout.bos, layout.sep, layout.img_start]])
    sequences = model.generate_batch(
        prefix,
        n_tokens=8,
        temperature=1.0,
        allowed_tokens=mask,
        stop_tokens={layout.img_end},
        generator=torch.Generator().manual_seed(0),
    )
    assert len(sequences) == 1
    for token in sequences[0]:
        assert start <= token < stop, f"生成了掩码之外的 token {token}"


def test_generate_batch_records_stop_token() -> None:
    """停止符记入返回序列，调用方据此判断样本是否正常收尾。"""
    model = _model()
    layout = _layout()
    mask = torch.zeros(layout.vocab_size, dtype=torch.bool)
    mask[layout.img_end] = True
    prefix = torch.tensor([[layout.bos, layout.sep, layout.img_start]])
    sequences = model.generate_batch(
        prefix,
        n_tokens=6,
        allowed_tokens=mask,
        stop_tokens={layout.img_end},
        generator=torch.Generator().manual_seed(3),
    )
    assert sequences[0] == [layout.img_end]


def test_generate_batch_truncates_without_stop_token() -> None:
    model = _model()
    layout = _layout()
    start, stop = layout.image_slice
    mask = torch.zeros(layout.vocab_size, dtype=torch.bool)
    mask[start:stop] = True
    mask[layout.img_end] = False
    prefix = torch.tensor([[layout.bos, layout.sep, layout.img_start]])
    sequences = model.generate_batch(
        prefix,
        n_tokens=5,
        allowed_tokens=mask,
        stop_tokens={layout.img_end},
        generator=torch.Generator().manual_seed(0),
    )
    # 未命中停止符时只返回截断的序列，不会凭空补上停止符
    assert len(sequences[0]) == 5
    assert layout.img_end not in sequences[0]


def test_generate_batch_survives_nonfinite_logits() -> None:
    """输出头给出非有限分数时，采样要能继续完成而不是崩溃。

    训练早期偶发非有限值，预览阶段若直接把它们送进 softmax 会得到全 NaN 的概率，
    采样端随即报「概率张量含 nan」并终止整个训练进程。
    """
    model = _model()
    layout = _layout()
    start, stop = layout.image_slice
    mask = torch.zeros(layout.vocab_size, dtype=torch.bool)
    mask[start:stop] = True
    prefix = torch.tensor([[layout.bos, layout.sep, layout.img_start]])

    original = model.out.forward

    def broken(*args, **kwargs):
        logits = original(*args, **kwargs)
        return torch.full_like(logits, float("nan"))

    model.out.forward = broken
    sequences = model.generate_batch(
        prefix,
        n_tokens=6,
        temperature=1.0,
        allowed_tokens=mask,
        stop_tokens={layout.img_end},
        generator=torch.Generator().manual_seed(0),
    )
    assert len(sequences) == 1
    for token in sequences[0]:
        assert start <= token < stop


@pytest.mark.parametrize("n_layer", [1, 2])
def test_grad_checkpoint_matches_plain(n_layer: int) -> None:
    layout = _layout()
    tokens = torch.randint(0, layout.vocab_size, (2, 9))
    targets = torch.randint(0, layout.vocab_size, (2, 9))

    def build(checkpoint: bool) -> PixelLM:
        torch.manual_seed(11)
        return PixelLM(
            ModelConfig(
                layout=layout,
                d_model=32,
                n_layer=n_layer,
                n_head=2,
                ffn_ratio=2.0,
                head_dim=32,
                chunk=4,
                grad_checkpoint=checkpoint,
            )
        )

    plain, checked = build(False), build(True)
    checked.load_state_dict(plain.state_dict())
    plain.train()
    checked.train()
    _, loss_plain = plain(tokens, targets)
    loss_plain.backward()
    _, loss_checked = checked(tokens, targets)
    loss_checked.backward()

    assert torch.allclose(loss_plain, loss_checked, atol=1e-6)
    for (name, a), (_, b) in zip(plain.named_parameters(), checked.named_parameters()):
        assert torch.allclose(a.grad, b.grad, atol=1e-6), f"{name} 的梯度在梯度检查点下不一致"



def test_chunked_loss_matches_whole_batch() -> None:
    """按 token 分块累加的损失与整批计算一致。

    分块只是为了压平显存峰值，数学上必须与整批一致。
    """
    import torch.nn.functional as F

    from pixel.rwkv8.model import LOSS_CHUNK

    layout = _layout()
    model = _model(layout)
    torch.manual_seed(1)
    # 样本数要超过单块长度，才能覆盖到分块累加
    index = torch.randint(0, layout.n_color, (2, 3000))
    targets = torch.randint(1, layout.n_color, (2, 3000))
    mask = torch.ones((2, 3000))
    mask[:, :10] = 0
    targets[:, :10] = -100

    logits, chunked = model(index, targets, mask)

    rows = logits.reshape(-1, logits.shape[-1])
    flat = targets.reshape(-1)
    weights = mask.reshape(-1)
    piece = F.cross_entropy(rows, flat, ignore_index=-100, reduction="none")
    reference = (piece * weights).sum() / weights.sum().clamp(min=1)

    assert torch.isclose(chunked, reference, atol=1e-5)
    assert LOSS_CHUNK < index.numel()


def test_colour_consistency_adds_loss() -> None:
    """均值色一致性项会改变总损失，且随条件目标偏离而增大。"""
    layout = _layout()
    model = _model(colour_consistency=1.0)
    torch.manual_seed(0)
    index = torch.randint(0, layout.n_color, (2, 24))
    targets = torch.randint(1, layout.n_color, (2, 24))
    mask = torch.ones((2, 24))
    area = torch.zeros((2, 24))
    area[:, 2::2] = 4.0

    model.colour_rgb[1] = torch.tensor([255.0, 0.0, 0.0])
    model.colour_rgb[2] = torch.tensor([0.0, 0.0, 255.0])

    near = torch.zeros((2, 3))
    far = torch.full((2, 3), 255.0)
    _, base = model(index, targets, mask)
    _, close = model(index, targets, mask, None, area, near)
    _, distant = model(index, targets, mask, None, area, far)

    assert not torch.isclose(base, close, atol=1e-6)
    # 条件目标偏离生成期望越多，这一项越大
    assert float(distant) > float(close)


def test_colour_consistency_disabled_by_default() -> None:
    """权重为零时这一项完全不参与计算。"""
    layout = _layout()
    model = _model(layout)
    torch.manual_seed(1)
    index = torch.randint(0, layout.n_color, (2, 16))
    targets = torch.randint(1, layout.n_color, (2, 16))
    mask = torch.ones((2, 16))
    area = torch.zeros((2, 16))
    _, plain = model(index, targets, mask)
    _, same = model(index, targets, mask, None, area, torch.zeros((2, 3)))
    assert torch.isclose(plain, same)
