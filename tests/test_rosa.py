"""ROSA 在线后缀自动机的定义级对照测试。"""

from __future__ import annotations

import itertools

import pytest

from pixel.rwkv8.rosa import ROSAState, rosa_sequence


def brute_force(tokens: list[int]) -> list[int]:
    """按定义直接枚举：取最长且在更早位置出现过的后缀，输出其后继 token。

    长度从长到短试，命中即停；同一长度下取后继位置最靠后的那次出现。
    """
    n = len(tokens)
    outputs = []
    for i in range(n):
        value = -1
        for length in range(i, 0, -1):
            suffix = tokens[i - length + 1 : i + 1]
            followers = [
                start + length
                for start in range(0, i - length + 1)
                if tokens[start : start + length] == suffix
            ]
            if followers:
                value = tokens[max(followers)]
                break
        outputs.append(value)
    return outputs


def test_first_token_has_no_match() -> None:
    assert rosa_sequence([5]) == [-1]


def test_repeated_pair_predicts_next() -> None:
    # 第二次出现 1,2 之后应预测 3
    result = rosa_sequence([1, 2, 3, 1, 2])
    assert result[4] == 3


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 6])
def test_matches_brute_force_on_binary_sequences(length: int) -> None:
    for tokens in itertools.product([0, 1], repeat=length):
        sequence = list(tokens)
        assert rosa_sequence(sequence) == brute_force(sequence), f"序列 {sequence} 不一致"


def test_matches_brute_force_on_random_sequences() -> None:
    import random

    random.seed(7)
    for _ in range(60):
        length = random.randint(1, 40)
        alphabet = random.randint(2, 5)
        sequence = [random.randrange(alphabet) for _ in range(length)]
        assert rosa_sequence(sequence) == brute_force(sequence), f"序列 {sequence} 不一致"


def test_incremental_state_matches_whole_sequence() -> None:
    sequence = [3, 1, 4, 1, 5, 9, 2, 6, 3, 1, 4, 1, 5]
    state = ROSAState()
    incremental = [state.push(token) for token in sequence]
    assert incremental == rosa_sequence(sequence)


def test_rosa_batch_shapes() -> None:
    import torch

    tokens = torch.tensor([[1, 2, 1, 2, 3], [0, 0, 0, 0, 0]])
    out = torch.tensor(
        [rosa_sequence(tokens[0].tolist()), rosa_sequence(tokens[1].tolist())]
    )
    from pixel.rwkv8.rosa import rosa_batch

    assert torch.equal(rosa_batch(tokens), out)
    assert rosa_batch(tokens).shape == tokens.shape


def test_embed_rosa_masks_missing() -> None:
    import torch

    from pixel.rwkv8.rosa import EmbedROSA

    embed = EmbedROSA(vocab_size=5, d_model=4)
    # 零初始化时输出恒为 0
    hint = torch.tensor([[0, -1, 3]])
    assert torch.count_nonzero(embed(hint)) == 0
    with torch.no_grad():
        embed.emb.weight.fill_(1.0)
    out = embed(hint)
    assert out[0, 0].sum() == 4.0
    # 无匹配的位置保持 0
    assert out[0, 1].sum() == 0.0
    assert out[0, 2].sum() == 4.0
