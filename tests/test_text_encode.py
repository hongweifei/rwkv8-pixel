"""描述切词的测试：词表里的多词条目必须能被命中。"""

from __future__ import annotations

import pytest

from pixel.sampling import encode_prompt

VOCAB = ["1girl", "long hair", "looking at viewer", "smile", "sky", "blue eyes", "hat"]


def test_multi_word_entry_is_matched() -> None:
    """``long hair`` 是词表里的一条，不能被拆成两个单字。"""
    assert encode_prompt("long hair", VOCAB, 16) == [1]


def test_underscore_form_is_matched() -> None:
    """Danbooru 的写法用下划线连接，等价于空格。"""
    assert encode_prompt("long_hair", VOCAB, 16) == [1]


def test_longest_match_wins() -> None:
    """``blue eyes`` 优于把 blue 与 eyes 分别处理。"""
    assert encode_prompt("blue eyes", VOCAB, 16) == [5]


def test_mixed_prompt_keeps_every_known_entry() -> None:
    prompt = "1girl, long hair, looking at viewer, smile"
    assert encode_prompt(prompt, VOCAB, 16) == [0, 1, 2, 3]


def test_unknown_words_are_skipped() -> None:
    assert encode_prompt("dragon, smile, castle", VOCAB, 16) == [3]


def test_result_respects_max_tags() -> None:
    prompt = "1girl, long hair, looking at viewer, smile, sky, hat"
    assert len(encode_prompt(prompt, VOCAB, 3)) == 3


def test_prompt_without_known_words_is_rejected() -> None:
    with pytest.raises(SystemExit, match="词表"):
        encode_prompt("dragon, castle", VOCAB, 16)
