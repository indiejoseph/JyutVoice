"""Colloquial reading corrections (jyutvoice/text/cantonese/colloquial.py) on top of the real ToJyutping readings.

六 is luk6 (every dictionary gives only luk6), but ToJyutping reads it luk1 inside the words 二六 and 四六, so years such as 二零二六年 (2026年) came out as
ji6 ling4 ji6 luk1 nin4. Needs ToJyutping: skipped without it. Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_colloquial.py`.
"""
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

ToJyutping = pytest.importorskip("ToJyutping")
from jyutvoice.text.cantonese import colloquial


def tojyutping(words):
    return [[j for _, j in ToJyutping.get_jyutping_list(w)] for w in words]


def corrected(words):
    return colloquial.apply(words, tojyutping(words))


@pytest.mark.parametrize("word", ["二六", "四六", "二六年", "四六年", "二零二六年", "一九四六年"])
def test_six_after_two_or_four_is_luk6(word):
    raw = tojyutping([word])
    if "luk1" not in raw[0]:
        pytest.skip("this ToJyutping already reads 六 as luk6 here")
    out = corrected([word])
    assert out == [["luk6" if j == "luk1" else j for j in raw[0]]]
    assert "luk1" not in out[0]


def test_a_year_split_into_words_by_the_text_processor_is_corrected():
    """2026年 reaches the g2p as the words 二零 and 二六年."""
    words = ["二零", "二六年"]
    assert [j for w in corrected(words) for j in w] == ["ji6", "ling4", "ji6", "luk6", "nin4"]


@pytest.mark.parametrize("word", ["六", "六月", "星期六", "十六", "三六", "六二", "陸"])
def test_every_other_six_keeps_the_reading_it_had(word):
    raw = tojyutping([word])
    assert corrected([word]) == raw and "luk6" in raw[0]


@pytest.mark.parametrize("word", ["碌", "碌碌", "六碌"])
def test_other_characters_read_luk1_stay_luk1(word):
    """Only 六 is corrected: 碌 really is luk1."""
    raw = tojyutping([word])
    out = corrected([word])
    assert [j for j, c in zip(out[0], word) if c == "碌"] == ["luk1"] * word.count("碌")
    assert [j for j, c in zip(out[0], word) if c != "碌"] == [j for j, c in zip(raw[0], word) if c != "碌"]


@pytest.mark.parametrize("reading", ["liu1", "luk2", "luk6"])
def test_the_rule_fires_only_on_the_reading_it_corrects(reading):
    """Like every rule here: a 六 that is not luk1 is left as it was."""
    assert colloquial.apply(["六"], [[reading]]) == [[reading]]
    assert colloquial.apply(["二六"], [["ji6", reading]]) == [["ji6", reading]]


def test_the_switch_turns_the_correction_off_with_the_others(monkeypatch):
    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", False)
    from jyutvoice.text.cantonese import g2p as yue

    off = yue.g2p("二零 二六年", padding=False)
    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", True)
    on = yue.g2p("二零 二六年", padding=False)
    assert off != on  # the tone of the 六 syllable differs (1 versus 6)
