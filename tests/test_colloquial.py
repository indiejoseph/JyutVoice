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


@pytest.mark.parametrize("words, expected", [
    (["佢", "成日", "同", "人", "爭"], "zaang1"),  # the verb "compete / quarrel" on its own: HKCanCor 33 of 33 zaang1
    (["爭", "錢"], "zaang1"),
    (["爭", "咗", "佢", "錢"], "zaang1"),  # "owe"
    (["佢", "成日", "同", "人爭"], "zaang1"),  # how the segmenter really cuts it
    (["爭緊", "玩具"], "zaang1"),
    (["爭咗", "佢", "錢"], "zaang1"),
    (["爭唔多"], "zaang1"),  # "nearly"
    (["唔", "爭在"], "zaang1"),
])
def test_zaang1_for_the_spoken_word(words, expected):
    """爭 said on its own (and in 爭唔多 / 爭在) is zaang1; ToJyutping gives the literary zang1."""
    out = [j for w, js in zip(words, corrected(words)) for c, j in zip(w, js) if c == "爭"]
    assert out == [expected]


@pytest.mark.parametrize("word", ["爭取", "競爭", "戰爭", "爭議", "競爭力", "爭取唔到", "市場競爭"])
def test_literary_words_keep_zang1(word):
    out = corrected([word])
    assert [j for c, j in zip(word, out[0]) if c == "爭"] == ["zang1"]


def test_the_switch_turns_the_correction_off_with_the_others(monkeypatch):
    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", False)
    from jyutvoice.text.cantonese import g2p as yue

    off = yue.g2p("二零 二六年", padding=False)
    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", True)
    on = yue.g2p("二零 二六年", padding=False)
    assert off != on  # the tone of the 六 syllable differs (1 versus 6)


def _gam(words, index=0):
    """The reading of the character at `index` of the clause after the colloquial pass (and the text it is in)."""
    flat = [j for js in corrected(words) for j in js]
    return flat[index]


@pytest.mark.parametrize("words", [
    ["咁", "我哋", "仲", "可以", "返", "屋企", "嗎"],  # the sentence the maintainer heard wrong (listen_p1 item 33)
    ["咁", "你", "點", "知"],
    ["咁", "佢哋", "唯有", "企", "喺", "過道"],
    ["咁", "點", "好", "呢"],
    ["咁", "就", "好", "喇"],
    ["咁", "仲", "有", "冇", "得", "救"],
    ["咁", "係", "咪", "好"],
    ["咁", "呢個", "問題", "點算"],
    ["咁", "嗰度", "呢"],
])
def test_clause_initial_connective_gam_is_gam2(words):
    """咁 at the start of a clause before a pronoun or discourse word is "then / in that case" (噉), gam2; ToJyutping gives the degree word's gam3."""
    if tojyutping(["咁"])[0][0] != "gam3":
        pytest.skip("this ToJyutping already reads 咁 as gam2")
    assert _gam(words) == "gam2"


@pytest.mark.parametrize("words", [
    ["咁", "大"],
    ["咁", "多", "人"],
    ["咁", "啱", "見到", "你"],
    ["咁", "耐", "冇", "見"],
    ["咁", "好", "味"],
    ["咁", "唔", "捨得", "自己", "走"],  # 咁唔捨得 is the degree word: zjg has it as gam3
    ["咁", "難聽", "嘅"],
])
def test_clause_initial_degree_gam_stays_gam3(words):
    assert _gam(words) == "gam3"


@pytest.mark.parametrize("words", [
    ["你", "咁", "做", "都", "得"],  # in the middle of a clause: unchanged (the manner / degree readings need more than the neighbours)
    ["佢", "咁", "就", "走"],
    ["好", "咁", "我哋", "走"],
])
def test_gam_inside_a_clause_is_not_touched_by_the_connective_rule(words):
    flat = [j for js in corrected(words) for j in js]
    raw = [j for js in tojyutping(words) for j in js]
    assert [f for f, w in zip(flat, "".join(words)) if w == "咁"] == [r for r, w in zip(raw, "".join(words)) if w == "咁"]


@pytest.mark.parametrize("reading", ["gam1", "gam2", "gam6"])
def test_the_connective_rule_fires_only_on_the_reading_it_corrects(reading):
    assert colloquial.apply(["咁", "我"], [[reading], ["ngo5"]]) == [[reading], ["ngo5"]]


def test_the_connective_gam_reaches_the_g2p_tones_and_the_switch_turns_it_off(monkeypatch):
    from jyutvoice.text.cantonese import g2p as yue

    def first_tone():
        phones, tones = yue.g2p("咁 我哋 仲 可以 返 屋企 嗎", padding=False)[:2]
        assert phones[:3] == ["g", "a", "m"]
        return tones[0]

    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", False)
    off = first_tone()
    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", True)
    on = first_tone()
    assert (off, on) == (3, 2)


# 行長 (bank president): ToJyutping has no entry for the word and reads its two characters apart (haang4 coeng4, "walk" + "long"); it is hong4 zoeng2.
@pytest.mark.parametrize("word, expected", [("行長", ["hong4", "zoeng2"]), ("行長們", ["hong4", "zoeng2", "mun4"])])
def test_bank_president_is_hong4_zoeng2(word, expected):
    assert corrected([word]) == [expected]


def test_bank_president_in_the_sentence_the_front_end_hands_over():
    """銀行行長宣布 reaches the g2p as the words 銀行 行長 宣布; 銀行 is already right (ngan4 hong4)."""
    out = corrected(["銀行", "行長", "宣布"])
    assert [j for w in out for j in w] == ["ngan4", "hong4", "hong4", "zoeng2", "syun1", "bou3"]


def test_bank_president_reaches_the_g2p_phones_and_the_switch_turns_it_off(monkeypatch):
    from jyutvoice.text.cantonese import g2p as yue

    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", False)
    off = yue.g2p("銀行 行長 宣布", padding=False)
    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", True)
    on = yue.g2p("銀行 行長 宣布", padding=False)
    assert off != on
    phones, tones = on[:2]
    assert phones == ["ng", "a", "n", "h", "o", "ng", "h", "o", "ng", "z", "oe", "ng", "s", "yu", "n", "b", "o", "u"]
    assert tones == [4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 2, 1, 1, 1, 3, 3, 3]  # hong4 | hong4 zoeng2: 行 tone 4, 長 tone 2
    assert off[0][6:12] != on[0][6:12]


@pytest.mark.parametrize("word", ["行", "長", "行人", "行業", "校長", "市長", "行動"])
def test_other_words_with_these_characters_keep_their_readings(word):
    raw = tojyutping([word])
    assert corrected([word]) == raw
