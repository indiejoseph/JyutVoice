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


# 長: zoeng2 = head / elder / to grow, coeng4 = long. ToJyutping reads a title it has no entry for (廠長, 組長 ...) and words such as 長兄 / 長高 / 長得 with
# coeng4, and when pydips cuts a lone 長 off its neighbour (佢係長女 -> 長 | 女, 小朋友長高咗 -> 長 | 高咗) the neighbour is invisible to it.
def flat_readings(words):
    return [j for w in corrected(words) for j in w]


@pytest.mark.parametrize("word, expected", [
    ("廠長", ["cong2", "zoeng2"]), ("艦長", ["laam6", "zoeng2"]), ("組長", ["zou2", "zoeng2"]), ("館長", ["gun2", "zoeng2"]),
    ("區長", ["keoi1", "zoeng2"]), ("縣長", ["jyun6", "zoeng2"]), ("室長", ["sat1", "zoeng2"]), ("團長", ["tyun4", "zoeng2"]),
    ("營長", ["jing4", "zoeng2"]), ("連長", ["lin4", "zoeng2"]), ("軍長", ["gwan1", "zoeng2"]), ("鎮長", ["zan3", "zoeng2"]),
    ("鄉長", ["hoeng1", "zoeng2"]), ("庭長", ["ting4", "zoeng2"]), ("台長", ["toi4", "zoeng2"]), ("艇長", ["teng5", "zoeng2"]),
    ("族長", ["zuk6", "zoeng2"]), ("園長", ["jyun4", "zoeng2"]), ("副組長", ["fu3", "zou2", "zoeng2"]), ("組長們", ["zou2", "zoeng2", "mun4"]),
])
def test_a_title_ending_in_chief_is_zoeng2(word, expected):
    assert flat_readings([word]) == expected


def test_farm_head_is_coeng4_zoeng2():
    assert flat_readings(["場長"]) == ["coeng4", "zoeng2"]


@pytest.mark.parametrize("word, expected", [
    ("長兄", ["zoeng2", "hing1"]), ("長高", ["zoeng2", "gou1"]), ("長得", ["zoeng2", "dak1"]), ("長滿", ["zoeng2", "mun5"]),
])
def test_words_ToJyutping_reads_with_coeng4_but_are_zoeng2(word, expected):
    assert flat_readings([word]) == expected


@pytest.mark.parametrize("words, nth", [
    (["佢", "係", "長", "女"], 2), (["長", "官"], 0), (["我哋", "嘅", "長", "老"], 3), (["長", "子"], 0), (["長", "孫"], 0), (["長", "輩"], 0),
    (["長", "者"], 0), (["長", "幼", "有", "序"], 0), (["長", "進"], 0), (["小朋友", "長", "高咗"], 3), (["小朋友", "長", "大"], 3), (["長", "出", "嚟"], 0),
    (["長", "滿", "青苔"], 0), (["長", "兄"], 0),
])
def test_a_lone_chief_or_grow_character_before_these_is_zoeng2(words, nth):
    """`nth` = the index of the 長 among the characters. The character the segmenter cut off: the next word's first character decides (`^長[官子老女孫輩者幼進高大出滿兄]`)."""
    assert flat_readings(words)[nth] == "zoeng2"


@pytest.mark.parametrize("word, expected", [
    ("長短", ["coeng4", "dyun2"]), ("長洲", ["coeng4", "zau1"]), ("長途", ["coeng4", "tou4"]), ("長期", ["coeng4", "kei4"]), ("長遠", ["coeng4", "jyun5"]),
    ("長城", ["coeng4", "sing4"]), ("長沙", ["coeng4", "saa1"]), ("長江", ["coeng4", "gong1"]), ("長髮", ["coeng4", "faat3"]), ("長壽", ["coeng4", "sau6"]),
    ("長處", ["coeng4", "cyu3"]), ("長度", ["coeng4", "dou6"]), ("長凳", ["coeng4", "dang3"]),
    ("擅長", ["sin6", "coeng4"]), ("特長", ["dak6", "coeng4"]), ("專長", ["zyun1", "coeng4"]), ("漫長", ["maan6", "coeng4"]), ("悠長", ["jau4", "coeng4"]),
    ("加長", ["gaa1", "coeng4"]), ("延長", ["jin4", "coeng4"]), ("身長", ["san1", "coeng4"]), ("最長", ["zeoi3", "coeng4"]), ("好長", ["hou2", "coeng4"]),
])
def test_long_words_keep_coeng4(word, expected):
    assert flat_readings([word]) == expected


@pytest.mark.parametrize("words", [["長", "短"], ["長", "洲"], ["長", "途", "車"], ["佢條", "頭髮", "好", "長"], ["又", "長", "又", "大"], ["長", "期"], ["市場", "長", "期"]])
def test_a_lone_long_character_before_a_long_word_or_at_the_end_stays_coeng4(words):
    assert "coeng4" in flat_readings(words) and "zoeng2" not in flat_readings(words)


@pytest.mark.parametrize("word", ["校長", "市長", "局長", "署長", "部長", "院長", "董事長", "機長", "船長", "站長", "班長", "科長", "村長", "省長", "州長", "會長", "成長", "增長"])
def test_titles_ToJyutping_already_reads_right_keep_zoeng2(word):
    assert flat_readings([word])[-1] == "zoeng2" and corrected([word]) == tojyutping([word])


def test_the_chief_rule_never_looks_across_the_end_of_the_word():
    """校長 | 官邸 and 市場 | 長期 are words of their own: the 長 of 長期 does not become a chief because 場 stands before it."""
    assert flat_readings(["校長", "官邸"])[:2] == ["haau6", "zoeng2"]
    assert flat_readings(["市場", "長期"])[2:] == ["coeng4", "kei4"]


@pytest.mark.parametrize("reading", ["zoeng2", "zoeng6", "coeng4x"])
def test_the_chief_rule_fires_only_on_the_reading_it_corrects(reading):
    out = colloquial.apply(["廠長"], [["cong2", reading]])
    assert out == [["cong2", reading]]


def test_chief_reaches_the_g2p_tone_and_the_switch_turns_it_off(monkeypatch):
    from jyutvoice.text.cantonese import g2p as yue

    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", False)
    off = yue.g2p("佢 係 長 女", padding=False)
    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", True)
    on = yue.g2p("佢 係 長 女", padding=False)
    assert off != on and off[1][5:9] != on[1][5:9]
