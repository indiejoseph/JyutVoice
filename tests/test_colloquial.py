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
    ("所長", ["so2", "zoeng2"]), ("所長們", ["so2", "zoeng2", "mun4"]), ("副所長", ["fu3", "so2", "zoeng2"]),
    ("派出所長", ["paai3", "ceot1", "so2", "zoeng2"]), ("場長們", ["coeng4", "zoeng2", "mun4"]),
    ("農場長", ["nung4", "coeng4", "zoeng2"]), ("艙長", ["cong1", "zoeng2"]), ("倉長", ["cong1", "zoeng2"]),
    ("堂長", ["tong4", "zoeng2"]), ("幫長", ["bong1", "zoeng2"]),
])
def test_a_title_ending_in_chief_is_zoeng2(word, expected):
    assert flat_readings([word]) == expected


@pytest.mark.parametrize("word, expected", [
    ("副行長", ["fu3", "hong4", "zoeng2"]), ("副行長們", ["fu3", "hong4", "zoeng2", "mun4"]),
    ("分行行長", ["fan1", "hong2", "hong4", "zoeng2"]), ("總行行長", ["zung2", "hong2", "hong4", "zoeng2"]),
    ("央行行長", ["joeng1", "hong2", "hong4", "zoeng2"]), ("銀行行長", ["ngan4", "hong4", "hong4", "zoeng2"]),
])
def test_prefixed_bank_president_fixes_only_the_suffix(word, expected):
    """*行長 / *行長們: the suffix 行長 haang4 coeng4 -> hong4 zoeng2; earlier characters (分行's hong2) are left alone."""
    assert flat_readings([word]) == expected


def test_zongzhang_and_long_words_keep_coeng4():
    """總長 is ambiguous (secretary-general vs total length); 長度/長期 never fire the title rule."""
    assert flat_readings(["總長"]) == ["zung2", "coeng4"]
    assert flat_readings(["市場長期"]) == ["si5", "coeng4", "coeng4", "kei4"]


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


@pytest.mark.parametrize("word, expected", [
    ("小瀝源", ["siu2", "lik1", "jyun4"]), ("東平洲", ["dung1", "ping4", "zau1"]), ("汀九", ["ding1", "gau2"]),
    ("汀角", ["ding1", "gok3"]), ("馬頭涌", ["maa5", "tau4", "cung1"]), ("鯉魚門", ["lei5", "jyu4", "mun4"]),
])
def test_hk_place_names_where_ToJyutping_disagrees_with_wiktionary(word, expected):
    """Wiktionary Category:zh:Places_in_Hong_Kong + pycantonese (2026-11-30): ToJyutping's word entry is wrong here."""
    assert flat_readings([word]) == expected


def test_wai_yuen_tong_changed_tone():
    """位元堂: 堂 tong4 -> tong2 by changed tone (user ear 2026-11-30); both dicts give the underlying tong4."""
    assert flat_readings(["位元堂"]) == ["wai6", "jyun4", "tong2"]


def test_goeng1_tong2_for_ginger_candy():
    """薑糖 tong4 -> tong2 (user ear 2026-11-30)."""
    assert flat_readings(["薑糖"]) == ["goeng1", "tong2"]


@pytest.mark.parametrize("word, expected", [
    ("糖水", ["tong4", "seoi2"]), ("落糖", ["lok6", "tong4"]), ("血糖", ["hyut3", "tong4"]),
    ("冰糖", ["bing1", "tong4"]), ("白糖", ["baak6", "tong4"]), ("砂糖", ["saa1", "tong4"]),
    ("紅糖", ["hung4", "tong4"]), ("糖尿病", ["tong4", "niu6", "beng6"]), ("糖廠", ["tong4", "cong2"]),
    ("棉花糖", ["min4", "faa1", "tong2"]), ("喉糖", ["hau4", "tong2"]),
])
def test_other_sugar_words_keep_their_readings(word, expected):
    """糖水 落糖 血糖 冰糖 白糖 砂糖 紅糖 糖尿病 糖廠 keep tong4 (user ear 2026-11-30); 棉花糖/喉糖 ToJyutping already reads tong2."""
    assert flat_readings([word]) == expected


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


def chief_readings(words):
    """The reading of every 長 in these segmented words."""
    return [r for word, readings in zip(words, corrected(words)) for ch, r in zip(word, readings) if ch == "長"]


# The real segmenter often cuts a title in two (艙 | 長, 農場 | 長), so the unit is in the word before. A "long ..." sentence is cut the same way
# (呢條艇 | 長 | 五米): only the end of the clause, or something a person does or is called with, makes it the title.
@pytest.mark.parametrize("words", [
    ["艙", "長"], ["幫", "長"], ["農場", "長"], ["縣", "長"], ["艙", "長們"], ["艙", "長", "，", "唔該"],
    ["艙", "長", "話"], ["艙", "長", "叫", "你"], ["艙", "長", "問", "下"], ["艙", "長", "問咗"], ["艙", "長", "問", "我"], ["艙", "長", "問", "你"], ["艙", "長", "問", "佢"], ["艙", "長", "講"], ["農場", "長", "帶", "我哋"], ["艙", "長", "要求"], ["艙", "長", "會", "處理"],
    ["艙", "長", "想", "走"], ["艙", "長", "請", "假"], ["艙", "長", "俾", "咗"], ["艙", "長", "畀", "咗"], ["艙", "長", "知", "道"], ["艙", "長", "返咗"], ["艙", "長", "嚟", "喇"],
    ["艙", "長", "親自"], ["艙", "長", "受咗", "傷"], ["艙", "長", "落咗", "命令"], ["艙", "長", "喺度"], ["艙", "長", "同", "我"], ["艙", "長", "同", "你"], ["艙", "長", "同", "佢"], ["艙", "長", "呢"], ["艙", "長", "啦"],
    ["艙", "長", "呀"], ["艙", "長", "喇"], ["艙", "長", "嘅", "命令"], ["艙", "長", "今日"], ["幫", "長", "好惡"], ["艙", "長", "好", "好人"], ["艙", "長", "好忙"],
    ["艙", "長", "好嚴"], ["艙", "長", "唔喺度"], ["艙", "長", "唔係度"], ["艙", "長", "唔畀"], ["艙", "長", "唔俾"], ["艙", "長", "唔知"], ["艙", "長", "唔准"], ["艙", "長", "唔肯"],
    ["艙", "長", "唔會"], ["艙", "長", "到咗", "未"], ["艙", "長", "到", "喇"], ["艙", "長", "到未"], ["艙", "長", "到場"], ["艙", "長", "過嚟"], ["艙", "長", "有事"],
    ["艙", "長", "有", "個", "問題"], ["艙", "長", "有冇", "空"], ["艙", "長", "決定"], ["艙", "長", "表示"], ["艙", "長", "指示"], ["艙", "長", "宣布"], ["艙", "長", "先生"], ["艙", "長", "小姐"],
])
def test_a_title_cut_in_two_by_the_segmenter_is_zoeng2(words):
    assert chief_readings(words) == ["zoeng2"]


@pytest.mark.parametrize("words", [
    ["個", "操場", "長", "一百米"], ["呢條", "艇", "長", "五米"], ["個", "台", "長", "兩米"], ["呢", "堂", "長", "一個", "鐘"], ["個", "場", "長", "約", "五十米"],
    ["個", "場", "長", "到", "睇唔到", "尾"], ["呢", "堂", "長", "好多"], ["幫", "長", "頭髮", "嘅", "人"], ["貨倉", "長", "開", "冷氣"],
    ["個", "住所", "長", "時間"], ["個", "場", "長", "同", "闊"], ["個", "場", "長", "問題"], ["條", "路", "長"], ["條", "路", "長", "啦"], ["艙", "長木"],
    ["長", "，", "開", "廠"], ["研究所", "長", "開", "冷氣"],  # no unit before it (the last word of the clause is not "before"); nothing a person does
])
def test_a_long_something_cut_the_same_way_stays_coeng4(words):
    assert chief_readings(words)[0] == "coeng4"


# 所長 is also "what someone is good at" (各有所長, 發揮所長): that stays coeng4. It is the head of an institute at the start of a clause, after the
# institute's name, or after a word that points at a person.
@pytest.mark.parametrize("words", [
    ["各", "有", "所長"], ["發揮所長"], ["一展所長"], ["一無所長"], ["盡己所長"], ["取", "其", "所長"], ["非", "我", "所長"], ["寫程式", "先", "係", "我", "所長"],
    ["各", "有", "不同", "所長"], ["唔同", "所長"], ["相同", "所長"], ["共同", "所長"], ["發揮", "我哋", "所長"], ["我哋", "所長"], ["善用", "同事", "所長"],
    ["根據", "各人", "所長", "分配"], ["補", "其", "所", "短揚", "其", "所長"], ["以", "己所", "長", "教", "人"], ["個", "場所", "長", "開"],
    ["發揮", "我哋", "所長", "幫人"], ["我哋", "發揮", "所長", "幫人"],
])
def test_what_someone_is_good_at_stays_coeng4(words):
    assert set(chief_readings(words)) == {"coeng4"}


@pytest.mark.parametrize("words", [
    ["所長", "返咗", "屋企"], ["所", "長"], ["所", "長", "返咗"], ["我哋", "所長", "好", "好人"], ["你哋", "所長", "呢"], ["佢哋", "所長", "喺度"],
    ["同", "所長", "講聲"], ["叫", "所長", "入嚟"], ["搵", "所長"], ["呢位", "所長"], ["呢個", "所長"], ["前", "所長"], ["新任", "所長"], ["副", "所長"],
    ["佢", "係", "研究所所長"], ["研究所長", "唔", "喺度"], ["我哋嘅", "研究所", "長"], ["事務所", "長", "話"], ["派出所長"], ["交易所長"], ["招待所長"],
    ["衛生所長"], ["看守所長"], ["拘留所長"], ["收容所長"], ["托兒所長"], ["療養所長"], ["懲教所長"], ["診療所長"],
])
def test_the_head_of_an_institute_is_zoeng2(words):
    assert chief_readings(words)[-1] == "zoeng2"


@pytest.mark.parametrize("sentence, expected", [
    ("所長", "zoeng2"), ("艙長", "zoeng2"), ("農場長", "zoeng2"), ("幫長", "zoeng2"), ("你去問下艙長啦", "zoeng2"), ("艙長，唔該俾杯水我。", "zoeng2"),
    ("農場長帶我哋參觀", "zoeng2"), ("幫長好惡", "zoeng2"), ("同幫長講聲", "zoeng2"), ("副所長出席會議", "zoeng2"), ("研究所長唔喺度", "zoeng2"),
    ("大家各有所長。", "coeng4"), ("希望你可以喺度發揮所長", "coeng4"), ("俾佢一展所長", "coeng4"), ("按照個人所長分工", "coeng4"),
    ("呢條艇長五米", "coeng4"), ("個足球場長100米", "coeng4"), ("幫長頭髮嘅人剪髮", "coeng4"), ("公園長椅好舒服", "coeng4"),
])
def test_chief_readings_through_the_real_segmenter(sentence, expected):
    pytest.importorskip("pydips")
    pytest.importorskip("pycantonese")
    from jyutvoice.text.jyutping_output import text_readings
    from jyutvoice.utils.onnx_infer import prepare_text

    tokens = text_readings(prepare_text(sentence, "yue", "pydips", False, jyutping=True))
    assert [t["jyutping"] for t in tokens if t["text"] == "長"] == [expected]


# 太 as "Mrs": ToJyutping reads a surname + 太 taai3 ("too"); said as one word it takes the changed tone taai2 (user, 2026-11-30)
@pytest.mark.parametrize("word", ["陳太", "李太", "查太", "黃太", "王太", "單太", "仇太", "高太", "何太", "歐陽太", "司徒太", "我同陳太"])
def test_a_word_ending_in_surname_tai_reads_tai_taai2(word):
    raw = tojyutping([word])[0]
    assert corrected([word]) == [raw[:-1] + ["taai2"]]


@pytest.mark.parametrize("word", ["太", "太太", "黃太太", "陳老太", "老太", "師太", "闊太", "阿太", "肥太", "猶太", "亞太", "以太", "太平", "王太后", "王太子", "黃太陽"])
def test_other_words_with_tai_keep_their_reading(word):
    assert corrected([word]) == tojyutping([word])


def test_only_the_tai_that_ends_the_word_is_the_title():
    """pydips glues a list of names into one word: 周太吳太梁太."""
    out = corrected(["周太吳太梁太"])[0]
    assert [j for j in out if j.startswith("taai")] == ["taai3", "taai3", "taai2"]


def test_a_title_already_read_another_way_is_left_alone():
    assert colloquial.apply(["陳太"], [["can4", "taai4"]]) == [["can4", "taai4"]]


@pytest.mark.parametrize("words", [["陳", "太"], ["呢個", "太", "貴"], ["架", "車", "太", "快"], ["高", "太", "多"]])
def test_tai_outside_the_name_word_is_too(words):
    assert corrected(words) == tojyutping(words)


@pytest.mark.parametrize("words", [["高太", "貴"], ["高太", "多"], ["相煎", "何太", "急"], ["何太", "過分"]])
def test_too_glued_to_gou_or_ho_by_the_segmenter_stays_too(words):
    assert corrected(words) == tojyutping(words)


@pytest.mark.parametrize("words", [["高太"], ["何太"], ["高太", "好忙"], ["何太", "早晨"], ["陳太", "多謝"], ["李太", "過嚟"]])
def test_mrs_before_other_words_and_at_the_end(words):
    assert corrected(words)[0][-1] == "taai2"


# 會 "meeting" after 開: pydips cuts the verb off its object (開 | 會, 開咗 | 個 | 會) and ToJyutping reads a lone 會 wui5 "will"; said as wui2 (user ear, 2026-11-30)
def hui(words):
    """The readings of the 會 that is a word on its own."""
    return [j[0] for w, j in zip(words, corrected(words)) if w == "會"]


@pytest.mark.parametrize("words", [
    ["開", "會"], ["開緊", "會"], ["開", "緊", "會"], ["開完", "會", "先", "走"], ["開咗", "會", "未"], ["開過", "會"], ["開住", "會"], ["開下", "會"], ["開埋", "會"], ["開晒", "會"],
    ["開", "個", "會"], ["開咗", "個", "會"], ["開", "呢個", "會"], ["開", "嗰", "個", "會"], ["開", "兩次", "會"], ["開咗", "三個", "鐘", "會"], ["開", "幾", "個", "鐘頭", "會"], ["開", "半", "場", "會"],
    ["開咗", "成日", "會"], ["開咗", "成晚", "會"], ["開咗", "好耐", "會"], ["開唔開", "會"], ["開", "咩", "會"], ["開", "乜", "會"], ["開", "乜嘢", "會"],
    ["部門", "開", "會"], ["一", "開", "會", "就", "瞓著"], ["開", "會", "令", "人", "好", "攰"], ["開", "會", "自己", "返"],
])
def test_hui_after_the_verb_to_hold_is_a_meeting(words):
    assert hui(words) == ["wui2"]


@pytest.mark.parametrize("count", ["一次", "二次", "兩個", "三場", "四次", "五次", "六次", "七次", "八次", "九次", "十次", "幾次", "半場", "成場", "十幾個", "三個鐘", "三個鐘頭"])
def test_hui_after_any_count_of_meetings(count):
    assert hui(["開咗", count, "會"]) == ["wui2"]


@pytest.mark.parametrize("words", [
    ["我", "會"], ["聽日", "會", "去"], ["開始", "會", "講解"], ["打開", "會", "見到"], ["公開", "會"], ["離開", "會"], ["打開唔開", "會"], ["開心", "會", "笑"],
    ["開", "門", "會", "有", "聲"], ["開咗", "冷氣", "會", "凍"], ["開", "燈", "會"], ["開", "咗", "掣", "會"],
    ["一", "開", "會", "自動", "熄"], ["商場", "開咗", "會", "令", "到", "人流", "多咗"],
])
def test_hui_meaning_will_stays_wui5(words):
    assert hui(words) == ["wui5"]


@pytest.mark.parametrize("words", [["開", "會員"], ["開", "會議"], ["開", "大會"], ["開咗", "會唔會", "熱"]])
def test_hui_inside_a_longer_word_keeps_the_reading_of_that_word(words):
    assert corrected(words) == tojyutping(words)


@pytest.mark.parametrize("reading", ["wui6", "kui2"])
def test_the_meeting_rule_fires_only_on_the_reading_it_corrects(reading):
    assert colloquial.apply(["開", "會"], [["hoi1"], [reading]]) == [["hoi1"], [reading]]


@pytest.mark.parametrize("sentence, expected", [
    ("我要開會。", ["wui2"]), ("我開緊會。", ["wui2"]), ("開完會先走。", ["wui2"]), ("聽日朝早要開會。", ["wui2"]), ("我喺Zoom開會，但係個microphone有問題。", ["wui2"]),
    ("佢開咗成日會。", ["wui2"]), ("開咗三個鐘會。", ["wui2"]), ("我開個會先。", ["wui2"]), ("開唔開會？", ["wui2"]), ("開會啦開會啦。", ["wui2", "wui2"]),
    ("開咗冷氣會凍。", ["wui5"]), ("打開會見到一個盒。", ["wui5"]), ("部機一開會自動熄。", ["wui5"]), ("商場開咗會令到人流多咗。", ["wui5"]), ("好開心會見到你。", ["wui5"]), ("我哋開始會講解。", ["wui5"]),
    ("我聽日會去。", ["wui5"]), ("開咗，會唔記得閂。", ["wui5"]),
])
def test_meeting_readings_through_the_real_segmenter(sentence, expected):
    pytest.importorskip("pydips")
    pytest.importorskip("pycantonese")
    from jyutvoice.text.jyutping_output import text_readings
    from jyutvoice.utils.onnx_infer import prepare_text

    tokens = text_readings(prepare_text(sentence, "yue", "pydips", False, jyutping=True))
    assert [t["jyutping"] for t in tokens if t["text"] == "會"] == expected


# 會 "club": wui2 in 體育會 (ToJyutping: wui5; the speakers of speech-dataset-final say wui2) and in a 球會 that pydips cut in two (個 | 球 | 會) (user, 2026-11-30)
def every_hui(words):
    return [j for w, out in zip(words, corrected(words)) for c, j in zip(w, out) if c == "會"]


@pytest.mark.parametrize("words, expected", [
    (["體育會"], ["wui2"]), (["南區體育會"], ["wui2"]), (["傑志體育會"], ["wui2"]), (["傑志體育會會長"], ["wui2", "wui6"]), (["球會"], ["wui2"]), (["呢間", "球會"], ["wui2"]),
    (["球", "會"], ["wui2"]), (["個", "球", "會", "唔錯"], ["wui2"]),
])
def test_the_hui_of_a_sports_club_is_wui2(words, expected):
    assert every_hui(words) == expected


@pytest.mark.parametrize("words", [
    ["地球", "會", "暖化"], ["全球", "會"], ["雪球", "會"], ["打波球", "會", "濕"], ["個", "波", "會", "彈"], ["球", "會", "自動", "彈"], ["球", "會", "令", "到", "人", "分心"], ["體育", "會", "取消"], ["我", "體", "育", "會"], ["個", "球", "會唔會", "彈"],
])
def test_a_ball_or_the_world_that_will_do_something_stays_wui5(words):
    assert set(every_hui(words)) == {"wui5"}


def test_the_club_rule_fires_only_on_the_reading_it_corrects():
    assert colloquial.apply(["體育會"], [["tai2", "juk6", "wui6"]]) == [["tai2", "juk6", "wui6"]]
    assert colloquial.apply(["球", "會"], [["kau4"], ["wui6"]]) == [["kau4"], ["wui6"]]


@pytest.mark.parametrize("sentence, expected", [
    ("傑志體育會嘅會長。", ["wui2", "wui6"]), ("馬德里體育會主場贏咗。", ["wui2"]), ("南區體育會好出名。", ["wui2"]), ("體育會嘅會員。", ["wui2", "wui2"]),
    ("個球會唔錯。", ["wui2"]), ("佢加入咗球會。", ["wui2"]), ("地球會暖化。", ["wui5"]), ("全球會有十億人。", ["wui5"]), ("個波會彈。", ["wui5"]),
])
def test_club_readings_through_the_real_segmenter(sentence, expected):
    pytest.importorskip("pydips")
    pytest.importorskip("pycantonese")
    from jyutvoice.text.jyutping_output import text_readings
    from jyutvoice.utils.onnx_infer import prepare_text

    tokens = text_readings(prepare_text(sentence, "yue", "pydips", False, jyutping=True))
    assert [t["jyutping"] for t in tokens if t["text"] == "會"] == expected


# 會 "club or organisation" after other names (user, 2026-11-30): the speakers of speech-dataset-final say wui2, ToJyutping reads wui5. The segmenter keeps such a
# name in one word, and mostly cuts 基金 | 會 where 會 is "will".
@pytest.mark.parametrize("words", [
    ["校友會"], ["香港校友會"], ["青年會"], ["女青年會"], ["去", "青年會", "游水"], ["基金會"], ["蓋茨基金會", "表示"], ["個", "基金會", "好", "有名"], ["遊艇會"], ["獅子會"], ["南九龍獅子會"],
    ["足球總會"], ["英格蘭足球總會"], ["香港", "足球總會", "宣布"], ["校友會聯"], ["紐約基督教青年會大街"],
    ["家長教師會"], ["家長", "教師", "會"], ["家長", "教師會"],
])
def test_the_hui_of_a_named_club_or_organisation_is_wui2(words):
    assert every_hui(words) == ["wui2"]


@pytest.mark.parametrize("words", [
    ["呢啲", "基金", "會", "蝕"], ["啲", "青年", "會", "鍾意"], ["啲", "校友", "會", "返嚟"], ["隻", "獅子", "會", "咬"], ["隻", "遊艇", "會", "沉"],  # the segmenter cut them apart: "will"
    ["打", "足球", "總", "會", "有"], ["做", "教師", "會", "好", "辛苦"], ["教師會"],  # 教師會 without 家長 is not listed
    ["呢隻", "基金會", "升"], ["隻", "基金會", "派息"], ["外匯基金會", "採取"], ["外匯", "基金會", "採取"],  # a fund counted with 隻 and the Exchange Fund are not foundations
    ["踢", "足球總會", "受傷"], ["打", "足球總會"], ["睇", "足球總會"], ["玩足球總會"],  # "playing football always ..."
    ["基金會", "自動", "轉賬"], ["校友會", "令", "到"], ["家長", "教師", "會", "自動", "收到"],
    ["會基金"],  # 會 before the name, not on the end of it
])
def test_will_after_the_letters_of_a_club_name_stays_wui5(words):
    assert set(every_hui(words)) == {"wui5"}


def test_only_the_hui_that_ends_the_name_changes():
    assert every_hui(["基金會", "會", "會面"])[:2] == ["wui2", "wui5"]
    assert every_hui(["校友會會"]) == ["wui2", "wui5"]  # the second one does not end the name
    assert colloquial.apply(["基金會議"], [["gei1", "gam1", "wui6", "ji5"]]) == [["gei1", "gam1", "wui6", "ji5"]]


@pytest.mark.parametrize("sentence, expected", [
    ("佢係校友會主席。", ["wui2"]), ("去青年會游水。", ["wui2"]), ("基督教女青年會。", ["wui2"]), ("呢個基金會好有名。", ["wui2"]), ("李嘉誠基金會捐咗好多錢。", ["wui2"]),
    ("佢哋喺遊艇會食飯。", ["wui2"]), ("佢加入咗獅子會。", ["wui2"]), ("學校嘅家長教師會好忙。", ["wui2"]), ("香港足球總會宣布。", ["wui2"]),
    ("呢啲基金會蝕錢。", ["wui5"]), ("呢隻基金會升。", ["wui5"]), ("隻基金會否派息？", ["wui5"]), ("外匯基金會採取較保守嘅策略。", ["wui5"]), ("啲青年會鍾意呢首歌。", ["wui5"]),
    ("嗰隻獅子會咬人。", ["wui5"]), ("架遊艇會沉。", ["wui5"]), ("啲校友會返嚟探老師。", ["wui5"]), ("踢足球總會受傷。", ["wui5"]), ("打足球總會有輸有贏。", ["wui5"]),
])
def test_named_club_readings_through_the_real_segmenter(sentence, expected):
    pytest.importorskip("pydips")
    pytest.importorskip("pycantonese")
    from jyutvoice.text.jyutping_output import text_readings
    from jyutvoice.utils.onnx_infer import prepare_text

    tokens = text_readings(prepare_text(sentence, "yue", "pydips", False, jyutping=True))
    assert [t["jyutping"] for t in tokens if t["text"] == "會"] == expected


# 蝕 "to lose (money), to lose out, to wear away": sit6; ToJyutping reads most of them sik6, the reading of the written words for erosion and eclipses (user, 2026-11-30)
def every_sik(words):
    return [j for w, out in zip(words, corrected(words)) for c, j in zip(w, out) if c == "蝕"]


@pytest.mark.parametrize("words", [
    ["蝕"], ["基金", "會", "蝕", "錢"], ["蝕咗"], ["蝕晒"], ["好", "蝕"], ["虧蝕"], ["蝕", "讓"], ["蝕", "大本"], ["賺定", "蝕"], ["蝕唔起"], ["蝕緊", "錢"], ["蝕得", "好", "甘"], ["蝕本"], ["蝕底"],
    ["本", "金全", "蝕晒"], ["蝕", "侵"], ["蝕", "日"],
])
def test_a_loss_is_sit6(words):
    assert every_sik(words) == ["sit6"]


@pytest.mark.parametrize("time", [
    "今日", "尋日", "琴日", "聽日", "昨日", "明日", "每日", "日日", "一日", "二日", "兩日", "三日", "四日", "五日", "六日", "七日", "八日", "九日", "十日", "幾日", "嗰日", "呢日", "成日", "翌日", "當日", "前日", "後日", "半日", "第日",
    "星期日", "禮拜日", "假日", "節日", "平日", "整日",
    "個月", "每月", "月月", "一月", "二月", "三月", "四月", "五月", "六月", "七月", "八月", "九月", "十月", "正月", "本月", "上月", "下月", "當月", "近月", "前月", "後月", "年月", "半月", "第月", "幾月", "整月",
])
def test_a_loss_on_a_day_or_in_a_month_is_sit6(time):
    assert every_sik([time, "蝕"]) == ["sit6"]
    assert every_sik([*time, "蝕"]) == ["sit6"]  # however the segmenter cuts it


@pytest.mark.parametrize("words", [
    ["日蝕"], ["月蝕"], ["日", "蝕"], ["睇", "日", "蝕"], ["有", "月", "蝕"], ["日全", "蝕"], ["出現", "月", "全", "蝕"], ["日", "偏", "蝕"], ["發生", "日", "環蝕"], ["個日", "蝕", "好", "靚"], ["今次日", "蝕"], ["日", "蝕", "過後"], ["月", "蝕", "本身"],
    ["侵蝕"], ["腐蝕"], ["腐蝕性"], ["侵蝕緊"], ["腐蝕咗"], ["剝蝕"], ["海蝕"], ["風蝕"], ["水蝕洞"], ["溶蝕"], ["沖", "蝕"], ["浸蝕"], ["銹蝕"], ["鏽蝕"], ["蛀蝕咗"], ["蠶蝕"], ["酸蝕"], ["蝕刻"], ["蝕骨銷魂"],
    ["白蝕"], ["刻", "蝕"], ["消蝕"], ["殘蝕"],  # vitiligo, etching, fading: real written words found in the speech transcripts
])
def test_erosion_and_eclipses_stay_sik6(words):
    assert every_sik(words) == ["sik6"]


@pytest.mark.parametrize("after", ["咗", "晒", "緊", "錢", "底", "讓"])
def test_what_only_a_loss_can_take_makes_it_one_even_after_a_day(after):
    assert every_sik(["生日", "蝕", after]) == ["sit6"]


def test_each_shi_of_a_clause_is_judged_on_its_own():
    assert every_sik(["侵蝕", "到", "我", "蝕", "錢"]) == ["sik6", "sit6"]
    assert every_sik(["日蝕", "月蝕"]) == ["sik6", "sik6"]


def test_the_loss_rule_fires_only_on_the_reading_it_corrects():
    assert colloquial.apply(["蝕"], [["se4"]]) == [["se4"]]
    assert colloquial.apply(["食", "飯"], [["sik6"], ["faan6"]]) == [["sik6"], ["faan6"]]  # another sik6: "to eat"


@pytest.mark.parametrize("sentence, expected", [
    ("呢啲基金會蝕錢。", ["sit6"]), ("公司蝕咗三百萬。", ["sit6"]), ("盈轉虧蝕三億。", ["sit6"]), ("佢好蝕。", ["sit6"]), ("今次蝕晒。", ["sit6"]), ("蝕本兼蝕底。", ["sit6", "sit6"]),
    ("今日蝕咗好多。", ["sit6"]), ("每個月蝕三萬。", ["sit6"]), ("睇日蝕。", ["sik6"]), ("出現月全蝕。", ["sik6"]), ("受海水侵蝕。", ["sik6"]), ("有腐蝕性。", ["sik6"]), ("蝕刻技術。", ["sik6"]),
])
def test_loss_readings_through_the_real_segmenter(sentence, expected):
    pytest.importorskip("pydips")
    pytest.importorskip("pycantonese")
    from jyutvoice.text.jyutping_output import text_readings
    from jyutvoice.utils.onnx_infer import prepare_text

    tokens = text_readings(prepare_text(sentence, "yue", "pydips", False, jyutping=True))
    assert [t["jyutping"] for t in tokens if t["text"] == "蝕"] == expected


# 嗎 (the question particle): maa3 (maintainer, 2026-12-03; was maa5). ToJyutping reads it maa1, the reading inside 嗎啡 "morphine"; pycantonese gives maa5 for the character on its own (maintainer, 2026-12-01)
def every_maa(words):
    return [j for w, out in zip(words, corrected(words)) for c, j in zip(w, out) if c == "嗎"]


@pytest.mark.parametrize("words", [
    ["嗎"], ["好", "嗎"], ["好嗎"], ["係嗎"], ["你", "係", "學生", "嗎"], ["你", "食咗", "飯", "嗎"], ["咁", "我哋", "仲", "可以", "返", "屋企", "嗎"], ["嗎", "？"],
])
def test_the_question_particle_is_maa3(words):
    if tojyutping(["嗎"])[0][0] != "maa1":
        pytest.skip("this ToJyutping no longer reads 嗎 as maa1")
    assert every_maa(words) == ["maa3"]


@pytest.mark.parametrize("words", [["嗎啡"], ["嗎啡針"], ["注射", "嗎啡"], ["嗎", "啡"], ["好", "嗎", "啡"]])
def test_morphine_stays_maa1(words):
    assert every_maa(words) == ["maa1"]


def test_each_maa_of_a_clause_is_judged_on_its_own():
    assert every_maa(["注射", "嗎啡", "好", "嗎"]) == ["maa1", "maa3"]


def test_the_maa_rule_fires_only_on_the_reading_it_corrects():
    assert colloquial.apply(["嗎"], [["maa5"]]) == [["maa5"]]
    assert colloquial.apply(["馬"], [["maa5"]]) == [["maa5"]]


@pytest.mark.parametrize("sentence, expected", [
    ("你係學生嗎？", ["maa3"]), ("你食咗飯嗎？", ["maa3"]), ("咁我哋仲可以返屋企嗎？", ["maa3"]), ("好嗎。", ["maa3"]), ("你唔舒服嗎，我陪你去睇醫生。", ["maa3"]),
    ("醫生打咗嗎啡。", ["maa1"]), ("佢對嗎啡上癮。", ["maa1"]),
])
def test_maa_readings_through_the_real_segmenter(sentence, expected):
    pytest.importorskip("pydips")
    pytest.importorskip("pycantonese")
    from jyutvoice.text.jyutping_output import text_readings
    from jyutvoice.utils.onnx_infer import prepare_text

    tokens = text_readings(prepare_text(sentence, "yue", "pydips", False, jyutping=True))
    assert [t["jyutping"] for t in tokens if t["text"] == "嗎"] == expected


# 返 (rule 17): faan1 everywhere, faan2 only inside a literary word (LITERARY_FAAN), across segmentation cuts (maintainer, 2026-12-03)
def every_faan(words):
    return [j for w, out in zip(words, corrected(words)) for c, j in zip(w, out) if c == "返"]


@pytest.mark.parametrize("words", [
    ["唔該", "提供返", "你", "嘅", "聯絡", "電話"], ["畀返", "我"], ["攞返"], ["睇返"], ["講返", "個", "故事"], ["還返"], ["收返", "錢"], ["做返", "功課"],
    ["我", "返", "屋企"], ["返", "工"], ["返學"], ["返去"], ["返嚟"], ["返"], ["佢", "返咗", "香港"], ["返", "港島"], ["返港島"], ["返", "國內"], ["快啲", "返", "來"],
])
def test_faan_is_faan1(words):
    assert every_faan(words) == ["faan1"]


@pytest.mark.parametrize("words", [
    ["返回", "主頁"], ["返回"], ["往返"], ["重返", "校園"], ["遣返"], ["折返"], ["返航"], ["返", "航"], ["返", "老", "還", "童"], ["返老還童"], ["返射"], ["返影"],
    ["返程"], ["返還"], ["返抵", "香港"], ["迴光", "返照"], ["流連忘返"], ["流連", "忘", "返"], ["一去", "不", "返"], ["返璞歸真"], ["返祖"], ["往返", "。"],
    ["返港"], ["返", "港"], ["學生", "返港", "升學"], ["返國"], ["返家"], ["返", "家"],
])
def test_literary_faan_is_faan2(words):
    assert every_faan(words) == ["faan2"]


def test_each_faan_of_a_clause_is_judged_on_its_own():
    assert every_faan(["往返", "之後", "記得", "畀返", "張", "飛", "我"]) == ["faan2", "faan1"]


def test_faan_rule_leaves_other_characters_alone():
    assert colloquial.apply(["翻譯"], [["faan1", "jik6"]]) == [["faan1", "jik6"]]
    assert colloquial.apply(["反射"], [["faan2", "se6"]]) == [["faan2", "se6"]]


@pytest.mark.parametrize("sentence, expected", [
    ("好嘅，明白係嚟自取。唔該提供返你嘅聯絡電話號碼先？", ["faan1"]), ("唔該畀返張單我。", ["faan1"]), ("我聽日返工。", ["faan1"]),
    ("請返回主頁。", ["faan2"]), ("架飛機已經返航。", ["faan2"]), ("佢想返老還童。", ["faan2"]), ("呢班船往返長洲。", ["faan2"]), ("佢下個月返港。", ["faan2"]), ("留學生返國發展。", ["faan2"]), ("佢放工就返家。", ["faan2"]), ("我坐車返港島。", ["faan1"]),
])
def test_faan_readings_through_the_real_segmenter(sentence, expected):
    pytest.importorskip("pydips")
    pytest.importorskip("pycantonese")
    from jyutvoice.text.jyutping_output import text_readings
    from jyutvoice.utils.onnx_infer import prepare_text

    tokens = text_readings(prepare_text(sentence, "yue", "pydips", False, jyutping=True))
    assert [t["jyutping"] for t in tokens if t["text"] == "返"] == expected


# 鋪 (rule 18): pou3 "shop" (pou2 in 當鋪 金鋪 雜貨鋪), pou1 for spreading / paving / bedding / "a round" (maintainer: 三樓F鋪 is pou3, 2026-12-03)
def every_pou(words):
    return [j for w, out in zip(words, corrected(words)) for c, j in zip(w, out) if c == "鋪"]


@pytest.mark.parametrize("words", [
    ["三樓", "F", "鋪"], ["店鋪"], ["商鋪"], ["地鋪"], ["鋪頭"], ["鋪位"], ["鋪租"], ["間", "鋪"], ["開咗", "間", "鋪"], ["藥鋪"], ["街", "鋪"], ["鋪"], ["呢間", "鋪", "好", "平"],
])
def test_shop_pou_is_pou3(words):
    assert every_pou(words) == ["pou3"]


@pytest.mark.parametrize("words", [["當鋪"], ["當", "鋪"], ["金鋪"], ["雜貨鋪"], ["雜貨", "鋪"]])
def test_shop_names_with_the_changed_tone_are_pou2(words):
    assert every_pou(words) == ["pou2"]


@pytest.mark.parametrize("words", [
    ["鋪", "路"], ["鋪設", "電纜"], ["鋪排"], ["鋪", "天蓋", "地"], ["平鋪", "直敘"], ["鋪", "張", "浪費"], ["鋪", "平", "道路"], ["鋪", "墊"], ["鋪滿"], ["鋪", "床"],
    ["床鋪"], ["被鋪"], ["臥鋪"], ["打", "地", "鋪"], ["一鋪", "清", "袋"], ["鋪咗", "地氈"], ["鋪", "地氈"], ["鋪陳"],
])
def test_spreading_pou_stays_pou1(words):
    assert every_pou(words) == ["pou1"]


def test_pou_rule_fires_only_on_pou1():
    assert colloquial.apply(["鋪"], [["pou3"]]) == [["pou3"]]


@pytest.mark.parametrize("sentence, expected", [
    ("你想唔想改返做嚟上環熟食中心三樓F鋪自取呢？", ["pou3"]), ("佢喺旺角開咗間鋪。", ["pou3"]), ("呢度啲店鋪好多。", ["pou3"]), ("去當鋪當嘢。", ["pou2"]),
    ("政府會鋪路。", ["pou1"]), ("佢幫我鋪床。", ["pou1"]), ("呢一鋪輸晒。", ["pou1"]),
])
def test_pou_readings_through_the_real_segmenter(sentence, expected):
    pytest.importorskip("pydips")
    pytest.importorskip("pycantonese")
    from jyutvoice.text.jyutping_output import text_readings
    from jyutvoice.utils.onnx_infer import prepare_text

    tokens = text_readings(prepare_text(sentence, "yue", "pydips", False, jyutping=True))
    assert [t["jyutping"] for t in tokens if t["text"] == "鋪"] == expected


# 無 (rule 2, changed 2026-12-08): ToJyutping's mou4 stays unless the next character is one of COLLOQUIAL_WU_NEXT. The old rule read every lone 無 that was not a
# listed literary compound as mou5; the maintainer's blind ear check heard mou4 on 12 of 14 held-out tokens it had changed (pydips cuts 無 | 人機, 無 | 症狀 ...).
def wu(words):
    return flat_readings(words)[list("".join(words)).index("無")]


@pytest.mark.parametrize("words", [
    ["無人機"], ["無", "人機"], ["徒勞", "無", "功"], ["有", "兩種", "無", "性", "繁殖"], ["望出", "外面", "無", "邊", "嘅", "深夜"],
    ["具有", "無", "與", "倫比"], ["新增", "本土", "無", "症狀", "嘅", "個案"], ["就", "無", "以為繼"], ["改為", "無", "線", "上網亭"],
    ["其實", "係", "無", "意", "推行"], ["你", "喺度", "無", "理取鬧"], ["對華", "無", "理", "壓制"], ["無論"], ["毫無", "辦法"], ["並", "無", "錢"], ["一無所有"],
    ["無印良品"], ["無印", "良品"], ["無", "印良品"], ["去", "無印良品", "買嘢"],   # the brand, unlike 無品
])
def test_wu_keeps_mou4_unless_a_colloquial_character_follows(words):
    assert wu(words) == "mou4"


@pytest.mark.parametrize("words", [
    ["我", "無", "錢"], ["無錢"], ["無", "咗"], ["佢", "無", "嘢", "做"], ["本", "無", "話可說"], ["無", "咁", "多"], ["我", "無", "得", "揀"], ["有", "無", "問題"],
    ["無品"], ["無", "品"], ["佢", "好", "無品"],   # 無品 = 冇品 (maintainer, 2026-12-08)
])
def test_wu_before_a_colloquial_character_is_mou5(words):
    assert wu(words) == "mou5"


# 房 (rule 19): the lone word 房 is fong2 (TOKENS) except right after 品 住 樓, where pydips has cut a compound word apart (商品 | 房).
def fong(words):
    return flat_readings(words)[list("".join(words)).index("房")]


@pytest.mark.parametrize("words", [["房"], ["一間", "房"], ["訂", "房"], ["佢", "間", "房", "好", "大"], ["上", "房"], ["酒店", "房"]])
def test_a_lone_room_is_fong2(words):
    assert fong(words) == "fong2"


@pytest.mark.parametrize("words", [["商品", "房"], ["住", "房"], ["樓", "房"], ["呢啲", "商品", "房", "好", "貴"]])
def test_a_lone_room_cut_off_a_compound_stays_fong4(words):
    assert fong(words) == "fong4"


@pytest.mark.parametrize("words", [["商品房"], ["住房"], ["樓房"], ["房間"], ["書房"], ["病房"]])
def test_rooms_that_are_one_word_keep_ToJyutpings_readings(words):
    assert corrected(words) == tojyutping(words)


# 差 "errand, official": caai1 (rule 20); ToJyutping reads the words it has no entry for with caa1
def every_caa(words):
    return [j for w, out in zip(words, corrected(words)) for c, j in zip(w, out) if c == "差"]


@pytest.mark.parametrize("words", [["差役"], ["衙差"], ["苦差"], ["美差"], ["欽差"], ["解差"], ["差使"], ["衙", "差"], ["差", "使"], ["苦", "差"], ["呢份", "美差"]])
def test_errand_official_is_caai1(words):
    assert every_caa(words) == ["caai1"]


@pytest.mark.parametrize("word", ["差人", "郵差", "信差", "差事", "差遣", "出差", "官差", "當差", "差佬"])
def test_already_caai1_words_stay(word):
    assert every_caa([word]) == ["caai1"]


@pytest.mark.parametrize("word,reading", [
    ("差別", "caa1"), ("差不多", "caa1"), ("差點", "caa1"), ("差距", "caa1"), ("差異", "caa1"), ("時差", "caa1"), ("誤差", "caa1"), ("公差", "caa1"),
    ("參差", "ci1"), ("參差不齊", "ci1"),
])
def test_other_readings_of_cha_are_untouched(word, reading):
    assert every_caa([word]) == [reading]


def test_cha_rule_only_fires_on_caa1():
    assert colloquial.apply(["苦差"], [["fu2", "caai1"]]) == [["fu2", "caai1"]]
    assert colloquial.apply(["苦差"], [["fu2", "ci1"]]) == [["fu2", "ci1"]]
