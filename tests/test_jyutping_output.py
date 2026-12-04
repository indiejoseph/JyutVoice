"""Text to Jyutping (jyutvoice/text/jyutping_output.py): the readings the TTS front end would use, one token per character, English word or mark.

Needs the real front end (pycantonese, ToJyutping, NLTK data, the DeBERTa tokenizer under ./bert for English): skipped without them.
Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_jyutping_output.py`.
"""
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

pytest.importorskip("pycantonese")
pytest.importorskip("ToJyutping")
pytest.importorskip("nltk")
from jyutvoice.text import cleaners
from jyutvoice.text import jyutping_input as ji
from jyutvoice.text import jyutping_output as jo
from jyutvoice.text.cantonese import colloquial

try:
    cleaners.clean_text("Zoom", "en")
except Exception as e:  # noqa: BLE001
    pytest.skip(f"English g2p not available: {e}", allow_module_level=True)


def tok(text, kind, jyutping=None):
    return {"text": text, "kind": kind, "jyutping": jyutping}


def test_chinese_characters_get_their_reading_and_marks_stay_marks():
    assert jo.text_readings("我 喺 度 ，") == [tok("我", "zh", "ngo5"), tok("喺", "zh", "hai2"), tok("度", "zh", "dou6"), tok(",", "mark")]
    assert jo.text_readings("") == [] and jo.text_readings("   ") == []


def test_the_readings_are_the_ones_the_model_is_given():
    """Read back through the g2p of Jyutping, the syllables give exactly the phones, tones and syllable positions that clean_text makes from the text."""
    for text in ["我 喺 房 裏面 ， 你 呢 ？", "今日 天氣 好 好 。", "佢 話 個 嘢 好 順利"]:
        tokens = jo.text_readings(text)
        _, phones, tones, _, syllable_pos, _ = cleaners.clean_text(text, "yue", padding=False)
        syllables = [t["jyutping"] if t["kind"] == "zh" else t["text"] for t in tokens]  # marks stand for themselves
        p2, t2, _, _, s2, _ = ji.jyutping_g2p(syllables, padding=False)
        assert (phones, tones, syllable_pos) == (p2, t2, s2), text


def test_colloquial_readings_apply_as_they_do_for_synthesis():
    from jyutvoice.text.cantonese import colloquial

    if not colloquial.COLLOQUIAL_READINGS:
        pytest.skip("no colloquial readings loaded")
    text = "我 住 喺 房 裏面"
    tokens = jo.text_readings(text)
    _, phones, tones, _, _, _ = cleaners.clean_text(text, "yue", padding=False)
    from_tokens = ji.jyutping_g2p([t["jyutping"] for t in tokens], padding=False)
    assert (phones, tones) == (from_tokens[0], from_tokens[1])


def test_a_one_phone_syllable_at_the_end_is_read():
    assert jo.text_readings("唔") == [tok("唔", "zh", "m4")]
    assert jo.text_readings("我 唔") == [tok("我", "zh", "ngo5"), tok("唔", "zh", "m4")]


def test_english_words_stay_words_without_a_reading():
    tokens = jo.text_readings("我 喺 Zoom 開會")
    assert tokens == [tok("我", "zh", "ngo5"), tok("喺", "zh", "hai2"), tok("Zoom", "en"), tok("開", "zh", "hoi1"), tok("會", "zh", "wui2")]


def test_an_english_phrase_is_one_token_per_word():
    tokens = jo.text_readings("我 想 go to school")
    assert [t["text"] for t in tokens if t["kind"] == "en"] == ["go", "to", "school"] and [t["kind"] for t in tokens].count("zh") == 2


def test_typed_syllables_pass_through_as_jyutping_tokens():
    tokens = jo.text_readings("ngo5 hai2 度 ， hou2")
    assert tokens == [tok("ngo5", "jyutping", "ngo5"), tok("hai2", "jyutping", "hai2"), tok("度", "zh", "dou6"), tok(",", "mark"), tok("hou2", "jyutping", "hou2")]


def test_slang_words_come_back_as_their_jyutping():
    assert jo.text_readings("好 hea 啊") == [tok("好", "zh", "hou2"), tok("he3", "jyutping", "he3"), tok("啊", "zh", "aa3")]
    assert jo.jyutping_string(jo.text_readings("咁 kam")) == "gam2 kem5"  # sentence-final 咁 (gam2) composes with the slang


def test_the_string_can_be_sent_back_as_input():
    tokens = jo.text_readings("我 喺 Zoom 開會 ，")
    s = jo.jyutping_string(tokens)
    assert s == "ngo5 hai2 Zoom hoi1 wui2 ,"
    # read back with the option on, it is the same phones as the text it came from (the English word has the same phones in both)
    a = cleaners.clean_text(s, "yue", jyutping=True)
    b = cleaners.clean_text("我 喺 Zoom 開會 ，", "yue")
    assert a[1] == b[1] and a[2] == b[2] and a[5] == b[5]


def test_jyutping_string_of_nothing_is_empty():
    assert jo.jyutping_string([]) == ""


def test_a_year_is_read_with_luk6_not_luk1():
    """二零 二六年 (2026年 after text normalisation) and 四六: ToJyutping reads 六 luk1 inside 二六 / 四六, the front end corrects it."""
    assert [t["jyutping"] for t in jo.text_readings("二零 二六年")] == ["ji6", "ling4", "ji6", "luk6", "nin4"]
    assert [t["jyutping"] for t in jo.text_readings("一九 四六年")] == ["jat1", "gau2", "sei3", "luk6", "nin4"]


# `<phoneme>` on a surname (or a typed syllable) hides the name from the readings rules: a 太 on its own right after it, at the end of its clause, is still "Mrs" (taai2)
def _fed(text):
    _, phones, tones, word_pos, syllable_pos, _ = cleaners.clean_text(text, "yue", padding=False, jyutping=True)
    return phones, tones, word_pos, syllable_pos


@pytest.mark.parametrize("text", ["zaa1 太 !", "zaa1 太", "zaa1 太 ， 好 耐 冇 見", "好 耐 冇 見 喇 ， zaa1 太 ！"])
def test_tai_alone_after_a_typed_syllable_reads_taai2(text):
    tokens = jo.text_readings(text)
    assert [t for t in tokens if t["text"] == "太"] == [tok("太", "zh", "taai2")]


def test_the_typed_surname_and_tai_are_fed_like_the_plain_word():
    """好耐冇見喇，zaa1 太！ must give the model what 查太 gives it with 查 read zaa1: same phones, tones and word boundaries."""
    plain_phones, plain_tones, plain_pos, plain_syl = _fed("查太 !")
    phones, tones, word_pos, syllable_pos = _fed("zaa1 太 !")
    assert phones == _fed("zaa1 taai2 !")[0]
    assert tones == [1] * 2 + [2] * 3 + [0]
    assert (word_pos, syllable_pos) == (plain_pos, plain_syl)


@pytest.mark.parametrize("text, expected", [
    ("zaa1 太 好 耐 冇 見", ["taai3"]), ("zaa1 ， 太 !", ["taai3"]), ("太 ， zaa1", ["taai3"]), ("zaa1 太太 !", ["taai3", "taai2"]),
    ("太 !", ["taai3"]), ("好 太 !", ["taai3"]), ("zaa1 好 太 !", ["taai3"]),
])
def test_other_tai_after_or_without_a_typed_syllable_keeps_its_reading(text, expected):
    tokens = jo.text_readings(text)
    assert [t["jyutping"] for t in tokens if t["text"] == "太"] == expected
    assert _fed(text)[:2] == ji.jyutping_g2p([t["jyutping"] or t["text"] for t in tokens], padding=False)[:2]  # and the model is fed the same


def test_the_title_rules_are_off_with_the_colloquial_switch(monkeypatch):
    monkeypatch.setattr(colloquial, "COLLOQUIAL_READINGS", False)
    assert [t["jyutping"] for t in jo.text_readings("zaa1 太 !")][:2] == ["zaa1", "taai3"]
    assert [t["jyutping"] for t in jo.text_readings("陳太")] == ["can4", "taai3"]


@pytest.mark.parametrize("text, expected", [
    ("今日 單 先生 請咗 假 。", "gaa3"),
    ("今日 單 先生 請 咗 假 。", "gaa3"),
    ("佢 放咗 假 。", "gaa3"),
    ("我 想 請假 。", "gaa3"),
    ("假設 係 真 嘅 。", "gaa2"),
])
def test_gaa_holiday_after_verb_with_aspect(text, expected):
    tokens = jo.text_readings(text)
    assert [t["jyutping"] for t in tokens if t["text"] == "假"] == [expected]
