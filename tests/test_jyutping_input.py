"""Jyutping typed into the text (jyutvoice/text/jyutping_input.py), and its wiring into the front end (cleaners.clean_text, text_to_sequence, onnx_infer.prepare_text).

The syllable check and the splitting are pure (loaded without the g2p stack); the tests of the real front end are skipped without pycantonese / ToJyutping / the NLTK data.
Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_jyutping_input.py`.
"""
import importlib.util
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_spec = importlib.util.spec_from_file_location("jyutping_input", os.path.join(ROOT, "jyutvoice", "text", "jyutping_input.py"))
ji = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ji)


# ---- which tokens are Jyutping ------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "token",
    ["nei5", "hou2", "gwok3", "kwai3", "m4", "ng5", "hng6", "hm4", "aa3", "saang1", "zyu6", "jyut6", "sik6", "ngo5", "hai2", "ce1", "faan1", "oi3", "eoi4", "oeng4", "yun4", "mou5", "dik1", "baak3"],
)
def test_real_syllables_are_accepted(token):
    assert ji.is_syllable(token)


@pytest.mark.parametrize(
    "token",
    [
        "mp3",  # an English token with a digit: 'p' is no final
        "wifi6", "ps5", "ipv6", "gpt4", "iphone6", "cheung4",  # not syllables
        "ok2", "sik2", "baak4",  # a stop final (p t k) takes tone 1, 3 or 6 only
        "nei0", "nei7", "nei55", "nei", "5", "", "a4", "h2", "b2",  # no tone, a tone that does not exist, no final
        "Nei5", "NEI5", "nei5 hou2", "nei5,", " nei5",  # capitals and anything that is not exactly one syllable
        "nei-5", "ne i5",
        "bm4", "nng5", "mm4",  # a syllabic m or ng takes no initial but h
    ],
)
def test_other_tokens_are_not(token):
    assert not ji.is_syllable(token)


def test_every_listed_final_works_with_every_tone_it_can_take():
    for final in ji.FINALS:
        tones = (1, 3, 6) if final[-1] in "ptk" else (1, 2, 3, 4, 5, 6)
        for t in tones:
            assert ji.is_syllable(f"{final}{t}") or ji.is_syllable(f"h{final}{t}"), (final, t)  # alone, or after an initial (syllabic m / ng need none or h)


# ---- splitting a text into text and Jyutping runs -------------------------------------------------------------------------------------------------------------


def test_text_without_jyutping_is_one_text_run():
    assert ji.split_runs("我想食飯，but not mp3 or wi-fi6.") == [("text", "我想食飯，but not mp3 or wi-fi6.")]
    assert ji.split_runs("") == []


def test_consecutive_syllables_form_one_run_and_text_between_stays_text():
    assert ji.split_runs("nei5 hou2") == [("jyutping", ["nei5", "hou2"])]
    assert ji.split_runs("我想講 nei5 hou2 ，ok") == [("text", "我想講 "), ("jyutping", ["nei5", "hou2"]), ("text", " ，ok")]
    assert ji.split_runs("nei5\thou2\n maa1") == [("jyutping", ["nei5", "hou2", "maa1"])]  # white space alone does not break a run


def test_marks_and_words_between_syllables_break_the_run_and_stay_text():
    assert ji.split_runs("ngo5 hai2, hou2") == [("jyutping", ["ngo5", "hai2"]), ("text", ", "), ("jyutping", ["hou2"])]
    assert ji.split_runs("nei5，hou2？") == [("jyutping", ["nei5"]), ("text", "，"), ("jyutping", ["hou2"]), ("text", "？")]
    assert ji.split_runs("ngo5 love nei5") == [("jyutping", ["ngo5"]), ("text", " love "), ("jyutping", ["nei5"])]


def test_syllables_inside_other_tokens_are_not_taken():
    for text in ["wi-fi6", "x-nei5", "nei5x", "5nei5", "don't2", "a/hou2", "hou2/b", "mp3", "iPhone6", "Nei5", "4k", "COVID-19 nei"]:
        assert all(kind == "text" for kind, _ in ji.split_runs(text)), text


def test_a_validator_can_be_injected():
    only_nei5 = lambda t: t == "nei5"  # noqa: E731
    assert ji.split_runs("nei5 hou2", is_syllable=only_nei5) == [("jyutping", ["nei5"]), ("text", " hou2")]


# ---- grouped words: syllables joined by single underscores ----------------------------------------------------------------------------------------------------


def test_grouped_syllables_are_one_element():
    assert ji.split_runs("e1_lan2 分析") == [("jyutping", ["e1_lan2"]), ("text", " 分析")]
    assert ji.split_runs("講e1_lan2啦") == [("text", "講"), ("jyutping", ["e1_lan2"]), ("text", "啦")]
    assert ji.split_runs("nei5_hou2 maa1") == [("jyutping", ["nei5_hou2", "maa1"])]


def test_group_with_a_non_syllable_reads_as_before():
    assert ji.split_runs("xe1_lan2") == [("text", "xe1_"), ("jyutping", ["lan2"])]
    assert ji.split_runs("mp3_a4") == [("text", "mp3_a4")]
    assert ji.split_runs("e1__lan2") == [("jyutping", ["e1"]), ("text", "__"), ("jyutping", ["lan2"])]


def test_groups_count_for_only_jyutping_and_foreign():
    assert ji.only_jyutping(ji.split_runs("e1_lan2 ，"))
    assert ji.first_foreign_token(ji.split_runs("e1_lan2 hi")) == "hi"
    assert ji.first_foreign_token(ji.split_runs("e1_lan2 ，")) is None


# ---- romanised slang without tone digits ---------------------------------------------------------------------------------------------------------------


def test_apply_slang_rewrites_whole_words_only():
    assert ji.apply_slang("好 hea 啊，咁 kam") == "好 he3 啊，咁 kem5"
    assert ji.apply_slang("HEA Kam") == "he3 kem5"
    for text in ["headache", "kamui", "kam5", "heating", "well-known", "T-shirt", "mp3", "Zoom"]:
        assert ji.apply_slang(text) == text, text


def test_apply_slang_splits_hyphenated_repeats():
    assert ji.apply_slang("hea-hea") == "he3 he3"
    assert ji.apply_slang("hea-hea-hea kam-hea") == "he3 he3 he3 kem5 he3"


def test_has_only_jyutping():
    assert ji.only_jyutping(ji.split_runs("nei5 hou2, maa1?"))
    assert not ji.only_jyutping(ji.split_runs("nei5 hello"))
    assert not ji.only_jyutping(ji.split_runs("nei5 你好"))
    assert not ji.only_jyutping(ji.split_runs("nei5 3"))
    assert ji.only_jyutping(ji.split_runs("   "))  # nothing at all is not a violation (the caller reports an empty input)


def test_first_foreign_token_is_named():
    assert ji.first_foreign_token(ji.split_runs("nei5 hello hou2")) == "hello"
    assert ji.first_foreign_token(ji.split_runs("nei5 你好嗎 maa1")) == "你好嗎"
    assert ji.first_foreign_token(ji.split_runs("nei5 hou2，")) is None


# ---- the g2p of a run of syllables (the real Cantonese g2p functions) ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real():
    pytest.importorskip("pycantonese")
    pytest.importorskip("ToJyutping")
    return importlib.import_module("jyutvoice.text.jyutping_input")


def test_jyutping_g2p_gives_what_the_cantonese_g2p_gives_for_the_same_reading(real):
    from jyutvoice.text.cantonese.g2p import g2p as g2p_yue

    phones, tones, word2ph, word_pos, syllable_pos, lang = real.jyutping_g2p(["nei5", "hou2", "gwok3", "m4"], padding=False)
    ref = g2p_yue("你 好 國 唔", padding=False)  # one-character words: the readings are the g2p's own (國 as gwok3: no colloquial override applies to it here)
    assert phones == ref[0] == ["n", "e", "i", "h", "o", "u", "gw", "o", "k", "m"]
    assert tones == ref[1] == [5, 5, 5, 2, 2, 2, 3, 3, 3, 4]
    assert word2ph == ref[2] == [3, 3, 3, 1]
    assert syllable_pos == ref[4]
    assert word_pos == ref[3] == [1] * 10  # every syllable is a word of its own
    assert lang == [0] * 10


def test_jyutping_g2p_pads_like_the_other_g2ps(real):
    phones, tones, word2ph, word_pos, syllable_pos, lang = real.jyutping_g2p(["nei5"], padding=True)
    assert phones == ["_", "n", "e", "i", "_"] and tones == [0, 5, 5, 5, 0] and word2ph == [1, 3, 1] and word_pos == [0, 1, 1, 1, 0] and syllable_pos == [0, 1, 2, 3, 0] and lang == [0] * 5


def test_jyutping_g2p_labels_a_group_like_a_segmented_word(real):
    phones, tones, word2ph, word_pos, syllable_pos, lang = real.jyutping_g2p(["e1", "lan2"], padding=False)
    out_g = real.jyutping_g2p(["e1_lan2"], padding=False)
    assert out_g[0] == phones and out_g[1] == tones and out_g[2] == word2ph and out_g[4] == syllable_pos and out_g[5] == lang
    assert word_pos == [1] * len(phones)  # apart: two one-character words
    assert out_g[3] == [1] * word2ph[0] + [3] * word2ph[1]  # grouped: one two-syllable word
    out_3 = real.jyutping_g2p(["jat1_jat6_dak1"], padding=False)
    n = out_3[2]
    assert out_3[3] == [1] * n[0] + [2] * n[1] + [3] * n[2]  # one three-syllable word


# ---- the front end: clean_text(jyutping=True) ---------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def frontend(real):
    pytest.importorskip("nltk")
    from jyutvoice.text import cleaners

    try:
        cleaners.clean_text("Zoom", "en")  # the English g2p needs NLTK data and the DeBERTa tokenizer under ./bert
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"English g2p not available: {e}")
    return cleaners


def test_jyutping_tokens_read_as_the_syllables_not_as_english(frontend):
    norm, phones, tones, wp, sp, lang, w2p = frontend.clean_text("nei5 hou2", "yue", jyutping=True, return_word2ph=True)
    assert phones == ["_", "n", "e", "i", "h", "o", "u", "_"] and tones == [0, 5, 5, 5, 2, 2, 2, 0] and lang == [0] * 8 and w2p == [1, 3, 3, 1]
    assert norm == "nei5 hou2"
    # the same text without the option is the English path, as before
    _, phones_en, _, _, _, lang_en = frontend.clean_text("nei5 hou2", "yue")
    assert 2 in lang_en and phones_en != phones


def test_jyutping_equals_the_characters_it_stands_for(frontend):
    for jy, zh in [("ngo5 hai2 dou6", "我 喺 度"), ("nei5 hou2", "你 好")]:
        a = frontend.clean_text(jy, "yue", jyutping=True)
        b = frontend.clean_text(zh, "yue")
        # phones, tones, syllable positions and language ids; word positions differ (single-syllable words here)
        assert a[1] == b[1] and a[2] == b[2] and a[4] == b[4] and a[5] == b[5], (jy, zh)


def test_the_normalised_text_of_a_mixed_input_has_its_pieces_apart(frontend):
    norm = frontend.clean_text("我 想 ngo5 hai2 度", "yue", jyutping=True)[0]
    assert norm.split()[-3:] == ["ngo5", "hai2", "度"] and norm.split()[0] == "我"


def test_text_without_syllables_is_untouched_even_with_the_option_on(frontend):
    for text in ["hello world", "我 喺 Zoom 開會", "Zoom"]:  # English pads keep the English language id, mixed text its own decision
        assert frontend.clean_text(text, "yue", jyutping=True) == frontend.clean_text(text, "yue"), text


def test_slang_reads_as_the_syllable_not_as_english(frontend):
    a = frontend.clean_text("好 hea 啊", "yue", jyutping=True)
    b = frontend.clean_text("好 he3 啊", "yue", jyutping=True)
    assert a[0] == "好 he3 啊"
    assert a[1] == b[1] and a[2] == b[2] and a[5] == b[5]  # phones, tones and language ids of he3
    c = frontend.clean_text("咁 kam", "yue", jyutping=True)
    d = frontend.clean_text("咁 kem5", "yue", jyutping=True)
    assert c[0] == "咁 kem5" and c[1] == d[1] and c[2] == d[2]
    # without the option the slang stays English, as before
    e = frontend.clean_text("好 hea 啊", "yue")
    assert e[0] == "好 hea 啊" and 2 in e[5]


def test_white_space_around_the_syllables_changes_nothing(frontend):
    ref = frontend.clean_text("nei5 hou2", "yue", jyutping=True)
    assert frontend.clean_text("  nei5   hou2 \n", "yue", jyutping=True) == ref
    assert frontend.clean_text("nei5 hou2", "yue", jyutping=True, padding=False)[1] == ref[1][1:-1]


def test_text_and_syllables_mix_in_either_order_with_marks_and_english(frontend):
    mixed = frontend.clean_text("我 想 ngo5 hai2 度 ， go to Zoom hou2 。", "yue", jyutping=True, return_word2ph=True)
    phones, tones, lang, w2p = mixed[1], mixed[2], mixed[5], mixed[6]
    assert phones[0] == phones[-1] == "_" and sum(w2p) == len(phones) == len(tones) == len(lang)
    assert 2 in lang and 0 in lang  # English words and Cantonese syllables in one sentence
    joined = " ".join(phones)
    assert "n e i" not in joined  # nothing was read as nei5 here
    for syllable in (["ng", "o"], ["h", "a", "i"]):  # ngo5 and hai2 were read as syllables
        assert " ".join(syllable) in joined
    # marks keep their place: the comma and the full stop are tokens
    assert "," in phones and "." in phones


def test_syllable_only_text_keeps_the_option_off_by_default_for_training_data(frontend):
    # the default must stay what the data builders and training use
    a = frontend.clean_text("我 想 食 飯", "yue")
    b = frontend.clean_text("我 想 食 飯", "yue", jyutping=True)
    assert a == b


def test_text_to_sequence_and_text_tokens_pass_the_option_on(frontend):
    from jyutvoice.text import text_to_sequence
    from jyutvoice.utils.onnx_synth import text_tokens

    ids, tones, wp, sp, lang = text_to_sequence("nei5 hou2", lang="yue", jyutping=True)
    assert len(ids) == 8 and tones == [0, 5, 5, 5, 2, 2, 2, 0]
    tok = text_tokens("nei5 hou2", lang="yue", add_blank=False, jyutping=True)
    assert tok["x"].tolist() == [ids] and tok["tone"].tolist() == [tones]
    tok_blank = text_tokens("nei5 hou2", lang="yue", add_blank=True, jyutping=True)
    assert tok_blank["x"].shape[1] == 2 * len(ids) + 1


# ---- prepare_text: syllables must not be normalised or segmented ----------------------------------------------------------------------------------------------


def test_prepare_text_leaves_syllables_alone_and_still_prepares_the_text(frontend, monkeypatch):
    pytest.importorskip("torch")
    from jyutvoice.text import text_processor
    from jyutvoice.utils import onnx_infer

    seen = []

    def fake_normalise(text, lang="yue"):
        seen.append(text)
        return text.replace("5蚊", "五蚊")

    monkeypatch.setattr(text_processor, "normalize_text", fake_normalise)
    monkeypatch.setattr(onnx_infer, "_segmenter", lambda text: list(text))  # one character per word: a stand-in for pydips
    prepared = onnx_infer.prepare_text("我想講 nei5 hou2，仲有5蚊", "yue", "pydips", True, jyutping=True)
    assert seen == ["我想講", "，仲有5蚊"]  # the normaliser never sees a syllable, the text runs are stripped
    assert prepared.split() == ["我", "想", "講", "nei5", "hou2", "，", "仲", "有", "五", "蚊"]
    seen.clear()
    assert onnx_infer.prepare_text("我想講 nei5 hou2", "yue", "pydips", False, jyutping=True).split() == ["我", "想", "講", "nei5", "hou2"]  # normalize=False reaches the runs too
    assert seen == []
    # the option off, or no syllable in the text: the old behaviour, whole text normalised at once
    for text, flag in [("我想講 nei5 hou2", False), ("我想講 hello", True)]:
        seen.clear()
        onnx_infer.prepare_text(text, "yue", "pydips", True, jyutping=flag)
        assert seen == [text]
