"""Text units of a g2p result: one string per `word2ph` entry (pads and English word separators included) and the unit of every phone position.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_prosody_units.py
"""
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from jyutvoice.prosody.units import position_units, unit_strings  # noqa: E402

PUNCT = list(",.!?…")


def fake_en(text):
    """English g2p stand-in: words and marks apart, a separator between neighbours (what en g2p's word2ph does)."""
    out = []
    for w in text.replace(",", " , ").replace(".", " . ").split():
        out.append(w)
    return out


def test_cantonese_text_gives_one_unit_per_character_with_pads_around():
    u = unit_strings("你好,今日天氣好好!", PUNCT, en_words=fake_en)
    assert u == ["", "你", "好", ",", "今", "日", "天", "氣", "好", "好", "!", ""]


def test_spaces_between_segmented_words_are_not_units():
    u = unit_strings("我哋 去 飲茶 .", PUNCT, en_words=fake_en)
    assert u == ["", "我", "哋", "去", "飲", "茶", ".", ""]


def test_english_words_are_units_with_a_separator_between_them():
    u = unit_strings("Hello , nice to meet you .", PUNCT, en_words=fake_en)
    assert u == ["", "Hello", "_", ",", "_", "nice", "_", "to", "_", "meet", "_", "you", "_", ".", ""]


def test_code_mixed_text_joins_the_groups_in_order():
    u = unit_strings("我哋 book 咗 Zoom meeting , 好 happy .", PUNCT, en_words=fake_en)
    assert u[0] == "" and u[-1] == ""
    body = u[1:-1]
    assert body[:2] == ["我", "哋"]
    assert "book" in body and "Zoom" in body and "meeting" in body and "happy" in body
    assert body.index("咗") == body.index("book") + 1  # no separator between groups, only inside an English run
    assert body.index("Zoom") < body.index("meeting") and body[body.index("Zoom") + 1] == "_"


def test_position_units_without_blanks_repeats_each_unit_over_its_phones():
    w2p = [1, 2, 3, 1, 1]
    pos = position_units(w2p, sum(w2p))
    assert pos.tolist() == [0, 1, 1, 2, 2, 2, 3, 4]


def test_position_units_with_blanks_follows_bert_vits2_layout():
    w2p = [1, 2, 3, 1, 1]
    n = sum(w2p)
    pos = position_units(w2p, 2 * n + 1)
    assert len(pos) == 2 * n + 1
    assert pos[0] == 0 and pos[-1] == 4  # leading blank belongs to the leading pad, trailing one to the last unit
    assert pos[:3].tolist() == [0, 0, 0] and pos[3] == 1  # [blank, pad, blank] are the pad's; a blank after a phone takes that phone's unit
    assert (pos[1:] >= pos[:-1]).all()  # monotonic
    assert torch.bincount(pos).tolist() == [3, 4, 6, 2, 2]  # 2 * count (+1 for the first)


def test_position_units_rejects_a_length_that_fits_neither_layout():
    with pytest.raises(ValueError):
        position_units([1, 2, 1], 5)


def test_real_g2p_unit_count_matches_word2ph():
    pytest.importorskip("pycantonese")
    pytest.importorskip("ToJyutping")
    from jyutvoice.text.cleaners import clean_text

    for text in ["你好，今日天氣好好！", "我哋 book 咗 Zoom meeting, 好 happy。", "Hello, nice to meet you."]:
        lang = "en" if text.startswith("Hello") else "yue"
        norm, _, _, _, _, _, w2p = clean_text(text, lang=lang, padding=True, return_word2ph=True)
        assert len(unit_strings(norm, PUNCT_REAL(), lang=lang)) == len(w2p), (norm, w2p)


def PUNCT_REAL():
    from jyutvoice.text.symbols import punctuations

    return list(punctuations)
