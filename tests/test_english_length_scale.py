import numpy as np
import pytest

from jyutvoice.text import LANGUAGE_CODES
from jyutvoice.text.symbols import symbols
from jyutvoice.utils.onnx_synth import english_token_scale, frame_counts

EN, YUE = LANGUAGE_CODES["en"], LANGUAGE_CODES["yue"]


def seq(parts):
    """[(symbol, lang)...] -> x, lang with a blank (id 0, lang 0) between and around the tokens, like text_tokens(add_blank=True) for a code-mixed sentence."""
    x, lang = [0], [YUE]
    for s, g in parts:
        x += [symbols.index(s), 0]
        lang += [g, YUE]
    return np.array(x), np.array(lang)


def test_off_at_one():
    x, lang = seq([("z", EN), ("uw", EN)])
    assert english_token_scale(x, lang, 1.0) is None


def test_scales_english_tokens_and_the_blanks_between_them_only():
    # ng(yue) z uw m(en) l(yue) ,(yue)
    x, lang = seq([("ng", YUE), ("z", EN), ("uw", EN), ("m", EN), ("l", YUE), (",", YUE)])
    s = english_token_scale(x, lang, 1.5)
    # positions: 0 blank | 1 ng | 2 blank | 3 z | 4 blank | 5 uw | 6 blank | 7 m | 8 blank | 9 l | 10 blank | 11 , | 12 blank
    expected = np.ones(len(x), dtype=np.float32)
    expected[[3, 4, 5, 6, 7]] = 1.5  # the three English sounds and the two blanks inside the word; not the blanks at its edges (2 and 8)
    assert s.dtype == np.float32
    np.testing.assert_array_equal(s, expected)


def test_english_word_separator_is_english_but_a_cantonese_mark_is_not():
    # the English word separator is symbol "_" (id 0) with the English language id: it and the blanks around it are inside the English phrase
    x, lang = seq([("m", EN), ("_", EN), ("m", EN), ("iy", EN), (".", YUE)])
    s = english_token_scale(x, lang, 1.25)
    # positions: 0 blank | 1 m | 2 blank | 3 separator | 4 blank | 5 m | 6 blank | 7 iy | 8 blank | 9 mark | 10 blank
    assert (s[1:8] == np.float32(1.25)).all()  # m _ m iy and every blank between them
    assert s[0] == 1.0 and (s[8:] == 1.0).all()  # leading blank, then the blank at the phrase edge, the mark and the blank after it


def test_without_blanks():
    x = np.array([symbols.index("z"), symbols.index("uw"), symbols.index("l")])
    lang = np.array([EN, EN, YUE])
    np.testing.assert_array_equal(english_token_scale(x, lang, 2.0), np.array([2.0, 2.0, 1.0], dtype=np.float32))


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_rejects_a_scale_that_is_not_positive(bad):
    x, lang = seq([("z", EN)])
    with pytest.raises(ValueError):
        english_token_scale(x, lang, bad)


def test_frame_counts_unchanged_without_a_token_scale():
    w = np.array([[[2.0, 1.2, 3.0, 1.0, 4.4]]], dtype=np.float32)
    a, la = frame_counts(w, 1.15)
    b, lb = frame_counts(w, 1.15, None)
    np.testing.assert_array_equal(a, b)
    assert la == lb


def test_frame_counts_token_scale_lengthens_only_those_tokens():
    w = np.full((1, 1, 6), 4.0, dtype=np.float32)  # six tokens of 4 frames
    ts = np.array([1, 1, 1.5, 1.5, 1, 1], dtype=np.float32)
    counts, y_len = frame_counts(w, 1.0, ts)
    np.testing.assert_array_equal(counts, [4, 4, 6, 6, 4, 4])
    assert y_len == 28
    # the length scale multiplies on top of it
    counts2, y_len2 = frame_counts(w, 2.0, ts)
    np.testing.assert_array_equal(counts2, [8, 8, 12, 12, 8, 8])
    assert y_len2 == 56
