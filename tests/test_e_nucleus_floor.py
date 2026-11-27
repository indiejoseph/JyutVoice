import numpy as np

from jyutvoice.text.symbols import symbols
from jyutvoice.utils.onnx_synth import e_nucleus_indices


def arrays(syllables):
    """[[(symbol, syllable_pos)...], ...] -> x, tone, syllable_pos with a blank (id 0, tone 0) between and around the tokens, like text_tokens(add_blank=True)."""
    x, tone, sp = [0], [0], [0]
    for syl in syllables:
        for s, p in syl:
            x += [symbols.index(s), 0]
            tone += [3, 0]
            sp += [p, 0]
    return np.array(x), np.array(tone), np.array(sp)


def idx_of(x, k):  # position of the k-th non-blank token
    return [i for i, v in enumerate(x) if v != 0][k]


def test_finds_e_before_ng_and_k():
    x, tone, sp = arrays([[("z", 1), ("e", 2), ("ng", 3)], [("z", 1), ("e", 2), ("k", 3)]])
    assert e_nucleus_indices(x, tone, sp) == [idx_of(x, 1), idx_of(x, 4)]


def test_other_vowels_and_codas_are_left_alone():
    x, tone, sp = arrays([[("z", 1), ("i", 2), ("ng", 3)], [("s", 1), ("e", 2)], [("s", 1), ("e", 2), ("i", 3)], [("h", 1), ("aa", 2), ("ng", 3)]])
    assert e_nucleus_indices(x, tone, sp) == []


def test_syllable_without_onset_and_punctuation_between():
    x, tone, sp = arrays([[("e", 1), ("ng", 2)]])
    assert e_nucleus_indices(x, tone, sp) == [idx_of(x, 0)]
    x = np.concatenate([x, [symbols.index(","), 0]])
    tone = np.concatenate([tone, [0, 0]])
    sp = np.concatenate([sp, [1, 0]])
    assert e_nucleus_indices(x, tone, sp) == [idx_of(x, 0)]
