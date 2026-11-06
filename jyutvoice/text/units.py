"""The text units of a g2p result: one string per `word2ph` entry (a Chinese character or mark, an English word, the `_` separator between English words, and a pad at each end).

`unit_strings` rebuilds them by following the same splitting `jyutvoice.text.script_split.mixed_g2p` does, so `unit_strings(...)[i]` is the text of `word2ph[i]`. Used by the
semantic-prosody code (jyutvoice.prosody.units maps phone positions to these units) and by the text-to-Jyutping endpoint (jyutvoice.text.jyutping_output).
"""
from typing import Callable, List, Optional, Sequence

from jyutvoice.text.script_split import group_units, has_latin, tokenize

SEPARATOR = "_"


def default_en_words(text: str) -> List[str]:
    """The words the English g2p works on for `text` (marks are words of their own); needs the English g2p's dependencies."""
    from jyutvoice.text.english.g2p import _g2p, text_normalize

    return [w for w, _ in _g2p(text_normalize(text))]


def unit_strings(
    norm_text: str,
    punct: Sequence[str],
    lang: str = "yue",
    en_words: Optional[Callable[[str], List[str]]] = None,
) -> List[str]:
    """One string per `word2ph` entry of `clean_text(norm_text's source, lang)`: "" for the two pads, "_" for an English word separator, the
    character (Chinese) or the word (English) otherwise. `norm_text` is `clean_text`'s normalised text; `en_words` splits an English run into
    the words the English g2p sees (default: the real tokenizer)."""
    en_words = en_words or default_en_words
    if lang == "en":
        groups = [("en", [norm_text])]
    elif lang == "multilingual" or (lang in ("yue", "zh") and has_latin(norm_text)):  # the code-mixed path of clean_text
        groups = group_units(tokenize(norm_text, list(punct)))
    else:
        groups = [("zh", [norm_text])]
    units = [""]
    for kind, words in groups:
        text = " ".join(words)
        if kind == "zh":
            units += [c for c in text if not c.isspace()]
            continue
        parts = en_words(text)
        for i, w in enumerate(parts):
            units.append(w)
            if i != len(parts) - 1:
                units.append(SEPARATOR)
    units.append("")
    return units
