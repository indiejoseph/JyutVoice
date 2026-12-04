"""Text to Jyutping: the readings the TTS front end gives a (prepared) text, one token per Chinese character, English word, typed syllable or mark.

The text is the output of `jyutvoice.utils.onnx_infer.prepare_text(..., jyutping=True)`: normalised, word-segmented (the segmentation sets the polyphone context), Jyutping syllables typed
in it kept as words of their own. The readings are read off the phones `clean_text` makes, so they are exactly what the model is given (ToJyutping, the colloquial corrections,
the per-character overrides), not a second opinion. English words have no Jyutping: they come back as words, as the TTS reads them.
"""
from typing import Dict, List, Optional

from jyutvoice.text.cantonese import colloquial
from jyutvoice.text.cleaners import clean_text
from jyutvoice.text.jyutping_input import apply_slang, split_runs
from jyutvoice.text.symbols import punctuations
from jyutvoice.text.units import SEPARATOR, unit_strings


def _token(text: str, kind: str, jyutping: Optional[str] = None) -> Dict[str, Optional[str]]:
    return {"text": text, "kind": kind, "jyutping": jyutping}


def _run_readings(run: str, lang: str) -> List[dict]:
    norm, phones, tones, _, _, lang_ids, word2ph = clean_text(run, lang=lang, padding=False, return_word2ph=True)
    units = unit_strings(norm, punctuations, lang)[1:-1]  # one per word2ph entry; the two pads are not in an unpadded g2p result
    if len(units) != len(word2ph):
        raise ValueError(f"cannot line the text units up with the phones: {len(units)} units, {len(word2ph)} g2p entries for {norm!r}")
    tokens, i = [], 0
    for unit, n in zip(units, word2ph):
        if unit == SEPARATOR:  # the English g2p's word separator, not text
            pass
        elif unit in punctuations:
            tokens.append(_token(unit, "mark"))
        elif lang_ids[i] == 0:  # a Chinese character: its phones are initial, nucleus, coda; the syllable is those and the tone
            tokens.append(_token(unit, "zh", "".join(phones[i : i + n]) + str(tones[i])))
        else:
            tokens.append(_token(unit, "en"))
        i += n
    return tokens


def text_readings(prepared: str, lang: str = "yue") -> List[dict]:
    """`prepared` -> [{"text", "kind", "jyutping"}]; kind is "zh" (jyutping = the reading), "jyutping" (a syllable typed in the text, kept), "en" (a word, no jyutping) or "mark"."""
    tokens: List[dict] = []
    runs = split_runs(apply_slang(prepared))
    for i, (kind, value) in enumerate(runs):
        if kind == "jyutping":
            tokens += [_token(s, "jyutping", s) for s in value]
        elif value.strip():
            run = _run_readings(value, lang)
            if i and runs[i - 1][0] == "jyutping" and colloquial.opens_with_title(value):  # as clean_text feeds it
                run[0]["jyutping"] = "taai2"
            tokens += run
    return tokens


def jyutping_string(tokens: List[dict]) -> str:
    """The tokens as one line that can be sent back to the TTS: syllables, English words and marks, separated by spaces."""
    return " ".join(t["jyutping"] if t["jyutping"] else t["text"] for t in tokens)
