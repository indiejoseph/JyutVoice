"""Jyutping typed into the text: which tokens are syllables, how a text splits into text and syllable runs, and the g2p of a run of syllables.

A TTS input may mix Cantonese words (and English) with explicit Jyutping, `我想講 nei5 hou2 ，`: the syllables are used as written, the rest goes through the usual front end
(normalisation, segmentation, g2p). Opt-in (`clean_text(..., jyutping=True)`): the data builders and training never look for syllables, so a corpus word like `mp3` or `a4` keeps its
old reading.

A syllable is exactly one lower-case Jyutping syllable with its tone digit: an initial (or none), a final from the standard inventory, tone 1-6, tones 1, 3 and 6 only on the
finals that end in p, t or k. The check is the inventory, not a dictionary: it accepts a few syllables nobody says and rejects the English tokens that look like one
(`mp3`, `ps5`, `wifi6`, `a4`). Several syllables joined by single underscores (`e1_lan2`) are one multi-syllable word: the phones of the syllables apart, but the
word boundary labels (Begin..End) of a segmented word, so the prosody matches one word instead of several one-character words. Pure functions; `jyutping_g2p` imports
the Cantonese g2p when it is called.
"""
import re
from typing import Callable, List, Optional, Sequence, Tuple

INITIALS = ("ng", "gw", "kw", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "w", "z", "c", "s", "j")
FINALS = frozenset(
    "aa aai aau aam aan aang aap aat aak ai au am an ang ap at ak e ei eu em eng ep ek i iu im in ing ip it ik o oi ou on ong ot ok u ui un ung ut uk "
    "oe oeng oek eoi eon eot yu yun yut m ng".split()
)
_SYLLABIC = ("m", "ng")  # a syllable of its own: no initial, or h (hm4, hng6)
_STOPS = "ptk"
_SYLLABLE = re.compile(r"^([a-z]+)([1-6])$")

# a syllable stands alone: not inside a longer token (wi-fi6, x-nei5, nei5x, 5nei5, don't2, a/hou2) and not glued to a number
_TOKEN = re.compile(r"(?<![A-Za-z0-9\-'’&/$£€%])[a-z]+[1-6](?![A-Za-z0-9\-'’&/$£€%])")
# a grouped word first (e1_lan2), else a single syllable: the group alternative must come first at each position
_COMBINED = re.compile(
    r"(?<![A-Za-z0-9\-'’&/$£€%])(?:[a-z]+[1-6]_)+[a-z]+[1-6](?![A-Za-z0-9\-'’&/$£€%])"
    r"|(?<![A-Za-z0-9\-'’&/$£€%])[a-z]+[1-6](?![A-Za-z0-9\-'’&/$£€%])"
)


def is_syllable(token: str) -> bool:
    m = _SYLLABLE.match(token) if isinstance(token, str) else None
    if not m:
        return False
    body, tone = m.group(1), int(m.group(2))
    if body[-1] in _STOPS and tone not in (1, 3, 6):
        return False
    if body in FINALS and body not in _SYLLABIC:
        return True  # no initial
    for initial in ("",) + INITIALS:
        if not body.startswith(initial):
            continue
        final = body[len(initial) :]
        if final in _SYLLABIC and initial in ("", "h"):
            return True
        if initial and final in FINALS and final not in _SYLLABIC:
            return True
    return False


def split_runs(text: str, is_syllable: Callable[[str], bool] = is_syllable) -> List[Tuple[str, object]]:
    """`text` -> [("text", str) | ("jyutping", [syllable, ...])] in order. Syllables separated by white space only form one run; the text keeps its own white space and marks.
    An element with single underscores (`e1_lan2`) is one grouped word of several syllables (see `jyutping_g2p`); a span whose parts are not all syllables reads as before."""
    runs: List[Tuple[str, object]] = []
    pos = 0

    def add_text(s: str) -> None:
        if s:
            runs.append(("text", s))

    def add_syllable(el: str, start: int) -> None:
        nonlocal pos
        between = text[pos:start]
        if runs and runs[-1][0] == "jyutping" and not between.strip():
            runs[-1][1].append(el)
        else:
            add_text(between)
            runs.append(("jyutping", [el]))
        pos = start + len(el)

    for m in _COMBINED.finditer(text):
        tok = m.group()
        if "_" in tok:
            parts = tok.split("_")
            if all(is_syllable(p) for p in parts):
                add_syllable(tok, m.start())
                continue
            for ms in _TOKEN.finditer(tok):  # not all parts are syllables: singles, exactly as before
                if not is_syllable(ms.group()):
                    continue
                add_syllable(ms.group(), m.start() + ms.start())
            continue
        if not is_syllable(tok):
            continue
        add_syllable(tok, m.end() - len(tok))
    add_text(text[pos:])
    return runs


def only_jyutping(runs: Sequence[Tuple[str, object]]) -> bool:
    """True when nothing but syllables, marks and white space is left in the text runs."""
    return all(kind == "jyutping" or not any(c.isalnum() for c in value) for kind, value in runs)


def first_foreign_token(runs: Sequence[Tuple[str, object]]) -> Optional[str]:
    """The first word of a text run that is not a mark (marks stripped from its ends), None when `only_jyutping`."""
    for kind, value in runs:
        if kind == "jyutping":
            continue
        for word in value.split():
            if any(c.isalnum() for c in word):
                return re.sub(r"^[^\w]+|[^\w]+$", "", word)
    return None


# Romanised Cantonese slang typed without tone digits: ToJyutping never sees it (it is not Chinese) and the English g2p would read it as English.
# Whole words only, any capitalisation; already-toned forms (`kam5`) are left alone.
SLANG_JYUTPING = {
    "kam": "kem5",  # 冚 / 襟: 咁 kam (as in "好 kam")
    "hea": "he3",  # hea (as in "好 hea")
}
_SLANG = re.compile(r"\b(" + "|".join(sorted(SLANG_JYUTPING)) + r")\b", re.IGNORECASE)
_SLANG_HYPHEN = re.compile(r"\b(" + "|".join(sorted(SLANG_JYUTPING)) + r")-(" + "|".join(sorted(SLANG_JYUTPING)) + r")\b", re.IGNORECASE)


def apply_slang(text: str) -> str:
    """Slang words in `text` -> the Jyutping syllables they stand for, so the typed-syllable path (`split_runs`) reads them as written instead of as English."""
    while True:  # hea-hea-hea -> hea hea hea (a hyphen glues syllables together for split_runs, so it must go)
        text, n = _SLANG_HYPHEN.subn(r"\1 \2", text)
        if not n:
            break
    return _SLANG.sub(lambda m: SLANG_JYUTPING[m.group().lower()], text)


def jyutping_g2p(syllables: Sequence[str], padding: bool = True):
    """Syllables -> (phones, tones, word2ph, word_pos, syllable_pos, lang_ids) like the g2ps of jyutvoice.text: the same initial / nucleus / coda phones the Cantonese g2p
    makes from a reading, every syllable a one-character word, all Cantonese. An element with single underscores (`e1_lan2`, kept as one element by `split_runs`) is one
    word of several syllables: the phones of the syllables apart, with the Begin..End word boundary labels of a segmented word (1 / 1 3 / 1 2.. 3)."""
    from jyutvoice.text.cantonese.g2p import jyutping_to_onsets_nucleuses_codas_tones

    groups = [s.split("_") for s in syllables]
    flat = [p for g in groups for p in g]
    phones, tones, word2ph, syllable_pos = jyutping_to_onsets_nucleuses_codas_tones(flat)
    word_pos, lang_ids = [], []
    i = 0
    for g in groups:
        n = len(g)
        labels = [1] if n == 1 else ([1, 3] if n == 2 else [1] + [2] * (n - 2) + [3])
        for lab, c in zip(labels, word2ph[i : i + n]):
            word_pos.extend([lab] * c)
        lang_ids.extend([0] * sum(word2ph[i : i + n]))
        i += n
    if padding:
        phones, tones = ["_"] + phones + ["_"], [0] + tones + [0]
        word2ph, word_pos = [1] + word2ph + [1], [0] + word_pos + [0]
        syllable_pos, lang_ids = [0] + syllable_pos + [0], [0] + lang_ids + [0]
    return phones, tones, word2ph, word_pos, syllable_pos, lang_ids
