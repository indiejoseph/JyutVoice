"""SSML input: a document -> the runs of speech and the pauses the synthesiser is given. Pure (standard library and the Jyutping inventory), so it is tested without models.

Supported, and what each does here (the subset of https://www.w3.org/TR/speech-synthesis11/ that this model can act on; every other tag or attribute is a 400 that names it,
because a tag that was silently ignored would look like a bug in the model):

    <speak>                         optional root; its attributes (version, xml:lang, xmlns) are ignored
    <break time="500ms|1.5s"/>      silence of that length (at most MAX_BREAK_MS, and MAX_TOTAL_MS for the document); or strength="none|x-weak|weak|medium|strong|x-strong"
                                    (a fixed pause: BREAK_STRENGTH_MS); `time` wins over `strength`; no attribute is medium
    <p>, <s>                        a sentence boundary (the text on either side is synthesised as separate sentences)
    <phoneme alphabet="jyutping" ph="zyu3 ji3">注意</phoneme>
                                    the wrapped text is replaced by those syllables, read as typed Jyutping (jyutvoice.text.jyutping_input); only whole syllables, only
                                    the jyutping alphabet (the SoulX-Podcast API also takes cmu and pinyin, this model has no phones for them)
    <sub alias="香港">HK</sub>      the alias is read instead of the text
    <say-as interpret-as="digits|telephone|cardinal|number">
                                    digits / telephone: every digit read one by one (a telephone number may also hold + - ( ) and spaces); cardinal / number: the normal reading
    <prosody rate="slow|80%|+20%|1.5" volume="soft|-6dB">
                                    speaking rate (a factor of normal speed, 0.25-4) and gain (dB, at most 24 either way); they nest (rates multiply, gains add). Not pitch,
                                    range or contour: the intonation is the model's own (ProsodyCFM)

A document is a list of `Speech` (text with the rate and gain it is spoken with) and `Pause` (silence, in milliseconds) in order. Neighbouring text with the same rate and
gain is one run, so that sentences are cut and packed as usual; a pause or a change of rate or gain ends it. White space is collapsed as XML says it may be, and `<p>` / `<s>`
become line breaks, which the API's sentence splitter reads as sentence ends.
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Union
from xml.etree import ElementTree as ET

from jyutvoice.text.jyutping_input import is_syllable

MIN_RATE, MAX_RATE = 0.25, 4.0  # the same range as the `speed` of a request
MAX_VOLUME_DB = 24.0
MAX_BREAK_MS = 10_000  # one <break>
MAX_TOTAL_MS = 60_000  # all of a document's breaks: silence costs no synthesis, but it is memory and bandwidth
MAX_DEPTH = 20  # nesting of elements; the document is limited in size anyway, this keeps the recursion shallow

SUPPORTED_TAGS = ("break", "p", "phoneme", "prosody", "s", "say-as", "speak", "sub")
BREAK_STRENGTH_MS = {"none": 0, "x-weak": 100, "weak": 200, "medium": 400, "strong": 700, "x-strong": 1000}  # a comma is about 200-300 ms of pause in the model's speech
RATE_WORDS = {"x-slow": 0.5, "slow": 0.75, "medium": 1.0, "default": 1.0, "fast": 1.25, "x-fast": 1.5}
VOLUME_WORDS = {"x-soft": -12.0, "soft": -6.0, "medium": 0.0, "default": 0.0, "loud": 6.0, "x-loud": 12.0}
DIGIT_SYLLABLES = {"0": "ling4", "1": "jat1", "2": "ji6", "3": "saam1", "4": "sei3", "5": "ng5", "6": "luk6", "7": "cat1", "8": "baat3", "9": "gau2"}
PLUS_SYLLABLE = "gaa1"  # `+` in a telephone number is read 加
SAY_AS = ("digits", "telephone", "cardinal", "number")
ATTRIBUTES = {"break": ("time", "strength"), "p": (), "s": (), "phoneme": ("alphabet", "ph"), "sub": ("alias",), "say-as": ("interpret-as",), "prosody": ("rate", "volume")}
UNSUPPORTED_PROSODY = ("pitch", "range", "contour")
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"

_TAG = re.compile(r"<\s*(?:speak|phoneme|break|prosody|say-as|sub)\b")
_XML_DECLARATION = re.compile(r"^\s*<\?xml[^>]*\?>")
_TIME = re.compile(r"(\d+(?:\.\d+)?)(ms|s)")
_RATE = re.compile(r"([+-]?)(\d+(?:\.\d+)?)(%?)")
_DB = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*dB", re.IGNORECASE)


class SSMLError(ValueError):
    """The document is not SSML this server can read (the API answers 400 with the message)."""


@dataclass(frozen=True)
class Speech:
    text: str
    rate: float = 1.0  # speed factor, 1.0 = as the request says
    volume_db: float = 0.0


@dataclass(frozen=True)
class Pause:
    ms: int


def is_ssml(text: str) -> bool:
    """Does `text` hold SSML elements (`<speak`, `<phoneme`, `<break`, `<prosody`, `<say-as`, `<sub`)? `<p>` and `<s>` alone do not count: they are too likely to be ordinary text."""
    return _TAG.search(text) is not None


def _local(name: str) -> str:
    return name.rsplit("}", 1)[-1]


def _break_ms(attrs: Dict[str, str]) -> int:
    if "time" in attrs:
        value = attrs["time"].strip()
        m = _TIME.fullmatch(value)
        if not m:
            raise SSMLError(f"<break> time {value!r} is not a length of time: a number followed by s or ms, such as 500ms or 1.5s")
        return round(float(m.group(1)) * (1 if m.group(2) == "ms" else 1000))
    strength = attrs.get("strength", "medium").strip()
    if strength not in BREAK_STRENGTH_MS:
        raise SSMLError(f"unknown <break> strength {strength!r} (one of {', '.join(BREAK_STRENGTH_MS)})")
    return BREAK_STRENGTH_MS[strength]


def _rate(value: str) -> float:
    value = value.strip()
    if value in RATE_WORDS:
        return RATE_WORDS[value]
    m = _RATE.fullmatch(value)
    if not m or (m.group(1) and not m.group(3)):
        raise SSMLError(f"prosody rate {value!r} is not a rate: {', '.join(RATE_WORDS)}, a percentage (80%, +20%, -25%) or a factor (1.5)")
    sign, number, percent = m.group(1), float(m.group(2)), m.group(3)
    if not percent:
        return number
    return 1 + number / 100 if sign == "+" else 1 - number / 100 if sign == "-" else number / 100


def _volume(value: str) -> float:
    value = value.strip()
    if value in VOLUME_WORDS:
        return VOLUME_WORDS[value]
    m = _DB.fullmatch(value)
    if not m:
        raise SSMLError(f"prosody volume {value!r} is not a volume: {', '.join(VOLUME_WORDS)}, or a gain in dB (+6dB, -3dB)")
    return float(m.group(1))


class _Reader:
    def __init__(self, max_break_ms: int, max_total_ms: int):
        self.max_break_ms, self.max_total_ms = max_break_ms, max_total_ms
        self.total_ms = 0
        self.events: List[Union[Pause, tuple]] = []  # Pause, or (text piece, rate, volume_db)

    def add(self, piece: Optional[str], rate: float, volume: float, collapse: bool = True) -> None:
        if piece:
            self.events.append((re.sub(r"\s+", " ", piece) if collapse else piece, rate, volume))

    def content(self, el, rate: float, volume: float, depth: int) -> None:
        """The text and children of `el`, with the rate and gain in force inside it."""
        if depth > MAX_DEPTH:
            raise SSMLError(f"SSML is nested more than {MAX_DEPTH} elements deep")
        self.add(el.text, rate, volume)
        for child in el:
            self.element(child, rate, volume, depth + 1)
            self.add(child.tail, rate, volume)

    def element(self, el, rate: float, volume: float, depth: int) -> None:
        tag = _local(el.tag)
        if tag == "speak":
            raise SSMLError("<speak> has to be the outermost element, around all of the text")
        if tag not in ATTRIBUTES:
            raise SSMLError(f"unsupported SSML tag <{tag}> (supported: {', '.join(SUPPORTED_TAGS)})")
        attrs: Dict[str, str] = {}
        for key, value in el.attrib.items():
            if key == _XML_LANG:
                continue  # the front end is always Cantonese, with English words read as English
            name = _local(key)
            if tag == "prosody" and name in UNSUPPORTED_PROSODY:
                raise SSMLError(f"<prosody {name}> is not supported: the pitch of the speech is the model's own (the rate and volume attributes are)")
            if name not in ATTRIBUTES[tag]:
                raise SSMLError(f"unsupported attribute {name} on <{tag}> (supported: {', '.join(ATTRIBUTES[tag]) or 'none'})")
            attrs[name] = value
        getattr(self, "_" + tag.replace("-", "_"))(el, attrs, rate, volume, depth)

    def _break(self, el, attrs, rate, volume, depth) -> None:
        if len(el) or (el.text or "").strip():
            raise SSMLError("<break> takes no content")
        ms = _break_ms(attrs)
        if ms > self.max_break_ms:
            raise SSMLError(f"a <break> longer than {self.max_break_ms / 1000:g} s is not allowed (asked for {ms / 1000:g} s)")
        self.total_ms += ms
        if self.total_ms > self.max_total_ms:
            raise SSMLError(f"the breaks add up to more than {self.max_total_ms / 1000:g} s in total")
        if ms:
            self.events.append(Pause(ms))

    def _sentence(self, el, attrs, rate, volume, depth) -> None:
        self.add("\n", rate, volume, collapse=False)
        self.content(el, rate, volume, depth)
        self.add("\n", rate, volume, collapse=False)

    _p = _s = _sentence

    def _phoneme(self, el, attrs, rate, volume, depth) -> None:
        alphabet, ph = attrs.get("alphabet"), attrs.get("ph")
        if alphabet is None:
            raise SSMLError("<phoneme> needs an alphabet attribute: alphabet=\"jyutping\"")
        if alphabet != "jyutping":
            raise SSMLError(f"<phoneme> alphabet {alphabet!r} is not supported: only jyutping")
        syllables = (ph or "").split()
        if not syllables:
            raise SSMLError("<phoneme> needs a ph attribute: Jyutping syllables, such as ph=\"zyu3 ji3\"")
        for token in syllables:
            if not is_syllable(token):
                raise SSMLError(f"<phoneme> ph: {token!r} is not a Jyutping syllable (a lower-case syllable with its tone digit 1-6, such as nei5; whole syllables only)")
        self.add(" " + " ".join(syllables) + " ", rate, volume)  # the wrapped text is not read

    def _sub(self, el, attrs, rate, volume, depth) -> None:
        if "alias" not in attrs:
            raise SSMLError("<sub> needs an alias attribute: the text to read instead")
        self.add(attrs["alias"], rate, volume)

    def _say_as(self, el, attrs, rate, volume, depth) -> None:
        kind = attrs.get("interpret-as")
        if kind is None:
            raise SSMLError(f"<say-as> needs an interpret-as attribute ({', '.join(SAY_AS)})")
        if kind not in SAY_AS:
            raise SSMLError(f"unsupported interpret-as {kind!r} in <say-as> (supported: {', '.join(SAY_AS)})")
        content = "".join(el.itertext())
        if kind in ("cardinal", "number"):
            self.add(content, rate, volume)
            return
        syllables = []
        for ch in content:
            if ch.isspace() or (kind == "telephone" and ch in "-()"):
                continue
            if ch in DIGIT_SYLLABLES:
                syllables.append(DIGIT_SYLLABLES[ch])
            elif kind == "telephone" and ch == "+":
                syllables.append(PLUS_SYLLABLE)
            else:
                allowed = "the digits 0-9, and + - ( ) in a telephone number" if kind == "telephone" else "the digits 0-9"
                raise SSMLError(f"<say-as interpret-as=\"{kind}\"> reads {allowed} only: {ch!r} is not one")
        self.add(" " + " ".join(syllables) + " ", rate, volume)

    def _prosody(self, el, attrs, rate, volume, depth) -> None:
        if "rate" in attrs:
            rate *= _rate(attrs["rate"])
            if not MIN_RATE <= rate <= MAX_RATE:
                raise SSMLError(f"prosody rate {attrs['rate']!r} makes the speech {rate:g} times as fast as normal: it has to stay between {MIN_RATE:g} and {MAX_RATE:g}")
        if "volume" in attrs:
            volume += _volume(attrs["volume"])
            if abs(volume) > MAX_VOLUME_DB:
                raise SSMLError(f"prosody volume {attrs['volume']!r} makes the gain {volume:+g} dB: it has to stay within {MAX_VOLUME_DB:g} dB")
        self.content(el, rate, volume, depth)


def _tidy(text: str) -> str:
    """A run's text: single spaces, one line break wherever a `<p>` or `<s>` began or ended, no white space at the ends."""
    text = re.sub(r" {2,}", " ", text)
    return re.sub(r" *\n[ \n]*", "\n", text).strip()


def parse_ssml(text: str, max_break_ms: int = MAX_BREAK_MS, max_total_ms: int = MAX_TOTAL_MS) -> List[Union[Speech, Pause]]:
    """An SSML document (the `<speak>` root is optional) -> its `Speech` runs and `Pause`s in order; raises `SSMLError` for anything this server cannot read."""
    body = _XML_DECLARATION.sub("", text, count=1)
    if "<!DOCTYPE" in body or "<!ENTITY" in body:
        raise SSMLError("DOCTYPE and entity declarations are not allowed in SSML")
    try:
        root = ET.fromstring(f"<__root__>{body}</__root__>")
    except ET.ParseError as e:
        raise SSMLError(f"malformed SSML: {e}") from e
    children = list(root)
    if len(children) == 1 and _local(children[0].tag) == "speak" and not (root.text or "").strip() and not (children[0].tail or "").strip():
        root = children[0]  # the <speak> root, the only thing in the document
    reader = _Reader(max_break_ms, max_total_ms)
    reader.content(root, 1.0, 0.0, 0)

    items: List[Union[Speech, Pause]] = []
    pieces: List[str] = []
    state = None

    def close_run() -> None:
        text = _tidy("".join(pieces))
        if text:
            items.append(Speech(text, state[0], state[1]))
        pieces.clear()

    for event in reader.events:
        if isinstance(event, Pause):
            close_run()
            if items and isinstance(items[-1], Pause):
                items[-1] = Pause(items[-1].ms + event.ms)
            else:
                items.append(event)
            state = None
            continue
        piece, rate, volume = event
        if state is not None and state != (rate, volume):
            close_run()
        state = (rate, volume)
        pieces.append(piece)
    close_run()
    return items


def plain_text(items: List[Union[Speech, Pause]]) -> str:
    """The speech of a parsed document as one string (runs separated by a space), without pauses, rates or gains: what to show readings for."""
    return " ".join(item.text for item in items if isinstance(item, Speech))
