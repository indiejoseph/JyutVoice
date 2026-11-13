"""Event tags in the input text (docs/control-tags.md): `<laugh>`, `<throat>`, ... mark where a short non-speech sound goes. They are NOT read by the text encoder: the text is cut at
every tag into runs of speech, and the tag becomes an `Event` between two runs; jyutvoice.utils.event_library gives the frames that are put into the acoustic features at that place
(jyutvoice.utils.onnx_infer.insert_events). A text without a tag comes back as one run, unchanged."""
import re
from dataclasses import dataclass
from typing import List, Union

from jyutvoice.text.symbols import EVENT_TAGS

EVENT_RE = re.compile(r"<(%s)>" % "|".join(EVENT_TAGS))


@dataclass(frozen=True)
class Event:
    tag: str  # "laugh", "throat", ...


def has_events(text: str) -> bool:
    return "<" in text and EVENT_RE.search(text) is not None


def split_events(text: str) -> List[Union[str, Event]]:
    """`"你好， <laugh> 我係阿明"` -> ["你好， ", Event("laugh"), " 我係阿明"]. Empty runs are dropped; adjacent tags stay separate events."""
    out: List[Union[str, Event]] = []
    last = 0
    for m in EVENT_RE.finditer(text):
        if text[last : m.start()].strip():
            out.append(text[last : m.start()])
        out.append(Event(m.group(1)))
        last = m.end()
    if text[last:].strip():
        out.append(text[last:])
    return out
