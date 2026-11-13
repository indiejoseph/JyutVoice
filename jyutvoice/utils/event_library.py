"""A small library of REAL event sounds (laugh, throat clear, ...) as flow-encoder frames (`decoder_h`, 50 Hz, 80 channels), put into the features of a sentence at an event tag
(docs/control-tags.md section 6.1: inserting a real event was heard as good for laugh 10/10 and 8/8, throat clear 4/10 with a high AST score; the model making the sound itself 0/13).

Layout of a library directory: `library.json` ({"format": 1, "events": [{"tag", "key", "frames", "source", ...}]}) and `library.npz` (float16 arrays, one per key). Built by
scripts/build_event_library.py from events that were found in real audio; every event keeps where it came from, so a source can be removed.
"""
import json
import os
from typing import Dict, List, Optional

import numpy as np

FORMAT = 1


class EventLibrary:
    def __init__(self, directory: str):
        with open(os.path.join(directory, "library.json"), encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("format") != FORMAT:
            raise ValueError(f"{directory}/library.json has format {meta.get('format')!r}; this code reads format {FORMAT}")
        arrays = np.load(os.path.join(directory, "library.npz"))
        self.events: Dict[str, List[np.ndarray]] = {}
        self.meta: Dict[str, List[dict]] = {}
        for e in meta["events"]:
            frames = arrays[e["key"]]
            if frames.ndim != 2 or frames.shape[1] != 80 or frames.shape[0] != e["frames"]:
                raise ValueError(f"event {e['key']}: expected (frames, 80), got {frames.shape}")
            self.events.setdefault(e["tag"], []).append(frames)
            self.meta.setdefault(e["tag"], []).append(e)

    @classmethod
    def maybe_load(cls, directory: Optional[str]) -> Optional["EventLibrary"]:
        return cls(directory) if directory and os.path.exists(os.path.join(directory, "library.json")) else None

    @property
    def tags(self) -> List[str]:
        return sorted(self.events)

    def pick(self, tag: str, rng: np.random.Generator) -> np.ndarray:
        """One event of `tag`, chosen at random: (T, 80) float32."""
        if tag not in self.events:
            raise ValueError(f"no <{tag}> sound in this model's event library (it has: {', '.join(self.tags) or 'nothing'})")
        pool = self.events[tag]
        return pool[int(rng.integers(len(pool)))].astype(np.float32)
