"""Word labels from an LLM: valence, arousal and emphasis of every word of a sentence, judged in context.

A byte-level BERT does not know that 唔好嬲 is negative and 好高興 positive (`diag` probes: antonyms are as close as synonyms), so the meaning has to come from a
model that reads text. The labeller is any OpenAI-compatible chat endpoint (a local vLLM serves it; nothing leaves the machine unless the URL says so).

The model segments the sentence itself and returns `[word, valence, arousal, emphasis]` per word; the words concatenated (spaces ignored) must spell the text
exactly, which `align_words` checks before the labels are broadcast to the text units (`jyutvoice.prosody.units`): a wrong answer is sent back with the error
and, after `max_tries`, dropped rather than guessed. Scales: valence -1..1, arousal 0..1, emphasis 0..1. Output is JSON lines, one record per row id, appended
as the rows finish, so a long run can be stopped and resumed.
"""
import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from jyutvoice.text.script_split import has_latin

SEPARATOR = "_"
_CANON = str.maketrans({"，": ",", "。": ".", "！": "!", "？": "?", "、": ",", "；": ";", "：": ":", "…": "..."})
_lock = threading.Lock()


class LabelError(ValueError):
    """The model's answer cannot be used (not JSON, wrong shape, does not spell the text)."""


def render_units(units: Sequence[str]) -> str:
    """The sentence as a reader writes it: characters run together, English words (and the marks after them) set apart by spaces."""
    out, space = "", False
    prev_latin = False
    for u in units:
        if u == "":
            continue
        if u == SEPARATOR:
            space = True
            continue
        latin = has_latin(u)
        if out and (space or latin or prev_latin) and not out.endswith(" "):
            out += " "
        out += u
        space, prev_latin = False, latin
    return out


SYSTEM = (
    "You annotate how a natural speaker would say a sentence of spoken Cantonese (English words may be mixed in).\n"
    "Split the sentence into words (one or several characters; keep every English word whole; a punctuation mark is a word of its own) and rate each word:\n"
    "- valence: -1 (very negative) to 1 (very positive), 0 neutral, judged in context (negation, sarcasm, 唔 + adjective flips the sign)\n"
    "- arousal: 0 (calm, flat) to 1 (excited, intense)\n"
    "- emphasis: 0 (unstressed) to 1 (the word a speaker would stress most in this sentence)\n"
    "Also give the overall valence and arousal of the sentence.\n"
    "Reply with JSON only, no explanation: "
    '{"utterance": {"valence": 0.0, "arousal": 0.0}, "words": [["word", valence, arousal, emphasis], ...]}\n'
    "The words joined together (spaces ignored) must spell the sentence exactly, mark for mark."
)

_EXAMPLES: List[Tuple[str, dict]] = [
    (
        "今日天氣好好,我哋一齊去飲茶!",
        {
            "utterance": {"valence": 0.7, "arousal": 0.55},
            "words": [["今日", 0.1, 0.3, 0.1], ["天氣", 0.2, 0.3, 0.1], ["好好", 0.7, 0.5, 0.4], [",", 0, 0, 0], ["我哋", 0.2, 0.4, 0.1], ["一齊", 0.3, 0.5, 0.2], ["去", 0.2, 0.4, 0.0], ["飲茶", 0.7, 0.6, 0.5], ["!", 0, 0.6, 0]],
        },
    ),
    (
        "我 book 咗 Zoom meeting,但係佢唔嚟,真係好嬲",
        {
            "utterance": {"valence": -0.6, "arousal": 0.7},
            "words": [["我", 0, 0.3, 0], ["book", 0, 0.3, 0.1], ["咗", 0, 0.3, 0], ["Zoom meeting", 0, 0.4, 0.3], [",", 0, 0, 0], ["但係", -0.2, 0.5, 0.2], ["佢", -0.2, 0.5, 0.2], ["唔嚟", -0.6, 0.6, 0.6], [",", 0, 0, 0], ["真係", -0.4, 0.7, 0.3], ["好嬲", -0.9, 0.9, 0.8]],
        },
    ),
]


def build_messages(text: str) -> List[Dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex_text, ex in _EXAMPLES:
        msgs.append({"role": "user", "content": f"Sentence: {ex_text}"})
        msgs.append({"role": "assistant", "content": json.dumps(ex, ensure_ascii=False)})
    msgs.append({"role": "user", "content": f"Sentence: {text}"})
    return msgs


def _number(v, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise LabelError(f"not a finite number: {v!r}")
    return float(min(hi, max(lo, v)))


def _word(item) -> Tuple[str, float, float, float]:
    if isinstance(item, dict):
        pick = lambda *keys: next((item[k] for k in keys if k in item), None)  # noqa: E731
        w, v, a, e = pick("w", "word", "text"), pick("v", "valence"), pick("a", "arousal"), pick("e", "emphasis")
    elif isinstance(item, (list, tuple)) and len(item) == 4:
        w, v, a, e = item
    else:
        raise LabelError(f"a word must be [word, valence, arousal, emphasis], got {item!r}")
    if not isinstance(w, str):
        raise LabelError(f"the word is not a string: {w!r}")
    return w, _number(v, -1.0, 1.0), _number(a, 0.0, 1.0), _number(e, 0.0, 1.0)


def _json_object(raw: str) -> dict:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    start = raw.find("{")
    if start < 0:
        raise LabelError("no JSON object in the answer")
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError as e:
        raise LabelError(f"invalid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise LabelError("the JSON is not an object")
    return obj


def parse_response(raw: str) -> Dict:
    """{"words": [(word, valence, arousal, emphasis)], "utterance": (valence, arousal) or None}; numbers are clamped to their scales."""
    obj = _json_object(raw)
    words = obj.get("words")
    if not isinstance(words, list) or not words:
        raise LabelError("`words` must be a non-empty list")
    parsed = [_word(item) for item in words]
    utt = obj.get("utterance")
    utterance = None
    if isinstance(utt, dict):
        try:
            utterance = (_number(utt.get("valence"), -1.0, 1.0), _number(utt.get("arousal"), 0.0, 1.0))
        except LabelError:
            utterance = None
    return {"words": parsed, "utterance": utterance}


def _canon(s: str) -> str:
    return "".join(s.translate(_CANON).split())


def align_words(words: Sequence[Tuple[str, float, float, float]], units: Sequence[str]) -> np.ndarray:
    """(len(units), 3) valence / arousal / emphasis per unit: every unit of a word gets the word's labels. Pads and English separators stay NaN. Raises
    LabelError when the words do not spell the text or a word boundary falls inside a unit (inside an English word)."""
    body = [(i, u) for i, u in enumerate(units) if u not in ("", SEPARATOR)]
    lens = [len(_canon(u)) for _, u in body]
    text = "".join(_canon(u) for _, u in body)
    spelled = "".join(_canon(w) for w, *_ in words)
    if spelled != text:
        raise LabelError(f"the words spell {spelled!r}, the sentence is {text!r}")
    ends = np.cumsum(lens)
    starts = ends - np.asarray(lens)
    first = {int(s): j for j, s in enumerate(starts)}
    last = {int(e): j for j, e in enumerate(ends)}
    lab = np.full((len(units), 3), np.nan, dtype=np.float32)
    pos = 0
    for w, v, a, e in words:
        n = len(_canon(w))
        if n == 0:
            continue
        if pos not in first or pos + n not in last:
            raise LabelError(f"the word {w!r} starts or ends inside a unit")
        for j in range(first[pos], last[pos + n] + 1):
            lab[body[j][0]] = (v, a, e)
        pos += n
    return lab


def label_units(units: Sequence[str], post: Callable[[List[Dict[str, str]]], str], max_tries: int = 3) -> Optional[Dict]:
    """Ask for the labels of one sentence; a wrong answer goes back to the model with the error. None for a sentence without words or when every try failed."""
    text = render_units(units)
    if not text:
        return None
    messages = build_messages(text)
    for _ in range(max_tries):
        raw = post(list(messages))
        try:
            parsed = parse_response(raw)
            return {"labels": align_words(parsed["words"], units), "utterance": parsed["utterance"], "words": parsed["words"]}
        except LabelError as err:
            messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": f"Error: {err}. Reply again with the corrected JSON only."}]
    return None


def make_post(base_url: str, model: str, api_key: Optional[str] = None, temperature: float = 0, max_tokens: int = 1024, timeout: float = 120.0,
              retries: int = 3, extra_body: Optional[dict] = None) -> Callable[[List[Dict[str, str]]], str]:
    """A `post(messages) -> text` for an OpenAI-compatible server (`base_url` ends in /v1). The key, if any, is sent as a Bearer token and never logged; transport
    errors and 5xx answers are retried with a growing pause. `extra_body` defaults to turning the reasoning trace off (a vLLM chat-template switch)."""
    url = base_url.rstrip("/") + "/chat/completions"
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if extra_body is None else extra_body

    def post(messages):
        body = json.dumps({"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, **extra}).encode()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=timeout) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == retries - 1:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == retries - 1:
                    raise
            time.sleep(2**attempt)

    return post


def encode_labels(lab: np.ndarray) -> List[Optional[List[float]]]:
    """(U, 3) with NaN rows -> JSON-safe: null for a unit without labels."""
    return [None if np.isnan(r).any() else [round(float(x), 3) for x in r] for r in lab]


def decode_labels(enc: Sequence[Optional[Sequence[float]]]) -> np.ndarray:
    lab = np.full((len(enc), 3), np.nan, dtype=np.float32)
    for i, r in enumerate(enc):
        if r is not None:
            lab[i] = r
    return lab


def labels_from_record(record: Optional[dict], norm_text: str, n_units: int) -> Optional[np.ndarray]:
    """The (n_units, 3) labels of a stored record, only when it was made for exactly this normalised text and this many units (else None: a changed front end must
    not shift labels onto the wrong units)."""
    if not record or record.get("norm") != norm_text or record.get("labels") is None or len(record["labels"]) != n_units:
        return None
    return decode_labels(record["labels"])


def append_record(path: str, record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(line)


def read_records(path: str) -> Dict[str, dict]:
    """id -> record (the last one wins); a line cut by a crash is skipped."""
    out: Dict[str, dict] = {}
    try:
        f = open(path, encoding="utf-8")
    except FileNotFoundError:
        return out
    with f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and "id" in rec:
                out[rec["id"]] = rec
    return out


def load_done(path: str) -> Set[str]:
    return set(read_records(path))


def run_labelling(
    items: Sequence[Tuple[str, str, Sequence[str]]],
    post: Callable[[List[Dict[str, str]]], str],
    out_path: str,
    workers: int = 8,
    max_tries: int = 3,
    retry_failed: bool = False,
    report: Optional[Callable[[Dict[str, int]], None]] = None,
) -> Dict[str, int]:
    """Label `items` = [(row id, normalised text, units)] and append one record per row to `out_path` (see the module docstring). Rows already in the file are skipped
    (a failed one only with `retry_failed`); rows with the same normalised text share one answer (fillers and short phrases repeat a lot). `report` gets the counters
    every 100 rows. Returns {"labelled", "failed", "skipped", "memo_hits"}."""
    existing = read_records(out_path)
    pending = [it for it in items if it[0] not in existing or (retry_failed and existing[it[0]].get("failed"))]
    stats = {"labelled": 0, "failed": 0, "skipped": len(items) - len(pending), "memo_hits": 0}
    memo: Dict[str, Optional[dict]] = {}
    lock = threading.Lock()

    def work(item):
        row_id, norm, units = item
        with lock:
            known = norm in memo
            answer = memo.get(norm)
        if not known:
            res = label_units(units, post, max_tries)
            answer = None if res is None else {"labels": encode_labels(res["labels"]), "utterance": list(res["utterance"]) if res["utterance"] else None,
                                               "words": [list(w) for w in res["words"]]}  # fmt: skip
            with lock:
                memo[norm] = answer
        record = {"id": row_id, "norm": norm, "failed": True} if answer is None else {"id": row_id, "norm": norm, **answer}
        append_record(out_path, record)
        with lock:
            stats["failed" if answer is None else "labelled"] += 1
            stats["memo_hits"] += known
            n = stats["failed"] + stats["labelled"]
        if report and n % 100 == 0:
            report(dict(stats))

    with ThreadPoolExecutor(max(1, workers)) as pool:
        list(pool.map(work, pending))
    return stats
