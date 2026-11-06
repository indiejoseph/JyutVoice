"""Worker side of scripts/build_zjg_dataset.py: the zoengjyutgaai storytelling corpus (CanCLID/zoengjyutgaai, CC0: one voice actor, 188 h of 張悦楷 telling 三國演義,
水滸傳, 鹿鼎記 and a Mao Zedong biography, cut at subtitle lines, 48 kHz opus) -> dataset rows in the layout `TextMelDataModule` reads.

Same feature extraction as jyutvoice/data/mce_build.py (CAMPPlus x-vector, S3 tokens, flow-encoder `decoder_h`), with three differences: the clips are 48 kHz opus, so both
the 16 kHz copy the models read and the 24 kHz audio kept in the row come from the source in one resampling step each (MCE's 24 kHz audio is a 3/2 upsampling of a 16 kHz
clip); the per-frame `silence` flags are written here (the `silence_probe.npz` the teacher and MCE rows used), so no second pass is needed; and each row records the
`episode` of the clip, so a validation split can be made by episode (neighbouring clips share names and plot).

The transcripts are the subtitle text: hanzi, full-width marks, numbers written out (`一九七六年`), no Latin letters. They are not checked against an ASR transcript here.
"""
import io
import math
import os
import shutil
import time
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

MIN_DUR, MAX_DUR = 5.0, 25.0  # the clip length filter asked for (seconds); the S3 tokenizer takes at most 30 s
SOURCE = "zjg"
MARKS = "。，、！？；：…—·「」『』（）"

_W: Dict[str, object] = {}  # per-process models
FAILURES: Dict[str, int] = {}  # reasons for skipped clips of the shard being built


# ----------------------------------------------------------------------------------------------------------------------------- which clips


def keep_clip(duration: Optional[float], min_dur: float = MIN_DUR, max_dur: float = MAX_DUR) -> bool:
    """True when `duration` (seconds) is a real number inside [min_dur, max_dur]."""
    if duration is None or isinstance(duration, bool):
        return False
    try:
        d = float(duration)
    except (TypeError, ValueError):
        return False
    return not math.isnan(d) and min_dur <= d <= max_dur


def valid_text(text: str) -> bool:
    """Chinese characters and full-width marks only: nothing the Cantonese front end would drop or read differently (no Latin letters, digits, ASCII marks, spaces)."""
    from jyutvoice.text.cleaners import is_chinese

    return bool(text.strip()) and all(is_chinese(c) or c in MARKS for c in text)


def plan_turns(
    clips: Iterable[dict], segment: Callable[[str], str], normalize: Callable[[str], str] = lambda t: t, min_dur: float = MIN_DUR, max_dur: float = MAX_DUR
) -> Tuple[List[dict], Dict[str, int]]:
    """Clips `{id, shard, row, episode, duration, text}` -> (turns kept, counts). `normalize` runs first, then the text must be valid; `segment` cuts it into words (what the
    training rows hold). A text that is empty, or that segments to nothing, counts as `empty`."""
    stats = {"clips": 0, "duration": 0, "empty": 0, "invalid_text": 0, "kept": 0}
    turns = []
    for c in clips:
        stats["clips"] += 1
        if not keep_clip(c["duration"], min_dur, max_dur):
            stats["duration"] += 1
            continue
        text = normalize(c["text"] or "").strip()
        if not text:
            stats["empty"] += 1
            continue
        if not valid_text(text):
            stats["invalid_text"] += 1
            continue
        words = segment(text)
        if not words.strip():
            stats["empty"] += 1
            continue
        stats["kept"] += 1
        turns.append({"id": c["id"], "shard": c["shard"], "row": c["row"], "episode": c["episode"], "text": words, "duration": c["duration"]})
    return turns, stats


def plan_tasks(turns: List[dict], files: List[str], rows_per_shard: int) -> List[dict]:
    """Chunks of consecutive kept rows of one parquet file: one shard each, `{parquet, ids}`."""
    by_shard: Dict[int, List[str]] = {}
    for t in sorted(turns, key=lambda t: (t["shard"], t["row"])):
        by_shard.setdefault(t["shard"], []).append(t["id"])
    tasks = []
    for shard, ids in sorted(by_shard.items()):
        for k in range(0, len(ids), rows_per_shard):
            tasks.append({"parquet": files[shard], "ids": ids[k : k + rows_per_shard]})
    return tasks


# ----------------------------------------------------------------------------------------------------------------------------- decoding


def _decode_soundfile(data: bytes) -> Tuple[np.ndarray, int]:
    import soundfile as sf

    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def _decode_av(data: bytes) -> Tuple[np.ndarray, int]:
    """PyAV (ffmpeg) fallback for a libsndfile without opus."""
    import av

    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.audio[0]
        sr = stream.rate
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        parts = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                parts.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            parts.append(out.to_ndarray().reshape(-1))
    if not parts:
        raise ValueError("no audio frames")
    return np.concatenate(parts).astype(np.float32), sr


def _to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)


def _resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x
    from scipy.signal import resample_poly

    g = math.gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def decode_clip(data: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """Audio file bytes (opus, wav, ...) -> (16 kHz int16 mono, 24 kHz int16 mono). Raises ValueError when the bytes cannot be decoded."""
    errors = []
    for decode in (_decode_soundfile, _decode_av):
        try:
            x, sr = decode(data)
            break
        except Exception as e:  # noqa: BLE001
            errors.append(f"{decode.__name__}: {repr(e)[:60]}")
    else:
        raise ValueError("cannot decode the audio (" + "; ".join(errors) + ")")
    return _to_int16(_resample(x, sr, 16000)), _to_int16(_resample(x, sr, 24000))


# ----------------------------------------------------------------------------------------------------------------------------- the row


def init_worker(pretrained: str, probe_path: str) -> None:
    import torch

    from jyutvoice.utils import flow_features as ff
    from jyutvoice.utils.silence_probe import SilenceProbe

    torch.set_num_threads(1)
    _W["ff"] = ff
    _W["spk"] = ff.load_spk_embedding_model(os.path.join(pretrained, "campplus.onnx"))
    _W["tok"] = ff.load_speech_tokenizer(os.path.join(pretrained, "speech_tokenizer_v2.onnx"))
    _W["flow"] = ff.load_flow_encoder(os.path.join(pretrained, "flow_encoder.pt"), "cpu")
    _W["probe"] = SilenceProbe.load(os.path.expanduser(probe_path))


def make_row(turn: dict, audio_bytes: bytes):
    """One dataset row, or a reason string when the clip cannot be built."""
    from jyutvoice.data.sd3_build import wav_bytes as encode_wav

    ff = _W["ff"]
    try:
        x16, x24 = decode_clip(audio_bytes)
    except ValueError as e:
        return str(e)
    if len(x16) > 30 * 16000:
        return "longer than 30 s"
    a16 = x16.astype(np.float32) / 32768.0
    token, token_len = ff.extract_speech_token(a16, _W["tok"])
    n = int(token.shape[1])
    if n == 0:
        return "no speech tokens"
    h = ff.get_decoder_hidden_state(token, token_len, _W["flow"], "cpu").squeeze(0)
    if h.shape[0] != 2 * n:
        return f"decoder_h has {h.shape[0]} frames for {n} tokens"
    h = h.numpy().astype(np.float32)
    spk = ff.get_spk_embedding(a16, _W["spk"])
    a24 = x24[: n * 960]  # 2 mel frames (480 samples each) per S3 token
    if len(a24) < n * 960:
        a24 = np.pad(a24, (0, n * 960 - len(a24)))
    return {
        "audio": {"bytes": encode_wav(a24), "path": None}, "id": turn["id"], "lang": "yue", "text": turn["text"], "text_valid": True, "phone": None,
        "spk_emb": np.asarray(spk, dtype=np.float32), "decoder_h": h, "silence": _W["probe"].mask(h).astype(np.uint8),
        "source": SOURCE, "duration": float(len(a24) / 24000), "episode": int(turn["episode"]),
    }  # fmt: skip


def features():
    from datasets import Audio, Features, Sequence, Value

    return Features({
        "audio": Audio(sampling_rate=24000), "id": Value("string"), "lang": Value("string"), "text": Value("string"), "text_valid": Value("bool"),
        "phone": Value("string"), "spk_emb": Sequence(Value("float32")), "decoder_h": Sequence(Sequence(Value("float32"))), "silence": Sequence(Value("uint8")),
        "source": Value("string"), "duration": Value("float32"), "episode": Value("int32"),
    })  # fmt: skip


def shard_rows(parquet_path, turns_by_row, limit):
    """Rows of one task: the clips of `parquet_path` whose row index is a key of `turns_by_row` (a generator for `Dataset.from_generator`)."""
    import pyarrow.parquet as pq

    count, row, last = 0, 0, max(turns_by_row)
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=32, columns=["audio"]):
        for audio in batch.column("audio").to_pylist():
            if row in turns_by_row:
                try:
                    out = make_row(turns_by_row[row], audio["bytes"])
                except Exception as e:  # noqa: BLE001
                    out = f"error: {repr(e)[:80]}"
                if isinstance(out, str):
                    FAILURES[out] = FAILURES.get(out, 0) + 1
                else:
                    yield out
                    count += 1
                    if limit and count >= limit:
                        return
            row += 1
            if row > last:
                return


def build_shard(task):
    """Worker: build one task into a shard. Returns (task id, rows written or -1 if it already existed, {reason: count}, seconds)."""
    from datasets import Dataset

    task_id, parquet_path, turns_by_row, out_dir, limit = task
    final = os.path.join(out_dir, "shards", f"shard_{task_id:03d}")
    if os.path.exists(os.path.join(final, "state.json")):
        return task_id, -1, {}, 0.0
    t0 = time.time()
    FAILURES.clear()
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    cache = os.path.join(out_dir, "cache", f"shard_{task_id:03d}")
    shutil.rmtree(cache, ignore_errors=True)
    ds = Dataset.from_generator(
        shard_rows,
        gen_kwargs={"parquet_path": parquet_path, "turns_by_row": turns_by_row, "limit": limit},
        features=features(),
        cache_dir=cache,
        writer_batch_size=32,
    )
    ds.save_to_disk(tmp)
    os.rename(tmp, final)
    shutil.rmtree(cache, ignore_errors=True)
    return task_id, len(ds), dict(FAILURES), time.time() - t0
