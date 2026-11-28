"""Compact, memory-mappable training cache for the S1 distillation (docs/intmeanflow-decoder-plan.md section 4 / 6).

The smoke run (scripts/distill_intmeanflow.py `load_rows`) decodes every clip and keeps mel + mu as float32 tensors in RAM: 3,000 rows took 136 s, 500k samples do not fit. This builds, once, per shard
of the training sets:   <out>/<set>_<shard>.mel.npy   (F, 80) float16  the 24 kHz mel of the audio (`jyutvoice.utils.audio.mel_spectrogram`, fmax 8 kHz = the teacher's features)
                        <out>/<set>_<shard>.mu.npy    (F, 80) float16  the flow encoder's output `decoder_h` (what the decoder receives as mu), frame-major
                        <out>/<set>_<shard>.meta.npz  lens (int32), ids, source, lang, duration, spk (n, 192) float32 L2-normalised, is_eval (uint8)
all clips of a part laid end to end in frame order, so a random 5 s crop is a contiguous slice. `S1Cache` reads them with np.load(mmap_mode="r"). A clip shorter than `--min-frames` (250 = 5 s) or
without `decoder_h` / `spk_emb` is skipped; mel and mu are cut to the shorter of the two (as `load_rows` does). The eval split is a hash of the clip id (`is_eval`), so it never moves.

    JV_ROOT=<code tree> python scripts/precompute_s1_cache.py --shards zjg='data/zjg/shards/shard_*' mce='data/mce_audio/shard_*' --out data/s1_cache --workers 14
    python scripts/precompute_s1_cache.py --verify --shards ... --out data/s1_cache     (re-reads 5 random parts from the shards and compares)
A part is written last-file-last (`meta.npz` marks it complete), so an interrupted run resumes by skipping the finished parts.
"""
import argparse
import collections
import glob
import json
import multiprocessing as mp
import os
import random
import sys
import time
import zlib

import numpy as np

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def is_eval(clip_id, mod):
    """Deterministic eval split: about 1 clip in `mod` (0 = none)."""
    return mod > 0 and zlib.crc32(str(clip_id).encode("utf-8")) % mod == 0


def row_to_arrays(row, min_frames, mel_fn):
    """One shard row {audio (24 kHz float array), decoder_h (T, 80), spk_emb (192,)} -> {mel (T, 80) f16, mu (T, 80) f16, spk (192,) f32 unit} or None (missing field, or fewer than `min_frames`)."""
    h, s, a = row.get("decoder_h"), row.get("spk_emb"), row.get("audio")
    if h is None or s is None or a is None:
        return None
    mel = mel_fn(np.asarray(a, dtype=np.float32))  # (80, T_mel)
    mu = np.asarray(h, dtype=np.float32)  # (T_mu, 80)
    t = min(mel.shape[1], mu.shape[0])
    if t < min_frames:
        return None
    spk = np.asarray(s, dtype=np.float32)
    spk = spk / max(float(np.linalg.norm(spk)), 1e-12)
    return {"mel": np.ascontiguousarray(mel[:, :t].T).astype(np.float16), "mu": np.ascontiguousarray(mu[:t]).astype(np.float16), "spk": spk}


def write_part(prefix, rows, eval_mod=50):
    """rows: dicts from `row_to_arrays` plus id, source, duration, lang (and optionally `is_eval`: an explicit split flag; without it the split is the hash of the id). Returns False (and writes nothing) when the part already exists."""
    if os.path.exists(prefix + ".meta.npz"):
        return False
    mel = np.concatenate([r["mel"] for r in rows]) if rows else np.zeros((0, 80), np.float16)
    mu = np.concatenate([r["mu"] for r in rows]) if rows else np.zeros((0, 80), np.float16)
    for name, arr in (("mel", mel), ("mu", mu)):
        np.save(f"{prefix}.{name}.tmp.npy", arr)
        os.replace(f"{prefix}.{name}.tmp.npy", f"{prefix}.{name}.npy")
    meta = dict(lens=np.array([r["mel"].shape[0] for r in rows], dtype=np.int32), ids=np.array([str(r["id"]) for r in rows], dtype=object),
                source=np.array([str(r.get("source", "")) for r in rows], dtype=object), lang=np.array([str(r.get("lang", "")) for r in rows], dtype=object),
                duration=np.array([float(r.get("duration") or 0.0) for r in rows], dtype=np.float32), spk=np.stack([r["spk"] for r in rows]) if rows else np.zeros((0, 192), np.float32),
                is_eval=np.array([bool(r["is_eval"]) if r.get("is_eval") is not None else is_eval(r["id"], eval_mod) for r in rows], dtype=np.uint8))
    np.savez(f"{prefix}.meta.tmp.npz", **meta)  # allow_pickle is needed to read the object arrays back; the cache is ours
    os.replace(f"{prefix}.meta.tmp.npz", f"{prefix}.meta.npz")
    return True


class S1Cache:
    """Read side: clips of all parts in a directory, memory-mapped. `crop(i, frames, rng)` -> (mu (80, frames) f32, mel (80, frames) f32, spk (192,) f32, id).

    `exclude`: ids that are left out of every view (n_clips, hours, train_idx / eval_idx ...) without touching the parts, e.g. the clips the alignment filter dropped. None reads
    `<directory>/exclude_ids.txt` (one id per line) when it exists; an explicit set (even an empty one) overrides the file. `excluded` = how many clips of the parts were left out.
    `max_open`: parts whose mel / mu arrays are mapped at once (least recently used are closed): a memmap holds a file descriptor, and a cache of 440 parts needs 880 of a 1024 limit.
    `prefix`: only the parts whose file name starts with it (e.g. `s1ds` = the parts made from the Genkai shards); None = every part of the directory."""

    def __init__(self, directory, exclude=None, max_open=64, prefix=None):
        if exclude is None:
            f = os.path.join(directory, "exclude_ids.txt")
            exclude = {x.strip() for x in open(f, encoding="utf-8") if x.strip()} if os.path.exists(f) else set()
        exclude = set(exclude)
        self.max_open, self._open = max_open, collections.OrderedDict()  # part index -> (mel, mu) memmaps, least recently used first
        self.parts, self.index, self.excluded = [], [], 0  # index: (part, start, length, row in part)
        self.ids, self.source, self.duration, self._is_eval = [], [], [], []
        for meta_path in sorted(glob.glob(os.path.join(directory, "*.meta.npz"))):
            if prefix is not None and not os.path.basename(meta_path).startswith(prefix):
                continue
            part_prefix = meta_path[: -len(".meta.npz")]
            m = np.load(meta_path, allow_pickle=True)
            part = dict(prefix=part_prefix, spk=m["spk"])
            pi, start = len(self.parts), 0
            for j, n in enumerate(m["lens"]):
                begin, start = start, start + int(n)  # an excluded clip still takes its frames in the part's arrays
                if str(m["ids"][j]) in exclude:
                    self.excluded += 1
                    continue
                self.index.append((pi, begin, int(n), j))
                self.ids.append(str(m["ids"][j])); self.source.append(str(m["source"][j])); self.duration.append(float(m["duration"][j])); self._is_eval.append(bool(m["is_eval"][j]))
            self.parts.append(part)
        self.n_clips = len(self.index)
        self.total_frames = sum(i[2] for i in self.index)
        self.hours = self.total_frames / 50 / 3600
        self.train_idx = [i for i, e in enumerate(self._is_eval) if not e]
        self.eval_idx = [i for i, e in enumerate(self._is_eval) if e]

    def _maps(self, pi):
        if pi in self._open:
            self._open.move_to_end(pi)
        else:
            prefix = self.parts[pi]["prefix"]
            self._open[pi] = (np.load(prefix + ".mel.npy", mmap_mode="r"), np.load(prefix + ".mu.npy", mmap_mode="r"))
            while len(self._open) > self.max_open:
                self._open.popitem(last=False)  # dropped mmaps close once nothing references the arrays handed out
        return self._open[pi]

    def spk(self, i):
        """The unit x-vector of clip `i` (no mel / mu array is mapped)."""
        pi, _, _, j = self.index[i]
        return self.parts[pi]["spk"][j]

    def clip(self, i):
        pi, start, n, j = self.index[i]
        mel, mu = self._maps(pi)
        return (np.asarray(mu[start : start + n], dtype=np.float32).T, np.asarray(mel[start : start + n], dtype=np.float32).T, self.parts[pi]["spk"][j], self.ids[i])

    def crop(self, i, frames, rng):
        pi, start, n, j = self.index[i]
        if n < frames:
            raise ValueError(f"clip {self.ids[i]} has {n} frames, crop wants {frames}")
        o = start + int(rng.randint(0, n - frames + 1))
        mel, mu = self._maps(pi)
        return (np.asarray(mu[o : o + frames], dtype=np.float32).T, np.asarray(mel[o : o + frames], dtype=np.float32).T, self.parts[pi]["spk"][j], self.ids[i])


# ---- the CLI: shards -> parts --------------------------------------------------------------------------------------------------------------------------------------------------------------

def _mel_fn():
    import torch

    from jyutvoice.utils.audio import mel_spectrogram

    torch.set_num_threads(1)
    return lambda a: mel_spectrogram(torch.from_numpy(a).unsqueeze(0))[0].numpy()


def _arrow_rows(path, sr=24000):
    """Rows of a HF shard read from its Arrow stream with pyarrow: for shards written by a newer `datasets` whose feature type ('List') an older install cannot load. Audio bytes -> float32 at `sr`."""
    import io

    import pyarrow as pa
    import soundfile as sf

    for f in sorted(glob.glob(os.path.join(path, "*.arrow"))):
        with pa.memory_map(f) as src:
            for batch in pa.ipc.open_stream(src):
                for r in batch.to_pylist():
                    a, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                    a = a.mean(1) if a.ndim > 1 else a
                    if rate != sr:
                        import librosa

                        a = librosa.resample(a, orig_sr=rate, target_sr=sr)
                    yield dict(id=r["id"], audio=a, decoder_h=r.get("decoder_h"), spk_emb=r.get("spk_emb"), duration=r.get("duration"), source=r.get("source"), lang=r.get("lang"))


def _shard_rows(path):
    import datasets

    try:
        ds = datasets.load_from_disk(path)
    except ValueError:  # "Feature type 'List' not found": a shard from a newer `datasets`
        yield from _arrow_rows(path)
        return
    for r in ds:
        yield dict(id=r["id"], audio=r["audio"]["array"], decoder_h=r.get("decoder_h"), spk_emb=r.get("spk_emb"), duration=r.get("duration"), source=r.get("source"), lang=r.get("lang"))


def _job(args):
    name, path, out, min_frames, eval_mod = args
    prefix = os.path.join(out, f"{name}_{os.path.basename(path.rstrip('/'))}")
    if os.path.exists(prefix + ".meta.npz"):
        return name, path, "skip", 0, 0
    mel_fn, rows, seen = _mel_fn(), [], 0
    for r in _shard_rows(path):
        seen += 1
        a = row_to_arrays(r, min_frames, mel_fn)
        if a is not None:
            a.update(id=r["id"], source=r["source"], duration=r["duration"], lang=r["lang"]); rows.append(a)
    write_part(prefix, rows, eval_mod)
    return name, path, "ok", seen, len(rows)


def _expand(specs):
    out = []
    for s in specs:
        name, pat = s.split("=", 1) if "=" in s else ("set", s)
        out += [(name, p) for p in sorted(glob.glob(pat))]
    return out


def verify(cache_dir, specs, n_parts=5, seed=0):
    """Re-read `n_parts` random parts from their shards and compare every kept clip with the cache (mel / mu exact in fp16, id order, speaker vector)."""
    cache, mel_fn = S1Cache(cache_dir), _mel_fn()
    shards = _expand(specs)
    picks = random.Random(seed).sample(shards, min(n_parts, len(shards)))
    base = {}
    for i, cid in enumerate(cache.ids):
        base[cid] = i
    bad = n = 0
    for name, path in picks:
        for r in _shard_rows(path):
            a = row_to_arrays(r, 0, mel_fn)
            if a is None or r["id"] not in base:
                continue
            mu, mel, spk, _ = cache.clip(base[r["id"]])
            n += 1
            same = mel.shape[1] == a["mel"].shape[0] and np.array_equal(mel.T.astype(np.float16), a["mel"]) and np.array_equal(mu.T.astype(np.float16), a["mu"]) and np.allclose(spk, a["spk"], atol=1e-6)
            bad += not same
    print(f"verify: {n} clips from {len(picks)} shards re-read, {bad} differ", flush=True)
    return bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", nargs="+", required=True, help="name=glob pairs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-frames", type=int, default=250)
    ap.add_argument("--eval-mod", type=int, default=50, help="about 1 clip in this many goes to the eval split (0: none)")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        sys.exit(0 if verify(a.out, a.shards) else 1)
    os.makedirs(a.out, exist_ok=True)
    jobs = [(n, p, a.out, a.min_frames, a.eval_mod) for n, p in _expand(a.shards)]
    print(f"{len(jobs)} shards, {a.workers} workers", flush=True)
    t0, done, kept, seen = time.time(), 0, 0, 0
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for name, path, status, s, k in pool.imap_unordered(_job, jobs):
            done += 1; kept += k; seen += s
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} shards  kept {kept} of {seen} rows  {time.time() - t0:.0f} s", flush=True)
    cache = S1Cache(a.out)
    summary = dict(parts=len(cache.parts), clips=cache.n_clips, hours=round(cache.hours, 2), train=len(cache.train_idx), eval=len(cache.eval_idx),
                   by_source={s: sum(1 for x in cache.source if x == s) for s in sorted(set(cache.source))})
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
