"""Build `cv_noaudio` and `en_noaudio` HF dataset shards + unified `spk_swap_all.npz` on winrex2 directly
from the already-featurized `s1_cache` (`mu.npy` = decoder_h, `meta.npz` = spk/ids/lens), joining
`cv_text.parquet` and `en_text.parquet`, fitting a SilenceProbe on existing `zjg` rows, segmenting CV
with pydips, validating every text with `text_to_sequence`, and capping heavy CV speakers.

Usage (on winrex2):
    $PY scripts/build_w2_cv_en_shards.py \\
        --s1-cache ~/projects/JyutVoice/tmp/s1_data/s1_cache \\
        --cv-text ~/projects/JyutVoice/tmp/w2_exp/cv_text.parquet \\
        --en-text ~/projects/JyutVoice/tmp/w2_exp/en_text.parquet \\
        --zjg-dir ~/projects/JyutVoice/tmp/zjg_train/data/zjg/shards \\
        --base-spk-swap ~/projects/JyutVoice/tmp/zjg_train/spk/spk_swap.npz \\
        --out-dir ~/projects/JyutVoice/tmp/w2_exp/data \\
        --cv-cap 500 --en-max-rows 45000
"""
import argparse
import glob
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from datasets import Dataset, Features, Sequence, Value, load_from_disk

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from jyutvoice.text import text_to_sequence  # noqa: E402
from jyutvoice.text.text_processor import has_chinese, segment_mixed  # noqa: E402
from jyutvoice.utils.silence_probe import SilenceProbe  # noqa: E402


FEATURES = Features(
    {
        "id": Value("string"),
        "lang": Value("string"),
        "text": Value("string"),
        "text_valid": Value("bool"),
        "phone": Value("string"),
        "spk_emb": Sequence(Value("float32")),
        "decoder_h": Sequence(Sequence(Value("float32"))),
        "silence": Sequence(Value("uint8")),
        "source": Value("string"),
        "duration": Value("float32"),
    }
)


def fit_silence_probe_from_zjg(zjg_dir: str, max_rows: int = 1500) -> SilenceProbe:
    shards = sorted(glob.glob(os.path.join(zjg_dir, "shard_*")))
    if not shards:
        raise FileNotFoundError(f"no zjg shards under {zjg_dir}")
    xs, ys = [], []
    n = 0
    for sp in shards[:: max(1, len(shards) // 16)]:
        ds = load_from_disk(sp)
        for row in ds:
            h = np.asarray(row["decoder_h"], dtype=np.float32)
            s = np.asarray(row["silence"], dtype=bool)
            m = min(len(h), len(s))
            if m < 10:
                continue
            xs.append(h[:m])
            ys.append(s[:m])
            n += 1
            if n >= max_rows:
                break
        if n >= max_rows:
            break
    frames = np.concatenate(xs, axis=0)
    silent = np.concatenate(ys, axis=0)
    probe, rep = SilenceProbe.fit(frames, silent, holdout=0.2, precision_target=0.85, seed=0)
    print(f"SilenceProbe fitted on {n} zjg rows ({len(frames)} frames): {rep}", flush=True)
    return probe


def load_exclude_ids(cache_dir: str) -> set:
    p = os.path.join(cache_dir, "exclude_ids.txt")
    if not os.path.exists(p):
        return set()
    out = set()
    with open(p, encoding="utf-8") as f:
        for line in f:
            s = line.split("#", 1)[0].strip()
            if s:
                out.add(s)
    return out


def iter_s1_parts(cache_dir: str, prefixes: tuple, exclude: set):
    for meta_path in sorted(glob.glob(os.path.join(cache_dir, "*.meta.npz"))):
        base = os.path.basename(meta_path)
        pref = base.split("_", 1)[0]
        if pref not in prefixes:
            continue
        mu_path = meta_path.replace(".meta.npz", ".mu.npy")
        z = np.load(meta_path, allow_pickle=True)
        lens = z["lens"]
        ids = [str(i) for i in z["ids"]]
        spks = z["spk"].astype(np.float32)
        mu = np.load(mu_path, mmap_mode="r")
        off = 0
        for idx, (cid, L) in enumerate(zip(ids, lens)):
            L = int(L)
            sl = mu[off : off + L]
            off += L
            if cid in exclude or L < 25 or L > 1200:
                continue
            yield cid, np.asarray(sl, dtype=np.float32), spks[idx]


def build_cv(cache_dir: str, cv_text_path: str, probe: SilenceProbe, out_dir: str, cap_per_spk: int, shard_size: int = 2000):
    from pydips import BertModel

    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_parquet(cv_text_path)
    text_by_id = dict(zip(df["id"].astype(str), df["text"].astype(str)))
    spk_by_id = dict(zip(df["id"].astype(str), df["client_id"].astype(str)))
    exclude = load_exclude_ids(cache_dir)

    ws = BertModel()
    seg_fn = lambda t: ws.cut(t, mode="coarse")  # noqa: E731

    # First pass over IDs to enforce per-speaker cap uniformly at random
    rng = random.Random(20261202)
    by_spk = {}
    for meta_path in sorted(glob.glob(os.path.join(cache_dir, "*.meta.npz"))):
        pref = os.path.basename(meta_path).split("_", 1)[0]
        if pref not in ("cv", "cvm", "cvr"):
            continue
        z = np.load(meta_path, allow_pickle=True)
        for cid, L in zip(z["ids"], z["lens"]):
            cid = str(cid)
            if cid in exclude or cid not in text_by_id or int(L) < 25 or int(L) > 1200:
                continue
            by_spk.setdefault(spk_by_id[cid], []).append(cid)

    keep_ids = set()
    for spk, cids in by_spk.items():
        cids = list(dict.fromkeys(cids))
        rng.shuffle(cids)
        keep_ids.update(cids[:cap_per_spk])
    print(f"[CV] selected {len(keep_ids)} clips across {len(by_spk)} speakers (cap={cap_per_spk})", flush=True)

    buf = {k: [] for k in FEATURES}
    spk_groups = {}  # client_id -> list of (id, spk_vec)
    kept, skipped, shard_idx, total_fr = 0, 0, 0, 0
    seen = set()

    def flush():
        nonlocal shard_idx
        if not buf["id"]:
            return
        ds = Dataset.from_dict(buf, features=FEATURES)
        ds.save_to_disk(os.path.join(out_dir, f"shard_{shard_idx:03d}"))
        shard_idx += 1
        for k in buf:
            buf[k].clear()

    t0 = time.time()
    for cid, h, spk in iter_s1_parts(cache_dir, ("cv", "cvm", "cvr"), exclude):
        if cid not in keep_ids or cid in seen:
            continue
        seen.add(cid)
        raw = text_by_id[cid].strip()
        if not raw or not has_chinese(raw):
            skipped += 1
            continue
        try:
            seg = " ".join(segment_mixed(raw, seg_fn))
            ids_tok = text_to_sequence(seg, "yue")[0]
            if len(ids_tok) < 4 or len(ids_tok) * 2 + 1 >= len(h):
                skipped += 1
                continue
        except Exception:
            skipped += 1
            continue
        sil = probe.mask(h).astype(np.uint8).tolist()
        buf["id"].append(cid)
        buf["lang"].append("yue")
        buf["text"].append(seg)
        buf["text_valid"].append(True)
        buf["phone"].append(None)
        buf["spk_emb"].append(spk.tolist())
        buf["decoder_h"].append(h.tolist())
        buf["silence"].append(sil)
        buf["source"].append("cv")
        buf["duration"].append(float(len(h) / 50.0))
        spk_groups.setdefault(spk_by_id[cid], []).append((cid, spk))
        kept += 1
        total_fr += len(h)
        if len(buf["id"]) >= shard_size:
            flush()
            print(f"  [CV] {kept} kept ({total_fr/50/3600:.1f} h), {skipped} skipped, {time.time()-t0:.0f}s", flush=True)

    flush()
    print(f"[CV] DONE: {kept} clips, {total_fr/50/3600:.1f} h, {shard_idx} shards, {skipped} skipped", flush=True)
    return spk_groups


def build_en(cache_dir: str, en_text_path: str, probe: SilenceProbe, out_dir: str, max_rows: int, shard_size: int = 2000):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_parquet(en_text_path)
    text_by_id = dict(zip(df["id"].astype(str), df["text"].astype(str)))
    exclude = load_exclude_ids(cache_dir)

    buf = {k: [] for k in FEATURES}
    spk_groups = {}  # stream -> list of (id, spk_vec)
    kept, skipped, shard_idx, total_fr = 0, 0, 0, 0
    seen = set()

    def flush():
        nonlocal shard_idx
        if not buf["id"]:
            return
        ds = Dataset.from_dict(buf, features=FEATURES)
        ds.save_to_disk(os.path.join(out_dir, f"shard_{shard_idx:03d}"))
        shard_idx += 1
        for k in buf:
            buf[k].clear()

    t0 = time.time()
    for cid, h, spk in iter_s1_parts(cache_dir, ("en",), exclude):
        if cid in seen or cid not in text_by_id:
            continue
        seen.add(cid)
        raw = text_by_id[cid].strip()
        if not raw:
            skipped += 1
            continue
        try:
            ids_tok = text_to_sequence(raw, "en")[0]
            if len(ids_tok) < 4 or len(ids_tok) * 2 + 1 >= len(h):
                skipped += 1
                continue
        except Exception:
            skipped += 1
            continue
        sil = probe.mask(h).astype(np.uint8).tolist()
        buf["id"].append(cid)
        buf["lang"].append("en")
        buf["text"].append(raw)
        buf["text_valid"].append(True)
        buf["phone"].append(None)
        buf["spk_emb"].append(spk.tolist())
        buf["decoder_h"].append(h.tolist())
        buf["silence"].append(sil)
        buf["source"].append("en")
        buf["duration"].append(float(len(h) / 50.0))
        stream = cid.rsplit("_W", 1)[0]
        spk_groups.setdefault(stream, []).append((cid, spk))
        kept += 1
        total_fr += len(h)
        if len(buf["id"]) >= shard_size:
            flush()
            print(f"  [EN] {kept} kept ({total_fr/50/3600:.1f} h), {skipped} skipped, {time.time()-t0:.0f}s", flush=True)
        if max_rows and kept >= max_rows:
            break

    flush()
    print(f"[EN] DONE: {kept} clips, {total_fr/50/3600:.1f} h, {shard_idx} shards, {skipped} skipped", flush=True)
    return spk_groups


def build_unified_spk_swap(base_swap_path: str, extra_groups: dict, out_path: str):
    rng = random.Random(20261202)
    ids, spks = [], []
    if base_swap_path and os.path.exists(base_swap_path):
        z = np.load(base_swap_path, allow_pickle=False)
        ids.extend([str(i) for i in z["ids"]])
        spks.append(z["spk"].astype(np.float32))
    existing = set(ids)
    new_ids, new_spks = [], []
    swapped, singletons = 0, 0
    for grp, items in extra_groups.items():
        if len(items) == 1:
            cid, v = items[0]
            if cid not in existing:
                new_ids.append(cid); new_spks.append(v); singletons += 1
            continue
        # Cyclic random derangement so every clip gets another clip of the same speaker/stream
        vecs = [v for _, v in items]
        perm = list(range(len(items)))
        rng.shuffle(perm)
        for k, (cid, v) in enumerate(items):
            if cid in existing:
                continue
            j = perm[(k + 1) % len(items)]
            if j == k:
                j = (k + 1) % len(items)
            new_ids.append(cid)
            new_spks.append(vecs[j])
            swapped += 1
    ids.extend(new_ids)
    if new_spks:
        spks.append(np.stack(new_spks, axis=0).astype(np.float32))
    all_spks = np.concatenate(spks, axis=0)
    np.savez(out_path, ids=np.asarray(ids), spk=all_spks)
    print(f"[spk_swap] saved {len(ids)} entries ({swapped} new swapped, {singletons} singletons) -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s1-cache", required=True)
    ap.add_argument("--cv-text", required=True)
    ap.add_argument("--en-text", required=True)
    ap.add_argument("--zjg-dir", required=True)
    ap.add_argument("--base-spk-swap", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cv-cap", type=int, default=400)
    ap.add_argument("--en-max-rows", type=int, default=35000)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    probe_path = os.path.join(a.out_dir, "silence_probe.npz")
    if os.path.exists(probe_path):
        probe = SilenceProbe.load(probe_path)
    else:
        probe = fit_silence_probe_from_zjg(a.zjg_dir)
        probe.save(probe_path)

    cv_groups = build_cv(a.s1_cache, a.cv_text, probe, os.path.join(a.out_dir, "cv_noaudio"), a.cv_cap)
    en_groups = build_en(a.s1_cache, a.en_text, probe, os.path.join(a.out_dir, "en_noaudio"), a.en_max_rows)
    merged = {}
    for k, v in cv_groups.items():
        merged[f"cv:{k}"] = v
    for k, v in en_groups.items():
        merged[f"en:{k}"] = v
    build_unified_spk_swap(a.base_spk_swap, merged, os.path.join(a.out_dir, "spk_swap_all.npz"))


if __name__ == "__main__":
    main()
