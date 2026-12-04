"""Build Set E (~1,400 h) HF noaudio dataset shards, unified `spk_swap_e.npz`, and strictly
speaker/group-disjoint `val_ids_e.txt` on Genkai.

Supports building parts independently so `cv` and `en` can run immediately while `e37Feat` finishes:
  --part cv    : cv_noaudio (~74 h, cap 1000/spk) + spk_groups_cv.npz + val_ids_cv.txt
  --part en    : en_noaudio (~159 h, all clean EN) + spk_groups_en.npz + val_ids_en.txt
  --part v37   : v37_noaudio (~1000 h from s1ds + e37 caches) + spk_groups_v37.npz
  --part meta  : merges spk_swap_e.npz (base zjg/mce + cv + en + v37) and val_ids_e.txt (all 5 sources)
"""
import argparse
import glob
import multiprocessing as mp
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd
from datasets import Dataset, Features, Sequence, Value, load_from_disk

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)

from jyutvoice.text import text_to_sequence  # noqa: E402
from jyutvoice.text.text_processor import has_chinese, segment_mixed  # noqa: E402
from jyutvoice.utils.silence_probe import SilenceProbe  # noqa: E402

DIGIT_RE = re.compile(r"[0-9]")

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


def fit_or_load_probe(zjg_dir: str, probe_path: str, max_rows: int = 1500) -> SilenceProbe:
    if os.path.exists(probe_path):
        return SilenceProbe.load(probe_path)
    shards = sorted(glob.glob(os.path.join(zjg_dir, "shard_*")))
    if not shards:
        raise FileNotFoundError(f"no zjg shards under {zjg_dir}")
    xs, ys, n = [], [], 0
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
    probe, rep = SilenceProbe.fit(np.concatenate(xs), np.concatenate(ys), holdout=0.2, precision_target=0.85, seed=0)
    probe.save(probe_path)
    print(f"SilenceProbe fitted on {n} zjg rows: {rep}", flush=True)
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


_SEG_WS = None


def _init_seg_worker():
    global _SEG_WS
    from pydips import BertModel

    orig = BertModel.cut_batch

    def _cut_1t(self, texts, *args, **kwargs):
        kwargs["n_threads"] = 1
        return orig(self, texts, *args, **kwargs)

    BertModel.cut_batch = _cut_1t
    _SEG_WS = BertModel(use_cpu=True)


def _seg_and_validate_yue(item):
    cid, raw, h_len = item
    raw = raw.strip()
    if not raw or not has_chinese(raw) or DIGIT_RE.search(raw):
        return cid, None
    try:
        seg = " ".join(segment_mixed(raw, lambda t: _SEG_WS.cut(t, mode="coarse")))
        ids_tok = text_to_sequence(seg, "yue")[0]
        if len(ids_tok) < 4 or len(ids_tok) * 2 + 1 >= h_len:
            return cid, None
        return cid, seg
    except Exception:
        return cid, None


def iter_cache_parts(cache_dirs: list, prefixes: tuple, exclude: set, mod: int = 1, keep: int = 0):
    all_metas = []
    for cdir in cache_dirs:
        if not cdir or not os.path.isdir(cdir):
            continue
        for meta_path in sorted(glob.glob(os.path.join(cdir, "*.meta.npz"))):
            pref = os.path.basename(meta_path).split("_", 1)[0]
            if pref in prefixes and os.path.exists(meta_path.replace(".meta.npz", ".mu.npy")):
                all_metas.append(meta_path)
    for part_i, meta_path in enumerate(all_metas):
        if mod > 1 and (part_i % mod) != keep:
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


def save_groups_npz(path: str, spk_groups: dict):
    ids, grps, spks = [], [], []
    for g, items in spk_groups.items():
        for cid, v in items:
            ids.append(cid)
            grps.append(g)
            spks.append(v)
    if spks:
        np.savez(path, ids=np.asarray(ids), groups=np.asarray(grps), spk=np.stack(spks).astype(np.float32))
    else:
        np.savez(path, ids=np.asarray([]), groups=np.asarray([]), spk=np.zeros((0, 192), np.float32))
    print(f"Saved {len(ids)} spk-group rows ({len(spk_groups)} groups) -> {path}", flush=True)


def write_val_ids_by_group(path: str, spk_groups: dict, frac: float = 0.05, seed: int = 20261202):
    grps = sorted(spk_groups.keys())
    rng = random.Random(seed)
    rng.shuffle(grps)
    n_val = max(1, int(round(len(grps) * frac)))
    val_g = set(grps[:n_val])
    val_ids = [cid for g in val_g for cid, _ in spk_groups[g]]
    with open(path, "w", encoding="utf-8") as f:
        for cid in val_ids:
            f.write(cid + "\n")
    print(f"Wrote {len(val_ids)} val ids ({n_val}/{len(grps)} groups) -> {path}", flush=True)


def build_cv(s1_cache: str, cv_text: str, probe: SilenceProbe, out_dir: str, cap_per_spk: int = 1000, shard_size: int = 4000, workers: int = 1):
    shard_dir = os.path.join(out_dir, "cv_noaudio")
    os.makedirs(shard_dir, exist_ok=True)
    df = pd.read_parquet(cv_text)
    text_by_id = dict(zip(df["id"].astype(str), df["text"].astype(str)))
    spk_by_id = dict(zip(df["id"].astype(str), df["client_id"].astype(str)))
    exclude = load_exclude_ids(s1_cache)

    rng = random.Random(20261202)
    by_spk = {}
    for meta_path in sorted(glob.glob(os.path.join(s1_cache, "*.meta.npz"))):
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
    print(f"[CV] selected {len(keep_ids)} clips across {len(by_spk)} speakers (cap={cap_per_spk}, workers={workers})", flush=True)

    # Pre-segment all kept texts in parallel (fast CPU pool, 1 thread per pydips worker)
    t0 = time.time()
    # Collect (cid, raw, max_len) once from meta to validate
    len_by_id = {}
    for meta_path in sorted(glob.glob(os.path.join(s1_cache, "*.meta.npz"))):
        pref = os.path.basename(meta_path).split("_", 1)[0]
        if pref not in ("cv", "cvm", "cvr"):
            continue
        z = np.load(meta_path, allow_pickle=True)
        for cid, L in zip(z["ids"], z["lens"]):
            cid = str(cid)
            if cid in keep_ids and cid not in len_by_id:
                len_by_id[cid] = int(L)
    work = [(cid, text_by_id[cid], len_by_id[cid]) for cid in len_by_id]
    seg_by_id = {}
    with mp.Pool(processes=max(1, workers), initializer=_init_seg_worker) as pool:
        for cid, seg in pool.imap_unordered(_seg_and_validate_yue, work, chunksize=64):
            if seg is not None:
                seg_by_id[cid] = seg
    print(f"[CV] segmented & validated {len(seg_by_id)}/{len(work)} texts in {time.time()-t0:.0f}s", flush=True)

    buf = {k: [] for k in FEATURES}
    spk_groups = {}
    kept, skipped, shard_idx, total_fr = 0, len(work) - len(seg_by_id), 0, 0
    seen = set()

    def flush():
        nonlocal shard_idx
        if not buf["id"]:
            return
        Dataset.from_dict(buf, features=FEATURES).save_to_disk(os.path.join(shard_dir, f"shard_{shard_idx:03d}"))
        shard_idx += 1
        for k in buf:
            buf[k].clear()

    for cid, h, spk in iter_cache_parts([s1_cache], ("cv", "cvm", "cvr"), exclude):
        if cid not in seg_by_id or cid in seen:
            continue
        seen.add(cid)
        buf["id"].append(cid)
        buf["lang"].append("yue")
        buf["text"].append(seg_by_id[cid])
        buf["text_valid"].append(True)
        buf["phone"].append(None)
        buf["spk_emb"].append(spk.tolist())
        buf["decoder_h"].append(h.tolist())
        buf["silence"].append(probe.mask(h).astype(np.uint8).tolist())
        buf["source"].append("cv")
        buf["duration"].append(float(len(h) / 50.0))
        spk_groups.setdefault(f"cv:{spk_by_id[cid]}", []).append((cid, spk))
        kept += 1
        total_fr += len(h)
        if len(buf["id"]) >= shard_size:
            flush()
            print(f"  [CV] {kept} kept ({total_fr/50/3600:.1f} h), {skipped} skipped, {time.time()-t0:.0f}s", flush=True)
    flush()
    print(f"[CV] DONE: {kept} clips, {total_fr/50/3600:.1f} h, {shard_idx} shards, {skipped} skipped", flush=True)
    save_groups_npz(os.path.join(out_dir, "spk_groups_cv.npz"), spk_groups)
    write_val_ids_by_group(os.path.join(out_dir, "val_ids_cv.txt"), spk_groups, frac=0.05, seed=20261202)


def build_en(s1_cache: str, en_text: str, probe: SilenceProbe, out_dir: str, shard_size: int = 4000):
    shard_dir = os.path.join(out_dir, "en_noaudio")
    os.makedirs(shard_dir, exist_ok=True)
    df = pd.read_parquet(en_text)
    text_by_id = dict(zip(df["id"].astype(str), df["text"].astype(str)))
    exclude = load_exclude_ids(s1_cache)

    buf = {k: [] for k in FEATURES}
    spk_groups = {}
    kept, skipped, shard_idx, total_fr = 0, 0, 0, 0
    seen = set()

    def flush():
        nonlocal shard_idx
        if not buf["id"]:
            return
        Dataset.from_dict(buf, features=FEATURES).save_to_disk(os.path.join(shard_dir, f"shard_{shard_idx:03d}"))
        shard_idx += 1
        for k in buf:
            buf[k].clear()

    t0 = time.time()
    for cid, h, spk in iter_cache_parts([s1_cache], ("en",), exclude):
        if cid in seen or cid not in text_by_id:
            continue
        seen.add(cid)
        raw = text_by_id[cid].strip()
        if not raw or len(raw) > 450:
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
        buf["id"].append(cid)
        buf["lang"].append("en")
        buf["text"].append(raw)
        buf["text_valid"].append(True)
        buf["phone"].append(None)
        buf["spk_emb"].append(spk.tolist())
        buf["decoder_h"].append(h.tolist())
        buf["silence"].append(probe.mask(h).astype(np.uint8).tolist())
        buf["source"].append("en")
        buf["duration"].append(float(len(h) / 50.0))
        stream = cid.rsplit("_W", 1)[0]
        spk_groups.setdefault(f"en:{stream}", []).append((cid, spk))
        kept += 1
        total_fr += len(h)
        if len(buf["id"]) >= shard_size:
            flush()
            print(f"  [EN] {kept} kept ({total_fr/50/3600:.1f} h), {skipped} skipped, {time.time()-t0:.0f}s", flush=True)
    flush()
    print(f"[EN] DONE: {kept} clips, {total_fr/50/3600:.1f} h, {shard_idx} shards, {skipped} skipped", flush=True)
    save_groups_npz(os.path.join(out_dir, "spk_groups_en.npz"), spk_groups)
    write_val_ids_by_group(os.path.join(out_dir, "val_ids_en.txt"), spk_groups, frac=0.05, seed=20261203)


def build_v37(s1_cache: str, s1_new: str, v37_meta: str, probe: SilenceProbe, out_dir: str, shard_size: int = 4000, workers: int = 1, mod: int = 1, keep: int = 0):
    shard_dir = os.path.join(out_dir, "v37_noaudio")
    os.makedirs(shard_dir, exist_ok=True)
    df = pd.read_parquet(v37_meta)
    text_by_id = dict(zip(df["seg_id"].astype(str), df["text"].astype(str)))
    grp_by_id = dict(zip(df["seg_id"].astype(str), df["group"].astype(str)))
    keep_ids = set(text_by_id.keys())
    tag = f"v37[{keep}/{mod}]" if mod > 1 else "v37"
    print(f"[{tag}] target {len(keep_ids)} clips from {v37_meta} (workers={workers})", flush=True)

    # First pass: collect (cid, raw, L) for this job's assigned cache parts and segment in parallel
    t0 = time.time()
    all_metas = []
    for cdir in [s1_cache, s1_new]:
        if not cdir or not os.path.isdir(cdir):
            continue
        for mp_path in sorted(glob.glob(os.path.join(cdir, "*.meta.npz"))):
            pref = os.path.basename(mp_path).split("_", 1)[0]
            if pref in ("s1ds", "e37") and os.path.exists(mp_path.replace(".meta.npz", ".mu.npy")):
                all_metas.append(mp_path)
    len_by_id = {}
    for pi, mp_path in enumerate(all_metas):
        if mod > 1 and (pi % mod) != keep:
            continue
        z = np.load(mp_path, allow_pickle=True)
        for cid, L in zip(z["ids"], z["lens"]):
            cid = str(cid)
            L = int(L)
            if cid in keep_ids and cid not in len_by_id and 25 <= L <= 1200:
                len_by_id[cid] = L
    work = [(cid, text_by_id[cid], len_by_id[cid]) for cid in len_by_id]
    seg_by_id = {}
    with mp.Pool(processes=max(1, workers), initializer=_init_seg_worker) as pool:
        for cid, seg in pool.imap_unordered(_seg_and_validate_yue, work, chunksize=64):
            if seg is not None:
                seg_by_id[cid] = seg
    print(f"[{tag}] segmented & validated {len(seg_by_id)}/{len(work)} texts in {time.time()-t0:.0f}s", flush=True)

    buf = {k: [] for k in FEATURES}
    spk_groups = {}
    kept, skipped, shard_idx, total_fr = 0, len(work) - len(seg_by_id), 0, 0
    seen = set()

    def flush():
        nonlocal shard_idx
        if not buf["id"]:
            return
        name = f"shard_{keep:02d}_{shard_idx:03d}" if mod > 1 else f"shard_{shard_idx:03d}"
        Dataset.from_dict(buf, features=FEATURES).save_to_disk(os.path.join(shard_dir, name))
        shard_idx += 1
        for k in buf:
            buf[k].clear()

    for cid, h, spk in iter_cache_parts([s1_cache, s1_new], ("s1ds", "e37"), set(), mod=mod, keep=keep):
        if cid not in seg_by_id or cid in seen:
            continue
        seen.add(cid)
        buf["id"].append(cid)
        buf["lang"].append("yue")
        buf["text"].append(seg_by_id[cid])
        buf["text_valid"].append(True)
        buf["phone"].append(None)
        buf["spk_emb"].append(spk.tolist())
        buf["decoder_h"].append(h.tolist())
        buf["silence"].append(probe.mask(h).astype(np.uint8).tolist())
        buf["source"].append("v37")
        buf["duration"].append(float(len(h) / 50.0))
        spk_groups.setdefault(f"v37:{grp_by_id[cid]}", []).append((cid, spk))
        kept += 1
        total_fr += len(h)
        if len(buf["id"]) >= shard_size:
            flush()
            print(f"  [{tag}] {kept} kept ({total_fr/50/3600:.1f} h), {skipped} skipped, {time.time()-t0:.0f}s", flush=True)
    flush()
    print(f"[{tag}] DONE: {kept} clips, {total_fr/50/3600:.1f} h, {shard_idx} shards, {skipped} skipped", flush=True)
    gname = f"spk_groups_v37_{keep:02d}.npz" if mod > 1 else "spk_groups_v37.npz"
    save_groups_npz(os.path.join(out_dir, gname), spk_groups)


def build_meta(out_dir: str, base_spk_swap: str, zjg_dir: str, mce_dir: str):
    """Merge unified spk_swap_e.npz (with cosine >= 0.70 check within v37 groups) and strictly disjoint val_ids_e.txt."""
    rng = random.Random(20261202)
    ids, spks = [], []
    if base_spk_swap and os.path.exists(base_spk_swap):
        z = np.load(base_spk_swap, allow_pickle=False)
        ids.extend([str(i) for i in z["ids"]])
        spks.append(z["spk"].astype(np.float32))
    existing = set(ids)
    new_ids, new_spks = [], []
    swapped, singletons = 0, 0

    for part in ("cv", "en", "v37"):
        gps = sorted(glob.glob(os.path.join(out_dir, f"spk_groups_{part}*.npz")))
        if not gps:
            print(f"[meta] WARNING: missing spk_groups_{part}*.npz", flush=True)
            continue
        gmap = {}
        seen_part = set()
        for gp in gps:
            z = np.load(gp, allow_pickle=True)
            for cid, g, v in zip(z["ids"], z["groups"], z["spk"]):
                cid_s = str(cid)
                if cid_s in seen_part:
                    continue
                seen_part.add(cid_s)
                gmap.setdefault(str(g), []).append((cid_s, v.astype(np.float32)))
        min_cos = 0.70 if part == "v37" else -1.0
        for g, items in gmap.items():
            if len(items) == 1:
                cid, v = items[0]
                if cid not in existing:
                    new_ids.append(cid); new_spks.append(v); singletons += 1; existing.add(cid)
                continue
            vecs = np.stack([v for _, v in items], axis=0)
            norms = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
            sim = norms @ norms.T if min_cos > 0 else None
            perm = list(range(len(items)))
            rng.shuffle(perm)
            for k, (cid, v) in enumerate(items):
                if cid in existing:
                    continue
                existing.add(cid)
                chosen = None
                if sim is not None:
                    cands = [j for j in perm if j != k and sim[k, j] >= min_cos]
                    if cands:
                        chosen = cands[0]
                else:
                    j = perm[(k + 1) % len(items)]
                    chosen = j if j != k else (k + 1) % len(items)
                if chosen is not None:
                    new_ids.append(cid); new_spks.append(vecs[chosen]); swapped += 1
                else:
                    new_ids.append(cid); new_spks.append(v); singletons += 1
        print(f"[meta] processed {part}: total new_swapped={swapped}, singletons={singletons}", flush=True)

    ids.extend(new_ids)
    if new_spks:
        spks.append(np.stack(new_spks, axis=0).astype(np.float32))
    out_swap = os.path.join(out_dir, "spk_swap_e.npz")
    np.savez(out_swap, ids=np.asarray(ids), spk=np.concatenate(spks, axis=0))
    print(f"[meta] saved {len(ids)} entries -> {out_swap}", flush=True)

    # Strictly disjoint val_ids_e.txt across all 5 sources: v37, cv, en, zjg (by episode), mce (last 3 shards = ~5%)
    val_all = []
    for fname in ("v37_val_ids.txt", "val_ids_cv.txt", "val_ids_en.txt"):
        p = os.path.join(out_dir, fname)
        if os.path.exists(p):
            lines = [ln.strip() for ln in open(p, encoding="utf-8") if ln.strip()]
            val_all.extend(lines)
            print(f"[meta] val {fname}: {len(lines)} ids", flush=True)

    # zjg: hold out 5% of episodes
    zjg_by_ep = {}
    for sp in sorted(glob.glob(os.path.join(zjg_dir, "shard_*"))):
        ds = load_from_disk(sp)
        for cid, ep in zip(ds["id"], ds["episode"]):
            zjg_by_ep.setdefault(int(ep), []).append(str(cid))
    eps = sorted(zjg_by_ep.keys())
    rng_z = random.Random(20261204)
    rng_z.shuffle(eps)
    val_eps = set(eps[: max(1, int(round(len(eps) * 0.05)))])
    zjg_val = [cid for ep in val_eps for cid in zjg_by_ep[ep]]
    val_all.extend(zjg_val)
    print(f"[meta] val zjg: {len(zjg_val)} ids ({len(val_eps)}/{len(eps)} episodes)", flush=True)

    # mce: hold out 5% of shards (3 shards of 59)
    mce_shards = sorted(glob.glob(os.path.join(mce_dir, "shard_*")))
    mce_val = []
    for sp in mce_shards[-3:]:
        ds = load_from_disk(sp)
        mce_val.extend([str(cid) for cid in ds["id"]])
    val_all.extend(mce_val)
    print(f"[meta] val mce: {len(mce_val)} ids (3/{len(mce_shards)} shards)", flush=True)

    val_path = os.path.join(out_dir, "val_ids_e.txt")
    with open(val_path, "w", encoding="utf-8") as f:
        for cid in dict.fromkeys(val_all):
            f.write(cid + "\n")
    print(f"[meta] TOTAL disjoint val ids: {len(set(val_all))} -> {val_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["cv", "en", "v37", "meta", "all"])
    ap.add_argument("--s1-cache", required=True)
    ap.add_argument("--s1-new", default="")
    ap.add_argument("--v37-meta", default="")
    ap.add_argument("--cv-text", default="")
    ap.add_argument("--en-text", default="")
    ap.add_argument("--zjg-dir", required=True)
    ap.add_argument("--mce-dir", required=True)
    ap.add_argument("--base-spk-swap", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cv-cap", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--mod", type=int, default=1)
    ap.add_argument("--keep", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    probe = fit_or_load_probe(a.zjg_dir, os.path.join(a.out_dir, "silence_probe.npz"))

    if a.part in ("cv", "all"):
        build_cv(a.s1_cache, a.cv_text, probe, a.out_dir, cap_per_spk=a.cv_cap, workers=a.workers)
    if a.part in ("en", "all"):
        build_en(a.s1_cache, a.en_text, probe, a.out_dir)
    if a.part in ("v37", "all"):
        build_v37(a.s1_cache, a.s1_new, a.v37_meta, probe, a.out_dir, workers=a.workers, mod=a.mod, keep=a.keep)
    if a.part in ("meta", "all"):
        build_meta(a.out_dir, a.base_spk_swap, a.zjg_dir, a.mce_dir)


if __name__ == "__main__":
    main()
