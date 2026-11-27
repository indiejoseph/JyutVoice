"""Speaker-level x-vectors for training: a {row id: x-vector} table the data module reads (`spk_override`) instead of each row's own `spk_emb`.

    python scripts/build_spk_override.py --out runs/spk_swap.npz \\
        --source zjg='data/zjg/shards/shard_*' --source teacher=data/teacher/rows_main \\
        --source mce='data/mce_noaudio/shard_*' --source corpus=data/corpus_noaudio/data \\
        --single zjg --group teacher=mode,prompt [--mode swap|mean] [--threshold auto|0.55] [--seed 0]

Why: the x-vector of a clip is computed from that clip, so besides the voice it carries how the clip was delivered (within one speaker it explains most of
the F0-mean variation). Stages that read it (text encoder, duration sampler, ProsodyCFM) then copy the reference clip's delivery: a calm reference gives
flat output (docs/semantic-prosody.md section B). Here every row gets a vector that says WHO speaks but not HOW this clip was said:
  --mode swap  (default) the x-vector of another random clip of the same speaker (fixed by --seed). The model still sees real single-clip vectors, so at
               inference one reference clip works as before; it just cannot learn this clip's delivery from it.
  --mode mean  the speaker's mean x-vector (rows of a one-clip speaker keep their own).

Speakers: a --single source is one speaker (zoengjyutgaai: one actor); a --group source is split by the given columns (teacher: voice prompt x mode); every
other source is clustered (average linkage on cosine similarity, per source). `--threshold auto` takes the 5th percentile of the similarity between
random pairs of a --single source (same speaker by construction): two clusters merge when their mean similarity is at least that.
Writes <out> (.npz: ids, spk, speaker) and <out>.tsv (id, source, speaker, cluster size, partner id) and prints the cluster statistics.
"""
import argparse
import glob
import os
import sys

import numpy as np


def load_source(pattern, extra_cols=()):
    """(ids, x-vectors (N, 192) float32, {col: values}) of one source: a dataset directory or a glob of shard directories (datasets.load_from_disk)."""
    import datasets

    paths = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
    if not paths:
        raise SystemExit(f"no dataset matches {pattern}")
    ids, vecs, extra = [], [], {c: [] for c in extra_cols}
    for p in paths:
        ds = datasets.load_from_disk(p)
        cols = ["id", "spk_emb"] + [c for c in extra_cols if c in ds.column_names]
        missing = [c for c in extra_cols if c not in ds.column_names]
        if missing:
            raise SystemExit(f"{p}: no column {missing}")
        t = ds.select_columns(cols).with_format("numpy")
        ids += [str(i) for i in t["id"]]
        vecs.append(np.stack(t["spk_emb"]).astype(np.float32))
        for c in extra_cols:
            extra[c] += list(t[c])
    return ids, np.concatenate(vecs), extra


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def pair_sims(u, n_pairs, rng):
    """Cosine similarity of random distinct pairs of rows of the unit vectors u."""
    a = rng.integers(0, len(u), n_pairs)
    b = rng.integers(0, len(u) - 1, n_pairs)
    b = b + (b >= a)
    return np.einsum("ij,ij->i", u[a], u[b])


def cluster(u, threshold):
    """Labels 0..k-1: average-linkage clusters whose mean pairwise cosine similarity is >= threshold."""
    from scipy.cluster.hierarchy import fcluster, linkage

    if len(u) == 1:
        return np.zeros(1, dtype=int)
    z = linkage(u.astype(np.float64), method="average", metric="cosine")
    return fcluster(z, t=1.0 - threshold, criterion="distance") - 1


def assign(labels, vecs, mode, rng):
    """New vector per row and the partner row index (-1: own vector kept / mean), from the speaker labels."""
    out = vecs.copy()
    partner = np.full(len(labels), -1)
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        if len(idx) < 2:
            continue
        if mode == "mean":
            out[idx] = vecs[idx].mean(0)
        else:
            j = rng.integers(0, len(idx) - 1, len(idx))
            j = j + (j >= np.arange(len(idx)))  # another member, never the row itself
            partner[idx] = idx[j]
            out[idx] = vecs[idx[j]]
    return out, partner


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="append", required=True, help="name=dataset path or glob (repeat)")
    ap.add_argument("--single", action="append", default=[], help="a source that is one speaker")
    ap.add_argument("--group", action="append", default=[], help="name=col1,col2: speakers of that source are its groups by these columns")
    ap.add_argument("--mode", choices=["swap", "mean"], default="swap")
    ap.add_argument("--threshold", default="auto", help="cosine similarity for clustering, or `auto` (5th percentile of same-speaker pairs of a --single source)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    sources = dict(s.split("=", 1) for s in a.source)
    groups = {k: v.split(",") for k, v in (g.split("=", 1) for g in a.group)}
    loaded = {n: load_source(p, groups.get(n, ())) for n, p in sources.items()}
    for n, (ids, vecs, _) in loaded.items():
        print(f"{n}: {len(ids)} rows", flush=True)

    if a.threshold == "auto":
        if not a.single:
            raise SystemExit("--threshold auto needs a --single source (same-speaker pairs)")
        s = pair_sims(unit(loaded[a.single[0]][1]), 20000, rng)
        thr = float(np.percentile(s, 5))
        print(f"same-speaker pairs ({a.single[0]}): cosine median {np.median(s):.3f}, 5th pct {thr:.3f}, 1st pct {np.percentile(s, 1):.3f} -> threshold {thr:.3f}", flush=True)
    else:
        thr = float(a.threshold)

    all_ids, all_vec, all_spk, all_src, all_size, all_partner = [], [], [], [], [], []
    for n, (ids, vecs, extra) in loaded.items():
        u = unit(vecs)
        if n in a.single:
            labels = np.zeros(len(ids), dtype=int)
        elif n in groups:
            keys = list(zip(*[[str(x) for x in extra[c]] for c in groups[n]]))
            names = {k: i for i, k in enumerate(sorted(set(keys)))}
            labels = np.array([names[k] for k in keys])
        else:
            labels = cluster(u, thr)
        sizes = np.bincount(labels)
        size_of = sizes[labels]
        k = len(sizes)
        within = [float(np.median(pair_sims(u[labels == lab], 2000, rng))) for lab in range(k) if sizes[lab] >= 2]
        cent = unit(np.stack([vecs[labels == lab].mean(0) for lab in range(k)]))
        between = cent @ cent.T
        np.fill_diagonal(between, np.nan)
        print(f"{n}: {k} speakers; sizes median {int(np.median(sizes))}, max {sizes.max()}; rows in one-clip speakers {int((size_of == 1).sum())} ({100 * (size_of == 1).mean():.1f}%, keep their own vector); "
              f"within-speaker median cosine {np.median(within) if within else float('nan'):.3f}; max centroid cosine between speakers {np.nanmax(between) if k > 1 else float('nan'):.3f}", flush=True)
        new, partner = assign(labels, vecs, a.mode, rng)
        if a.mode == "swap":
            moved = partner >= 0
            if moved.any():
                own = np.einsum("ij,ij->i", u[moved], unit(new[moved]))
                print(f"   swap: {int(moved.sum())} rows get another clip's vector; cosine to their own: median {np.median(own):.3f}", flush=True)
        all_ids += ids
        all_vec.append(new)
        all_spk += [f"{n}_{lab}" for lab in labels]
        all_src += [n] * len(ids)
        all_size += list(size_of)
        all_partner += [ids[p] if p >= 0 else "" for p in partner]

    # The same id twice inside one source (a zjg clip that sits in two shards) is the same clip: keep the first. The same id in two sources is an error.
    first, src_of, keep = {}, {}, []
    for i, (rid, src) in enumerate(zip(all_ids, all_src)):
        if rid in first:
            if src_of[rid] != src:
                raise SystemExit(f"row id {rid} is in both {src_of[rid]} and {src}")
            continue
        first[rid], src_of[rid] = i, src
        keep.append(i)
    if len(keep) < len(all_ids):
        from collections import Counter

        dups = sorted(r for r, c in Counter(all_ids).items() if c > 1)[:50]
        print(f"{len(all_ids) - len(keep)} repeated ids inside a source (first copy kept){': ' + ', '.join(dups) if dups else ''}", flush=True)
    keep = np.array(keep)
    all_vec = [np.concatenate(all_vec)[keep]]
    all_ids, all_src, all_spk, all_size, all_partner = ([x[i] for i in keep] for x in (all_ids, all_src, all_spk, all_size, all_partner))
    ids = np.array(all_ids)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    np.savez(a.out, ids=ids, spk=np.concatenate(all_vec).astype(np.float32), speaker=np.array(all_spk))
    with open(a.out + ".tsv", "w", encoding="utf-8") as f:
        f.write("id\tsource\tspeaker\tspeaker_rows\tpartner\n")
        for row in zip(all_ids, all_src, all_spk, all_size, all_partner):
            f.write("\t".join(str(x) for x in row) + "\n")
    print(f"wrote {a.out} ({len(ids)} rows, mode {a.mode}, threshold {thr:.3f}) and {a.out}.tsv", flush=True)


if __name__ == "__main__":
    sys.exit(main())
