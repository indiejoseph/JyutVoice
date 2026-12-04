"""Select ~1,000 h high-quality, speaker-balanced conversational Cantonese from Genkai's
`speech-dataset-final/diar_run/final_v37/*.parquet` for Set E, maximizing reuse of existing
`jyutvoice-zjg/s1/cache/s1ds_*.meta.npz` features and reserving 5% of `group`s as a strictly
speaker-disjoint validation split.

Outputs under --out-dir:
  - v37_meta.parquet         (seg_id, text, group, src, dur_s, dnsmos_ovrl, f0_std_st, pause_start, pause_dur, in_s1ds, is_val)
  - v37_need_featurize.txt   (seg_ids not in existing s1ds cache, for scripts/featurize_s1_rows.py --select)
  - v37_val_ids.txt          (seg_ids in held-out 5% groups)
  - v37_summary.json         (counts, hours, overlap, digit stats)
"""
import argparse
import glob
import json
import os
import random
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
DIGIT_RE = re.compile(r"[0-9]")


def load_s1ds_ids(s1_cache_dir: str) -> set:
    ids = set()
    for p in sorted(glob.glob(os.path.join(s1_cache_dir, "s1ds_*.meta.npz"))):
        z = np.load(p, allow_pickle=True)
        for cid in z["ids"]:
            ids.add(str(cid))
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v37-glob", required=True)
    ap.add_argument("--s1-cache", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-hours", type=float, default=1000.0)
    ap.add_argument("--min-dnsmos", type=float, default=3.20)
    ap.add_argument("--max-per-group", type=int, default=20)
    ap.add_argument("--val-group-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261202)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    s1_ids = load_s1ds_ids(a.s1_cache)
    print(f"Loaded {len(s1_ids)} existing s1ds ids from {a.s1_cache}", flush=True)

    files = sorted(glob.glob(os.path.expanduser(a.v37_glob)))
    assert files, f"no parquet shards matching {a.v37_glob}"
    cols = [
        "seg_id", "text", "dur_s", "dnsmos_ovrl", "sigmos_ovrl", "music", "sung",
        "voiced_frac", "max_gap_s", "f0_std_st", "group", "src", "pause_start", "pause_dur",
    ]

    # Collect clean candidates grouped by `group`
    by_group = {}
    scanned, passed_hard = 0, 0
    for f in files:
        t = pq.read_table(f, columns=cols)
        d = t.to_pydict()
        n = len(d["seg_id"])
        scanned += n
        for i in range(n):
            dur = float(d["dur_s"][i] or 0.0)
            mus = float(d["music"][i] or 0.0)
            sng = float(d["sung"][i] or 0.0)
            vf = float(d["voiced_frac"][i] or 0.0)
            mg = float(d["max_gap_s"][i] or 0.0)
            dns = float(d["dnsmos_ovrl"][i] or 0.0)
            txt = (d["text"][i] or "").strip()
            if (
                mus >= 0.1
                or sng >= 0.1
                or dur < 2.0
                or dur > 20.0
                or vf < 0.25
                or mg > 1.5
                or dns < a.min_dnsmos
                or not txt
                or len(txt) > 400
                or not CJK_RE.search(txt)
            ):
                continue
            passed_hard += 1
            sid = str(d["seg_id"][i])
            grp = str(d["group"][i])
            ps = d["pause_start"][i]
            pdur = d["pause_dur"][i]
            rec = (
                sid,
                txt,
                grp,
                str(d["src"][i] or ""),
                dur,
                dns,
                float(d["f0_std_st"][i] or 0.0),
                json.dumps(list(ps)) if ps is not None else "[]",
                json.dumps(list(pdur)) if pdur is not None else "[]",
                sid in s1_ids,
            )
            by_group.setdefault(grp, []).append(rec)

    print(f"Scanned {scanned} clips -> {passed_hard} clean (dnsmos>={a.min_dnsmos}) across {len(by_group)} groups", flush=True)

    # Cap per group: prioritize already-featurized s1ds clips (with small bonus) and highest DNSMOS
    capped = []
    for grp, recs in by_group.items():
        # Rank: DNSMOS + 0.08 bonus for already-featurized s1ds clips so we maximize reuse without sacrificing quality
        recs.sort(key=lambda r: (r[5] + (0.08 if r[9] else 0.0)), reverse=True)
        capped.extend(recs[: a.max_per_group])

    # Sort globally by DNSMOS + 0.08*in_s1ds descending and take up to target_hours
    capped.sort(key=lambda r: (r[5] + (0.08 if r[9] else 0.0)), reverse=True)
    selected = []
    cum_s = 0.0
    target_s = a.target_hours * 3600.0
    seen_ids = set()
    for r in capped:
        if r[0] in seen_ids:
            continue
        seen_ids.add(r[0])
        selected.append(r)
        cum_s += r[4]
        if cum_s >= target_s:
            break

    # Deterministic 5% group-disjoint validation split
    sel_groups = sorted({r[2] for r in selected})
    rng = random.Random(a.seed)
    rng.shuffle(sel_groups)
    n_val_g = max(1, int(round(len(sel_groups) * a.val_group_frac)))
    val_groups = set(sel_groups[:n_val_g])

    df = pd.DataFrame(
        selected,
        columns=[
            "seg_id", "text", "group", "src", "dur_s", "dnsmos_ovrl",
            "f0_std_st", "pause_start", "pause_dur", "in_s1ds",
        ],
    )
    df["is_val"] = df["group"].isin(val_groups)
    df.to_parquet(os.path.join(a.out_dir, "v37_meta.parquet"), index=False)

    need_feat = df.loc[~df["in_s1ds"], "seg_id"].tolist()
    val_ids = df.loc[df["is_val"], "seg_id"].tolist()
    with open(os.path.join(a.out_dir, "v37_need_featurize.txt"), "w", encoding="utf-8") as f:
        for cid in need_feat:
            f.write(cid + "\n")
    with open(os.path.join(a.out_dir, "v37_val_ids.txt"), "w", encoding="utf-8") as f:
        for cid in val_ids:
            f.write(cid + "\n")

    has_digits = int(df["text"].apply(lambda s: bool(DIGIT_RE.search(s))).sum())
    has_pauses = int((df["pause_dur"] != "[]").sum())
    summary = {
        "selected_clips": len(df),
        "selected_hours": round(float(df["dur_s"].sum() / 3600.0), 2),
        "n_groups": len(sel_groups),
        "n_val_groups": len(val_groups),
        "val_clips": len(val_ids),
        "val_hours": round(float(df.loc[df["is_val"], "dur_s"].sum() / 3600.0), 2),
        "reused_s1ds_clips": int(df["in_s1ds"].sum()),
        "reused_s1ds_hours": round(float(df.loc[df["in_s1ds"], "dur_s"].sum() / 3600.0), 2),
        "need_featurize_clips": len(need_feat),
        "need_featurize_hours": round(float(df.loc[~df["in_s1ds"], "dur_s"].sum() / 3600.0), 2),
        "dnsmos_min": round(float(df["dnsmos_ovrl"].min()), 3),
        "dnsmos_median": round(float(df["dnsmos_ovrl"].median()), 3),
        "f0_std_median_st": round(float(df["f0_std_st"].median()), 2),
        "clips_with_digits": has_digits,
        "clips_with_internal_pauses": has_pauses,
    }
    with open(os.path.join(a.out_dir, "v37_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
