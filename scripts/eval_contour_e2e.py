"""Pitch statistics of the renders of `scripts/render_contour_e2e.py` (dev environment, needs pyworld): per voice and condition

  f0_sd      sd of the voiced F0 of the output in semitones (relative to the clip's own voiced median), mean over clips
  ctr_sd     the same for the sampled contour that went in (the contour conditions only)
  ratio      f0_sd / ctr_sd per clip, mean (how much of the asked range the decoder gives back; the S2 gate wants 0.80-1.15)
  corr       Pearson r between the output's f0_rel and the contour's, frames voiced in both (gate: >= 0.80)
  reg        median F0 of the output against the same clip's `cfm10` render, semitones (register shift; gate: within 1 st)
  e_sd       sd of the relative energy channel (dB)
  voiced     voiced fraction of the output

    python scripts/eval_contour_e2e.py --out tmp/e2e/run2 [--json tmp/e2e/run2/pitch.json]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_s2_contours as bc  # noqa: E402
from eval_s2_pitch import pitch_follow_metrics, register_error_st  # noqa: E402

HOP = 480  # 24 kHz / 50 Hz


def clip_stats(path):
    import soundfile as sf

    y, sr = sf.read(path, dtype="float32")
    assert sr == 24000, sr
    ch, st = bc.contour_channels(y.astype(np.float64), len(y) // HOP)
    return ch, st


def cond_expr(cond):
    """`t2_4.5` -> `4.5`; `s3a_none_2` -> `none`; `cfm10` -> None."""
    p = cond.split("_")
    if p[0].startswith("s1"):
        return None
    if p[0] == "t2":
        return "_".join(p[1:])
    if p[0].startswith("s3"):
        return "_".join(p[1:-1])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    wavs = os.path.join(a.out, "wavs")
    conds = sorted(os.listdir(wavs), key=lambda c: (c != "cfm10", c))
    rows = []
    base = {}
    for cond in conds:
        for v in sorted(os.listdir(os.path.join(wavs, cond))):
            for fn in sorted(os.listdir(os.path.join(wavs, cond, v))):
                sid = int(fn[:-4])
                ch, st = clip_stats(os.path.join(wavs, cond, v, fn))
                r = dict(cond=cond, voice=v, sid=sid, f0_sd=st["f0_sd_st"], e_sd=st["energy_sd_db"], voiced=float((ch[:, 1] > 0).mean()), median_hz=st["f0_median_hz"])
                if cond == "cfm10":
                    base[(v, sid)] = st["f0_median_hz"]
                e = cond_expr(cond)
                if e is not None and e != "off":
                    c = np.load(os.path.join(a.out, "ctr", e, v, f"{sid:02d}.npy"))  # (3, T)
                    n = min(len(ch), c.shape[1])
                    pf = pitch_follow_metrics(ch[:n, 0], ch[:n, 1], c[0, :n], c[1, :n])
                    r.update(ctr_sd=pf["sd_src"], ratio=pf["sd_ratio"], corr=pf["corr"], rmse=pf["rmse"])
                rows.append(r)
    for r in rows:
        r["reg"] = register_error_st(r["median_hz"], base.get((r["voice"], r["sid"]), float("nan"))) if r["cond"] != "cfm10" else 0.0
    voices = sorted({r["voice"] for r in rows})
    keys = ("f0_sd", "ctr_sd", "ratio", "corr", "reg", "e_sd", "voiced")
    fmt = lambda x: "   n/a" if not np.isfinite(x) else f"{x:6.2f}"  # noqa: E731
    out = {}
    for v in voices:
        print(f"\n== {v}")
        print(f"{'cond':16s} {'n':>3s} " + " ".join(f"{k:>6s}" for k in keys))
        for cond in conds:
            rs = [r for r in rows if r["voice"] == v and r["cond"] == cond]
            if not rs:
                continue
            m = {k: float(np.nanmean([r.get(k, float("nan")) for r in rs])) if any(np.isfinite(r.get(k, float("nan"))) for r in rs) else float("nan") for k in keys}
            out[f"{v}/{cond}"] = dict(n=len(rs), **m)
            print(f"{cond:16s} {len(rs):3d} " + " ".join(fmt(m[k]) for k in keys))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(summary=out, rows=rows), f, indent=1, default=float)


if __name__ == "__main__":
    main()
