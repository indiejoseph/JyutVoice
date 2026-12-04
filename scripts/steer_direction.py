"""Delivery direction in the speaker-vector space (docs/intmeanflow-decoder-plan.md section 9.3): within ONE narrator, how do the x-vectors of expressive clips differ from those of calm ones?

Reads the `spk` (192-d CAMPPlus) and `ctr_sd` (the clip's voiced F0 sd in semitones, from the real audio) of the ProsodyCFM contour caches, takes the clips in the top / bottom `--frac` of F0 sd and writes

  d_diff      mean unit x-vector of the expressive clips minus that of the calm clips (192,)
  mean_top / mean_bot / mean_all
  sd_top / sd_bot   the F0 sd limits of the two groups
and prints how well the projection on d_diff predicts the F0 sd on held-out rows (Pearson r; a direction that carries delivery must correlate), |d_diff| and cos(mean_top, mean_bot).

    python scripts/steer_direction.py --cache cache_zjgc0.pt cache_zjgc1.pt --out steer_dir.npz [--frac 0.2] [--max-rows 0]
"""
import argparse
import math
import sys

import numpy as np
import torch


def group_means(spk, sd, frac):
    """spk (n, d) unit vectors, sd (n,) -> (mean of the top `frac` by sd, mean of the bottom `frac`, sd limits). NaN sd rows are dropped."""
    ok = np.isfinite(sd)
    spk, sd = spk[ok], sd[ok]
    k = max(1, int(len(sd) * frac))
    order = np.argsort(sd)
    bot, top = order[:k], order[-k:]
    return spk[top].mean(0), spk[bot].mean(0), (float(sd[top].min()), float(sd[bot].max()))


def heldout_corr(spk, sd, d, frac, seed=0):
    """Fit the direction on a random half, report Pearson r between spk.d and sd on the other half."""
    ok = np.isfinite(sd)
    spk, sd = spk[ok], sd[ok]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sd))
    a, b = perm[: len(sd) // 2], perm[len(sd) // 2 :]
    t, bt, _ = group_means(spk[a], sd[a], frac)
    dd = t - bt
    return float(np.corrcoef(spk[b] @ dd, sd[b])[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args()
    spks, sds = [], []
    for path in a.cache:
        cache = torch.load(path, map_location="cpu", weights_only=False)
        rows = cache["train"]
        if a.max_rows:
            rows = rows[: a.max_rows]
        for r in rows:
            if r.get("ctr") is None:
                continue
            spks.append(torch.nn.functional.normalize(r["spk"].float(), dim=0).numpy())
            sds.append(float(r.get("ctr_sd", float("nan"))))
        print(path, len(rows), "rows", flush=True)
        del cache
    spk, sd = np.stack(spks), np.array(sds)
    top, bot, lim = group_means(spk, sd, a.frac)
    d = top - bot
    cos = float(top @ bot / (np.linalg.norm(top) * np.linalg.norm(bot)))
    r = heldout_corr(spk, sd, d, a.frac)
    print(f"{len(sd)} clips, F0 sd mean {np.nanmean(sd):.2f} st, top group >= {lim[0]:.2f}, bottom group <= {lim[1]:.2f}; |d_diff| {np.linalg.norm(d):.3f}, cos(mean_top, mean_bot) {cos:.3f}, held-out r(spk.d, sd) {r:.3f}")
    np.savez(a.out, d_diff=d.astype(np.float32), mean_top=top.astype(np.float32), mean_bot=bot.astype(np.float32), mean_all=spk.mean(0).astype(np.float32), sd_top=lim[0], sd_bot=lim[1], heldout_r=r)


if __name__ == "__main__":
    main()
