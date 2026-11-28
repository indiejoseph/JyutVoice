"""Gate of the ProsodyCFM contour head without listening: sample contours for held-out cache rows and compare their statistics with the real contours of the same rows.

    python scripts/eval_contour_head.py --cache cache_zjgc0.pt --ckpt prosody_cfm_best.pt --split valid --rows 200 --seeds 3 [--expr own|none|<semitones>] [--json out.json]

For every row of the cache that has a contour (`--contours` cache: `ctr` (T, 3) raw units and `ctr_sd`) the head is sampled `--seeds` times with the row's own text-side features and, by default (`--expr own`), the
row's own F0 sd as the expressiveness target (`none`: no target; a number: that target for every row). The sample goes through `contour_for_decoder`, so the numbers are those of what the S2 / S3 decoder would get.
Reported (`jyutvoice/prosody/contour_head.py` has the statistics and their limits, `GATE`):
  f0_sd_st, voiced_frac, f0_jitter_st, energy_sd_db, energy_range_db   mean over rows, real | sampled | ratio | pass
  seed_spread_st   mean over rows of the std across seeds of the f0 of frames voiced in every seed: 0 = the head ignores its noise (a regression), large = anything goes
  expr_corr        Pearson correlation between the row's target F0 sd and the F0 sd of the sample (does the scalar do something; with `--expr own`)
Exit code 1 when a statistic is outside its limit (`--no-fail` to always exit 0).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_prosody_cfm as tp  # noqa: E402
from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402
from jyutvoice.prosody import contour_head as ch  # noqa: E402


def real_contours(rows):
    """Per row: the real contour (3, T) float32 in raw units, or None for a row without one."""
    return [None if r.get("ctr") is None else r["ctr"].float().numpy().T.copy() for r in rows]


def _expr_tensor(expr, b):
    if expr == "own":
        return b["expr"]
    if expr == "none":
        return None
    return torch.full_like(b["expr"], float(expr))


@torch.no_grad()
def sampled_contours(model, rows, device, steps=10, temperature=0.5, ctr_temperature=1.0, expr="own", batch_size=16, seed=0, strength=1.0, min_voiced_run=3):
    """The head's contour for every row, in the decoder's format ((3, T) float32 raw units, `contour_for_decoder`), in the order of `rows`. `expr`: "own" (the row's F0 sd), "none" or a number of
    semitones. decoder_h is sampled too (the two flows share a loop) with the row's own speaker vector."""
    if not getattr(model, "contour", False):
        raise ValueError("this ProsodyCFM has no contour head (contour=False)")
    if expr not in ("own", "none"):
        try:
            float(expr)
        except (TypeError, ValueError):
            raise ValueError(f"expr must be 'own', 'none' or a number of semitones, got {expr!r}") from None
    model = model.eval()
    table = tp.class_table() if getattr(model, "use_mark", False) else None
    out = [None] * len(rows)
    torch.manual_seed(seed)
    for g in tp.length_batches(rows, batch_size, False, __import__("random").Random(0)):
        b = tp.make_batch([rows[i] for i in g], device, table, contour=True)
        _, c = model.sample(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=b["spk"], n_steps=steps, temperature=temperature, mark_y=b.get("mark_y"), dist_y=b.get("dist_y"),
                            pause_y=b["pause_y"], clause_y=b["clause_y"], expr=_expr_tensor(expr, b), ctr_temperature=ctr_temperature)  # fmt: skip
        raw = ch.contour_for_decoder(c, b["y_mask"], strength=strength, min_voiced_run=min_voiced_run)
        for j, i in enumerate(g):
            out[i] = raw[j, :, : int(b["y_lengths"][j])].cpu().numpy()
    return out


def compare_contours(real, sampled):
    """`compare_stats` of the real and the sampled contours (lists of (3, T) arrays; pairs whose real contour is None are left out)."""
    pairs = [(r, s) for r, s in zip(real, sampled) if r is not None]
    return ch.compare_stats([ch.contour_stats(r) for r, _ in pairs], [ch.contour_stats(s) for _, s in pairs])


def seed_spread(per_row):
    """per_row: list over rows of the list of samples (3, T) of that row, one per seed. Mean over rows of the mean over frames voiced in every seed of the std of f0 across seeds; nan without such frames."""
    vals = []
    for samples in per_row:
        if len(samples) < 2:
            continue
        f0 = np.stack([s[0] for s in samples]).astype(np.float64)
        v = np.stack([s[1] > 0.5 for s in samples]).all(0)
        if v.any():
            vals.append(float(f0[:, v].std(0).mean()))
    return float(np.mean(vals)) if vals else float("nan")


def expr_corr(targets, sampled_sd):
    """Pearson correlation of the target F0 sd with the sample's, over the rows where both exist (at least 3); nan otherwise."""
    t, s = np.asarray(targets, dtype=np.float64), np.asarray(sampled_sd, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(s)
    if ok.sum() < 3 or t[ok].std() == 0 or s[ok].std() == 0:
        return float("nan")
    return float(np.corrcoef(t[ok], s[ok])[0, 1])


def evaluate(model, rows, device, steps=10, seeds=3, temperature=0.5, ctr_temperature=1.0, expr="own", batch_size=16, strength=1.0, min_voiced_run=3):
    """The gate numbers for `rows` (only those with a contour count): see the module docstring."""
    rows = [r for r in rows if r.get("ctr") is not None]
    real = real_contours(rows)
    runs = [sampled_contours(model, rows, device, steps, temperature, ctr_temperature, expr, batch_size, seed=s, strength=strength, min_voiced_run=min_voiced_run) for s in range(seeds)]
    flat_real = [r for _ in runs for r in real]
    flat_sampled = [x for run in runs for x in run]
    res = {"n_rows": len(rows), "n_seeds": seeds, "expr": str(expr), "compare": compare_contours(flat_real, flat_sampled)}
    res["seed_spread_st"] = seed_spread([[run[i] for run in runs] for i in range(len(rows))])
    targets = [float(r.get("ctr_sd", float("nan"))) for r in rows]
    sd0 = [ch.contour_stats(x)["f0_sd_st"] for x in runs[0]] if runs else []
    res["expr_corr"] = expr_corr(targets, sd0) if expr == "own" else float("nan")
    return res


def format_report(res):
    lines = [f"{res['n_rows']} rows x {res['n_seeds']} seeds, expressiveness target: {res['expr']}", f"{'statistic':18s} {'real':>9s} {'sampled':>9s} {'ratio':>7s}  gate"]
    for k, v in res["compare"].items():
        if k == "pass":
            continue
        lines.append(f"{k:18s} {v['real']:9.3f} {v['sampled']:9.3f} {v['ratio']:7.2f}  {'ok' if v['pass'] else 'OUT'}")
    lines.append(f"seed_spread_st {res['seed_spread_st']:.3f}   expr_corr {res['expr_corr']:.3f}   gate {'PASS' if res['compare']['pass'] else 'FAIL'}")
    return "\n".join(lines)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ProsodyCFM(**ck["model_config"])
    m.load_state_dict(ck["ema"])
    return m.to(device).eval(), ck


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="valid", choices=["train", "valid"])
    ap.add_argument("--rows", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.5, help="decoder_h noise temperature")
    ap.add_argument("--ctr-temperature", type=float, default=1.0)
    ap.add_argument("--expr", default="own")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--min-voiced-run", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json")
    ap.add_argument("--no-fail", action="store_true")
    ap.add_argument("--symbols-json")
    a = ap.parse_args()
    tp.SYMBOLS_JSON = a.symbols_json
    model, ck = load_model(a.ckpt, a.device)
    cache = torch.load(a.cache, map_location="cpu", weights_only=False)
    rows = [r for r in cache[a.split] if r.get("ctr") is not None][: a.rows]
    expr = a.expr if a.expr in ("own", "none") else float(a.expr)
    res = evaluate(model, rows, a.device, a.steps, a.seeds, a.temperature, a.ctr_temperature, expr, strength=a.strength, min_voiced_run=a.min_voiced_run)
    print(format_report(res))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x)
    sys.exit(0 if (a.no_fail or res["compare"]["pass"]) else 1)


if __name__ == "__main__":
    main()
