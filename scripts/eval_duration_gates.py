"""Section 5 gates of docs/phase1-coupled-delivery.md that can be read off the stage-3 caches (no audio): the duration sampler of a Lightning checkpoint
(set D, pointwise, x-vector) against a Phase 1 sampler (`scripts/train_duration_cache.py` output), on the VALIDATION rows of the same caches.

    python scripts/eval_duration_gates.py --cache C/cache_teacher.pt C/cache_mce.pt C/cache_zjg0.pt ... \\
        --setd runs/dp_lblonly/ckpt/checkpoint_epoch=018.ckpt --phase1 runs/dur_phase1/duration_best.pt [--rows 400]

Measured per sampler, at length scale 1.0 and the shipped temperatures (0.3 speech / 1.0 pause tokens), 8 draws per row:
  pace      sampled / real total frames and pause frames, raw sum(exp(logw)) and per-token ceil (gate 4), overall and per cache
  pauses    sampled / real frames of the pause tokens per punctuation mark (gate 6), and the corr of per-row pause time with the real one
  clauses   corr of per-clause sampled length with the real one (gate 6, phrasing), and of per-row total length (sentence level)
  spread    seed CV of total length across draws (sentence-level length spread), and for the x-vector sampler the spread across 4 other x-vectors of the
            same speaker (gate 2: the Phase 1 sampler has no x-vector, so it is zero by construction)
  coupling  nudge one token's noisy log duration by +1: mean |change of the other tokens' velocity| / |change of its own| (T1; set D's pointwise net: 0)
  latent    (Phase 1 only, gate 5) length / pause spread across z from the prior, and |log(sampled / real)| for z from the clip's own posterior vs from the prior
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from train_duration_cache import BASE, make_batch, punct_ids  # noqa: E402

from jyutvoice.models.flow_duration_predictor import FlowDurationPredictor  # noqa: E402


def load_setd(path, device):
    st = torch.load(path, map_location="cpu", weights_only=False)
    st = st.get("state_dict", st)
    m = FlowDurationPredictor(**{**BASE, "cfg_dropout": 0.15})
    m.load_state_dict({k[3:]: v for k, v in st.items() if k.startswith("dp.")})
    return m.eval().to(device)


def load_phase1(path, device):
    c = torch.load(path, map_location="cpu", weights_only=False)
    m = FlowDurationPredictor(**c["model_config"])
    m.load_state_dict(c["ema"])
    return m.eval().to(device), c


def temps(b, t_speech=0.3, t_pause=1.0):
    return torch.where(b["pause"].unsqueeze(1), torch.full_like(b["mask"], t_pause), torch.full_like(b["mask"], t_speech))


@torch.no_grad()
def sample(model, b, g=None, z=None, seed=0):
    torch.manual_seed(seed)
    kw = dict(pause_mask=b["pause"], clause_pos=b["clause"])
    if model.latent_dim > 0 and z is not None:
        kw["z"] = z
    return torch.exp(model(b["x"], b["mask"], g=g, temperature=temps(b), **kw)) * b["mask"]


def clause_ids(pause, mask):
    """(B, T) clause index of every non-pause valid token (-1 for pause tokens and padding)."""
    ids = torch.full(pause.shape, -1, dtype=torch.long)
    for i in range(pause.shape[0]):
        c, prev = -1, True
        for j in range(pause.shape[1]):
            if not mask[i, 0, j]:
                break
            if pause[i, j]:
                prev = True
                continue
            if prev:
                c += 1
            prev = False
            ids[i, j] = c
    return ids


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--setd", required=True, help="stage-2 Lightning checkpoint with the set D duration sampler")
    ap.add_argument("--phase1", required=True, help="duration_best.pt of train_duration_cache.py")
    ap.add_argument("--rows", type=int, default=400, help="validation rows per cache")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", help="write the numbers here")
    a = ap.parse_args()
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    from jyutvoice.text.symbols import symbols

    punct = punct_ids()
    models = {"setD": load_setd(a.setd, device)}
    models["phase1"], p1 = load_phase1(a.phase1, device)
    print(f"phase1: epoch {p1['epoch']}, val {p1['val']:.4f}, config {json.dumps(p1['model_config'])}")
    rng = np.random.default_rng(0)
    out = {}
    acc = {m: collections.defaultdict(list) for m in models}  # per model: lists over rows
    per_cache = {m: collections.defaultdict(lambda: np.zeros(6)) for m in models}  # s_raw, s_ceil, p_raw, p_ceil, r_tot, r_pau
    cls = {m: collections.defaultdict(lambda: np.zeros(2)) for m in models}  # per punctuation mark: sampled frames, real frames
    clause_pairs = {m: ([], []) for m in models}
    for path in a.cache:
        name = os.path.splitext(os.path.basename(path))[0]
        rows = torch.load(path, map_location="cpu", weights_only=False)["valid"]
        rows = [rows[i] for i in rng.permutation(len(rows))[: a.rows]]
        rows.sort(key=lambda r: r["x"].shape[0])
        for s in range(0, len(rows), 32):
            chunk = rows[s : s + 32]
            b = make_batch(chunk, device, punct)
            real = b["dur"]
            cid = clause_ids(b["pause"].cpu(), b["mask"].cpu()).to(device)
            ids = torch.stack([torch.nn.functional.pad(r["ids"].long(), (0, b["x"].shape[2] - r["ids"].shape[0])) for r in chunk]).to(device)
            for m, model in models.items():
                g = b["spk"] if model.spk_proj is not None else None
                draws = [sample(model, b, g=g, seed=d) for d in range(a.draws)]
                w = draws[0]
                raw, ceil = w, torch.ceil(w) * b["mask"]
                p = b["pause"].unsqueeze(1).float()
                pc = per_cache[m][name]
                pc += np.array([float(raw.sum()), float(ceil.sum()), float((raw * p).sum()), float((ceil * p).sum()), float(real.sum()), float((real * p).sum())])
                tot_s = torch.stack([d.sum((1, 2)) for d in draws])  # (draws, B)
                for i in range(len(chunk)):
                    acc[m]["tot_real"].append(float(real[i].sum()))
                    acc[m]["tot_s"].append(float(tot_s[:, i].mean()))
                    acc[m]["cv"].append(float(tot_s[:, i].std() / tot_s[:, i].mean()))
                    acc[m]["pause_real"].append(float((real[i] * p[i]).sum()))
                    acc[m]["pause_s"].append(float((w[i] * p[i]).sum()))
                    for c in range(int(cid[i].max()) + 1):
                        sel = cid[i] == c
                        clause_pairs[m][0].append(float(real[i, 0][sel].sum()))
                        clause_pairs[m][1].append(float(w[i, 0][sel].sum()))
                    for j in range(int(b["lengths"][i])):
                        if bool(b["pause"][i, j]):
                            sym = symbols[int(ids[i, j])] if int(ids[i, j]) < len(symbols) else "?"
                            sym = sym if sym.strip() and sym not in ("_", "pad") and 3 <= j < int(b["lengths"][i]) - 3 else "edge"
                            cls[m][sym] += np.array([float(w[i, 0, j]), float(real[i, 0, j])])
                if m == "setD" and s == 0:  # x-vector sensitivity: 4 other vectors of the same cache (same speaker mix), same noise
                    lens = []
                    for k in range(4):
                        g2 = torch.roll(b["spk"], shifts=k + 1, dims=0)
                        lens.append(sample(model, b, g=g2, seed=0).sum((1, 2)))
                    lens = torch.stack(lens)
                    acc[m]["xvec_cv"] += (lens.std(0) / lens.mean(0)).tolist()
                if model.latent_dim > 0 and s == 0:
                    zs = [model.sample_prior(b["x"], b["mask"]) for _ in range(a.draws)]
                    ls = torch.stack([sample(model, b, z=z, seed=0).sum((1, 2)) for z in zs])
                    ps = torch.stack([(sample(model, b, z=z, seed=0) * p).sum((1, 2)) for z in zs])
                    acc[m]["z_len_cv"] += (ls.std(0) / ls.mean(0)).tolist()
                    acc[m]["z_pause_sd"] += ps.std(0).tolist()
                    tgt = torch.log(b["dur"].clamp_min(1.0)) * b["mask"]
                    q_mu, _ = model.posterior(tgt, b["pause"], b["mask"])
                    lq = torch.stack([sample(model, b, z=q_mu, seed=d).sum((1, 2)) for d in range(4)]).mean(0)
                    lp = torch.stack([sample(model, b, z=model.prior(b["x"], b["mask"])[0], seed=d).sum((1, 2)) for d in range(4)]).mean(0)
                    r = b["dur"].sum((1, 2))
                    acc[m]["z_err_post"] += (torch.log(lq / r)).abs().tolist()
                    acc[m]["z_err_prior"] += (torch.log(lp / r)).abs().tolist()
                    pr = (b["dur"] * p).sum((1, 2))
                    pq = torch.stack([(sample(model, b, z=q_mu, seed=d) * p).sum((1, 2)) for d in range(4)]).mean(0)
                    pp = torch.stack([(sample(model, b, z=model.prior(b["x"], b["mask"])[0], seed=d) * p).sum((1, 2)) for d in range(4)]).mean(0)
                    acc[m]["z_perr_post"] += ((pq - pr).abs() / (pr + 20)).tolist()
                    acc[m]["z_perr_prior"] += ((pp - pr).abs() / (pr + 20)).tolist()
                if s == 0:  # coupling (T1): nudge one token's noisy log duration, look at the others' velocity
                    nudged = []
                    for i in range(min(16, len(chunk))):
                        n = int(b["lengths"][i])
                        x1 = {k: v[i : i + 1, ..., :n] if v.dim() == 3 else v[i : i + 1, :n] for k, v in b.items() if k in ("x", "mask")}
                        pm1, cl1 = b["pause"][i : i + 1, :n], b["clause"][i : i + 1, :n]
                        g1 = b["spk"][i : i + 1] if model.spk_proj is not None else None
                        z1 = torch.zeros(1, model.latent_dim, device=device) if model.latent_dim > 0 else None
                        with torch.no_grad():
                            cond = model.extract_cond(x1["x"], x1["mask"], g=g1, pause_mask=pm1, clause_pos=cl1, z=z1)
                            wt = (torch.log(real[i : i + 1, :, :n].clamp_min(1)) * 0.5 + torch.randn(1, 1, n, device=device) * 0.5) * x1["mask"]
                            t = torch.tensor([0.5], device=device)
                            v0 = model.forward_velocity(wt, t, cond, x1["mask"])
                            for j in rng.choice(np.arange(3, n - 3), size=min(3, max(1, n - 6)), replace=False):
                                w2 = wt.clone()
                                w2[0, 0, j] += 1.0
                                dv = (model.forward_velocity(w2, t, cond, x1["mask"]) - v0).abs()[0, 0]
                                own = float(dv[j]) + 1e-12
                                nudged.append(float((dv.sum() - dv[j]) / (n - 1)) / own)
                    acc[m]["coupling"] += nudged
    res = {}
    for m in models:
        d = acc[m]
        pcs = {k: v for k, v in per_cache[m].items()}
        tot = sum(pcs.values())
        res[m] = dict(
            len_raw=tot[0] / tot[4], len_ceil=tot[1] / tot[4], pause_raw=tot[2] / tot[5], pause_ceil=tot[3] / tot[5],
            per_cache={k: dict(len_raw=v[0] / v[4], len_ceil=v[1] / v[4], pause_raw=v[2] / v[5]) for k, v in pcs.items()},
            corr_len=corr(d["tot_real"], d["tot_s"]), corr_pause=corr(d["pause_real"], d["pause_s"]), corr_clause=corr(*clause_pairs[m]),
            seed_cv_pct=100 * float(np.mean(d["cv"])), coupling_pct=100 * float(np.mean(d["coupling"])),
            pause_by_mark={k: dict(ratio=float(v[0] / max(v[1], 1)), real_frames=float(v[1])) for k, v in sorted(cls[m].items(), key=lambda kv: -kv[1][1])[:8]},
        )
        if d["xvec_cv"]:
            res[m]["xvec_cv_pct"] = 100 * float(np.mean(d["xvec_cv"]))
        if d["z_len_cv"]:
            res[m].update(z_len_cv_pct=100 * float(np.mean(d["z_len_cv"])), z_pause_sd_frames=float(np.mean(d["z_pause_sd"])), z_err_post=float(np.mean(d["z_err_post"])),
                          z_err_prior=float(np.mean(d["z_err_prior"])), z_perr_post=float(np.mean(d["z_perr_post"])), z_perr_prior=float(np.mean(d["z_perr_prior"])))  # fmt: skip
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
