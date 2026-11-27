"""Train a FlowDurationPredictor (set D or Phase 1 options, docs/phase1-coupled-delivery.md 1b / 2b) on the stage-3 caches of scripts/build_prosody_cache.py.

The caches hold per row the frozen text encoder's states `x` (T, 192), the MAS durations `dur` (T,), the token ids `ids` (T,) and the x-vector `spk`: all the
duration sampler needs, with no MAS rerun and no text front end. The pause mask is rebuilt from `ids` with the datamodule / ONNX rule (punctuation + the 3
edge tokens), for EVERY row: the Lightning stage-2 path only has it on teacher rows (the ones with silence flags), which would leave a Phase 1 model with
an input it sees on a fraction of the data.

First Phase 1 run: set D stage 2's mix (teacher x1, MCE x2, zjg0-3 x1; no corpus cache, which stage 2 never trained the duration sampler on), so the
architecture is not confounded with the data:
    python scripts/train_duration_cache.py --cache C/cache_teacher.pt C/cache_mce.pt C/cache_zjg{0,1,2,3}.pt --repeat 1 2 1 1 1 1 --out-dir runs/dur_phase1 \\
        --model '{"spk_embed_dim": 0, "norm": "channel", "velocity": "coupled", "pause_embed": true, "clause_pos": true, "latent_dim": 4,
                  "aux_total_weight": 0.1, "kl_weight": 0.01}'

Reports per epoch: train / EMA validation loss per cache (z from the posterior), for latent models also the loss with z from the text prior (the
checkpoint is selected on that one: it is what inference does), and on up to 256 validation rows the sampled length and pause time against the real ones
at the shipped temperatures (0.3 speech / 1.0 pauses), as raw sum(exp(logw)) and as per-token ceil: the pace-bias gate (section 5.4).
Rows whose condition is dropped for CFG are left out of the aux total-length loss (in FlowDurationPredictor.compute_loss).
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from jyutvoice.models.flow_duration_predictor import FlowDurationPredictor, clause_position  # noqa: E402

BASE = dict(in_channels=192, filter_channels=256, n_layers=4, kernel_size=5, p_dropout=0.1, bert_dim=0, cfg_dropout=0.15, grad_scale=1.0,
            infer_cfg_scale=0.0, infer_temperature=1.0)  # fmt: skip  (set D's duration sampler; grad_scale 1: the cached x carries no gradient anyway)


def punct_ids():
    from jyutvoice.text.symbols import punctuations, symbols

    return torch.tensor(sorted({symbols.index(p) for p in punctuations if p in symbols}))


def make_batch(rows, device, punct, edge=3):
    B, T = len(rows), max(r["x"].shape[0] for r in rows)
    x = torch.zeros(B, 192, T)
    dur = torch.zeros(B, 1, T)
    ids = torch.zeros(B, T, dtype=torch.long)
    lengths = torch.zeros(B, dtype=torch.long)
    for i, r in enumerate(rows):
        n = r["x"].shape[0]
        x[i, :, :n] = r["x"].float().T
        dur[i, 0, :n] = r["dur"].float()
        ids[i, :n] = r["ids"].long()
        lengths[i] = n
    mask = (torch.arange(T)[None] < lengths[:, None]).float().unsqueeze(1)
    pause = torch.isin(ids, punct)
    for i, n in enumerate(lengths.tolist()):
        pause[i, :edge] = True
        pause[i, max(0, n - edge) : n] = True
    pause &= mask[:, 0].bool()
    spk = torch.nn.functional.normalize(torch.stack([r["spk"] for r in rows]).float(), dim=1)
    out = dict(x=x, mask=mask, dur=dur, lengths=lengths, pause=pause, clause=clause_position(pause, mask), spk=spk)
    return {k: v.to(device) for k, v in out.items()}


def batches(rows, batch_size, shuffle, rng):
    order = np.argsort([r["x"].shape[0] for r in rows], kind="stable")
    groups = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(groups)
    return groups


def loss_of(model, b, latent="posterior"):
    g = b["spk"] if model.spk_proj is not None else None
    kw = {"latent": latent} if model.latent_dim > 0 else {}
    return model.compute_loss(b["x"], b["mask"], b["dur"], b["lengths"], g=g, pause_mask=b["pause"], clause_pos=b["clause"], **kw)


@torch.no_grad()
def val_loss(model, rows, device, punct, batch_size=32, draws=2, latent="posterior"):
    """Mean training loss on `rows` (EMA model, eval mode). latent="prior": z drawn from the text prior, as at inference (latent models only)."""
    model.eval()
    tot, n = 0.0, 0
    torch.manual_seed(0)
    for _ in range(draws):
        for idx in batches(rows, batch_size, False, None):
            b = make_batch([rows[i] for i in idx], device, punct)
            tot += float(loss_of(model, b, latent)) * len(idx)
            n += len(idx)
    return tot / max(1, n)


@torch.no_grad()
def pace_stats(model, rows, device, punct, t_speech=0.3, t_pause=1.0, batch_size=32):
    """Sampled / real total frames and pause frames over `rows`, two ways: raw sum(exp(logw)) (what the aux total loss and cumulative rounding see) and per-token
    ceil(exp(logw)) (synthesise's default rounding, which inflates short tokens). Returns dict(len_raw, len_ceil, pause_raw, pause_ceil)."""
    model.eval()
    torch.manual_seed(0)
    s_raw = s_ceil = p_raw = p_ceil = r_tot = r_pau = 0.0
    for idx in batches(rows, batch_size, False, None):
        b = make_batch([rows[i] for i in idx], device, punct)
        temp = torch.where(b["pause"].unsqueeze(1), torch.full_like(b["mask"], t_pause), torch.full_like(b["mask"], t_speech))
        g = b["spk"] if model.spk_proj is not None else None
        logw = model(b["x"], b["mask"], g=g, temperature=temp, pause_mask=b["pause"], clause_pos=b["clause"])
        raw = torch.exp(logw) * b["mask"]
        ceil = torch.ceil(raw) * b["mask"]
        p = b["pause"].unsqueeze(1).float()
        s_raw += float(raw.sum())
        s_ceil += float(ceil.sum())
        p_raw += float((raw * p).sum())
        p_ceil += float((ceil * p).sum())
        r_tot += float(b["dur"].sum())
        r_pau += float((b["dur"] * p).sum())
    return dict(len_raw=s_raw / max(1.0, r_tot), len_ceil=s_ceil / max(1.0, r_tot), pause_raw=p_raw / max(1.0, r_pau), pause_ceil=p_ceil / max(1.0, r_pau))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--repeat", type=int, nargs="+", help="per cache: how many times its train rows enter an epoch (default 1 each)")
    ap.add_argument("--model", default="{}", help="JSON of FlowDurationPredictor arguments on top of set D's")
    ap.add_argument("--init", help="a stage-2 Lightning checkpoint (or a state dict): its dp.* weights start the model (new layers stay zero-initialised)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--max-rows", type=int, default=0, help="smoke runs: at most this many train rows per cache")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    repeat = a.repeat or [1] * len(a.cache)
    assert len(repeat) == len(a.cache), "one --repeat per --cache"
    train, valid = [], {}
    for path, rep in zip(a.cache, repeat):
        c = torch.load(path, map_location="cpu", weights_only=False)
        rows = c["train"][: a.max_rows] if a.max_rows else c["train"]
        train += rows * rep
        valid[os.path.splitext(os.path.basename(path))[0]] = c["valid"]
        print(f"{path}: {len(rows)} train x{rep}, {len(c['valid'])} valid", flush=True)
    user = json.loads(a.model)
    cfg = {**BASE, **user}
    if user.get("velocity") == "coupled" and "cfg_dropout" not in user:
        cfg["cfg_dropout"] = 0.0  # Phase 1: no guidance at inference, and a dropped row has no length information (a set D control keeps 0.15)
    model = FlowDurationPredictor(**cfg).to(device)
    if a.init:
        st = torch.load(a.init, map_location="cpu", weights_only=False)
        st = st.get("state_dict", st)
        st = {k[len("dp."):]: v for k, v in st.items() if k.startswith("dp.")} or st
        missing, unexpected = model.load_state_dict(st, strict=False)
        print(f"init from {a.init}: missing {missing}, unexpected {unexpected}", flush=True)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {json.dumps(cfg)}: {n_params / 1e6:.2f}M params", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    steps = a.epochs * len(batches(train, a.batch_size, False, None))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, steps), pct_start=0.05)
    punct = punct_ids()
    val_all = [r for v in valid.values() for r in v]
    pace_rows = [val_all[i] for i in np.random.default_rng(0).permutation(len(val_all))[:256]]
    os.makedirs(a.out_dir, exist_ok=True)
    best, t0 = float("inf"), time.time()
    for epoch in range(a.epochs):
        model.train()
        tl, tn, terms = 0.0, 0, {}
        for idx in batches(train, a.batch_size, True, rng):
            b = make_batch([train[i] for i in idx], device, punct)
            loss = loss_of(model, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1.0 - a.ema)
            tl += float(loss)
            tn += 1
            for k, v in model.last_losses.items():
                terms[k] = terms.get(k, 0.0) + v
        per = {k: val_loss(ema, v, device, punct) for k, v in valid.items()}
        vl_post = float(np.mean(list(per.values())))
        vl = vl_post
        prior_txt = ""
        if model.latent_dim > 0:  # select on the loss with z from the prior: what inference uses
            vl = float(np.mean([val_loss(ema, v, device, punct, latent="prior") for v in valid.values()]))
            prior_txt = f" val(ema, z from prior) {vl:.4f}"
        ps = pace_stats(ema, pace_rows, device, punct)
        star = vl < best
        if star:
            best = vl
            torch.save({"model_config": cfg, "ema": ema.state_dict(), "epoch": epoch, "val": vl}, os.path.join(a.out_dir, "duration_best.pt"))
        torch.save({"model_config": cfg, "ema": ema.state_dict(), "model": model.state_dict(), "epoch": epoch, "val": vl}, os.path.join(a.out_dir, "duration_last.pt"))
        tt = " ".join(f"{k} {v / max(1, tn):.4f}" for k, v in terms.items())
        print(f"epoch {epoch:3d} train {tl / max(1, tn):.4f} [{tt}] val(ema) {vl_post:.4f} [" + " ".join(f"{k} {v:.4f}" for k, v in per.items()) + "]" + prior_txt
              + f" length x{ps['len_raw']:.3f} raw / x{ps['len_ceil']:.3f} ceil, pauses x{ps['pause_raw']:.3f} raw / x{ps['pause_ceil']:.3f} ceil"
              + f" lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s" + (" *" if star else ""), flush=True)  # fmt: skip
    print(f"done; best val {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
