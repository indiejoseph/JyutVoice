"""Train Stage 2 (FlowDurationPredictor), StyleFlowPrior, and Stage 3 (ProsodyCFM) on cached encoder features
for clean A/B ablations between pointwise (W0) and Fix #1 full-backbone ODE + StyleFlowPrior (W1).

Modes:
  --mode prior      Fit delivery-vector stats and train StyleFlowPrior (~0.26M, <3 min on RTX 3080).
  --mode duration   Train FlowDurationPredictor (pointwise or velocity="ode" with --style-prior).
  --mode prosody    Train ProsodyCFM (pointwise or velocity="ode" with --style-prior).

Every cache `.pt` is built by `scripts/build_prosody_cache.py` (train/valid lists of dicts with x, mu, dur, h, ids, spk).
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from jyutvoice.models.flow_duration_predictor import FlowDurationPredictor, clause_position  # noqa: E402
from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402
from jyutvoice.models.style_flow import DELIVERY_DIM, StyleFlowPrior, compute_delivery_vector  # noqa: E402


def punct_ids():
    from jyutvoice.text.symbols import punctuations, symbols

    return torch.tensor(sorted({symbols.index(p) for p in punctuations if p in symbols}))


def attn_from_durations(dur: torch.Tensor, t_mel: int) -> torch.Tensor:
    cum = dur.cumsum(-1)
    start = cum - dur
    frames = torch.arange(t_mel, device=dur.device)[None, None, :]
    return ((frames >= start[:, :, None]) & (frames < cum[:, :, None])).float()


def length_batches(rows, batch_size: int, shuffle: bool, rng, key: str = "h"):
    order = np.argsort([r[key].shape[0] for r in rows], kind="stable")
    groups = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(groups)
    return groups


def make_batch(rows, device, punct: torch.Tensor, edge: int = 3, need_mel: bool = True):
    B = len(rows)
    tt = max(r["x"].shape[0] for r in rows)
    x = torch.zeros(B, 192, tt)
    mu = torch.zeros(B, 80, tt)
    dur = torch.zeros(B, tt, dtype=torch.long)
    ids = torch.zeros(B, tt, dtype=torch.long)
    x_lengths = torch.zeros(B, dtype=torch.long)
    for i, r in enumerate(rows):
        n = r["x"].shape[0]
        x[i, :, :n] = r["x"].float().T
        mu[i, :, :n] = r["mu"].float().T
        dur[i, :n] = r["dur"].long()
        ids[i, :n] = r["ids"].long()
        x_lengths[i] = n

    x_mask = (torch.arange(tt)[None] < x_lengths[:, None]).float().unsqueeze(1)
    pause = torch.isin(ids, punct)
    for i, n in enumerate(x_lengths.tolist()):
        pause[i, :edge] = True
        pause[i, max(0, n - edge) : n] = True
    pause &= x_mask[:, 0].bool()
    clause = clause_position(pause, x_mask)
    spk = F.normalize(torch.stack([r["spk"] for r in rows]).float(), dim=1)

    out = dict(
        x=x.to(device, non_blocking=True),
        mu=mu.to(device, non_blocking=True),
        dur=dur.to(device, non_blocking=True),
        x_lengths=x_lengths.to(device, non_blocking=True),
        x_mask=x_mask.to(device, non_blocking=True),
        pause=pause.to(device, non_blocking=True),
        clause=clause.to(device, non_blocking=True),
        spk=spk.to(device, non_blocking=True),
    )

    if need_mel:
        ty = max(r["h"].shape[0] for r in rows)
        h = torch.zeros(B, 80, ty)
        y_lengths = torch.zeros(B, dtype=torch.long)
        for i, r in enumerate(rows):
            m = r["h"].shape[0]
            h[i, :, :m] = r["h"].float().T
            y_lengths[i] = m
        h = h.to(device, non_blocking=True)
        y_lengths = y_lengths.to(device, non_blocking=True)
        y_mask = (torch.arange(ty, device=device)[None] < y_lengths[:, None]).float().unsqueeze(1)
        attn = attn_from_durations(out["dur"], ty)
        mu_y = torch.matmul(out["mu"], attn)
        h_text_y = torch.matmul(out["x"], attn)
        out.update(h=h, y_lengths=y_lengths, y_mask=y_mask, attn=attn, mu_y=mu_y, h_text_y=h_text_y)

    return out


def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float):
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1.0 - decay)


def load_caches(paths, repeats, max_rows: int = 0):
    train, valids = [], {}
    for path, rep in zip(paths, repeats):
        c = torch.load(path, map_location="cpu", weights_only=False)
        rows = c["train"][:max_rows] if max_rows else c["train"]
        train += rows * rep
        name = os.path.splitext(os.path.basename(path))[0]
        valids[name] = c["valid"]
        print(f"loaded {path}: {len(rows)} train x{rep}, {len(c['valid'])} valid", flush=True)
    return train, valids


def load_style_prior(path: str, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    prior = StyleFlowPrior(**ck["model_config"]).to(device)
    prior.load_state_dict(ck["ema"])
    return prior.eval()


def train_prior(a, train, valids, device, punct):
    # Compute global delivery vector mean & std over a pass of train rows
    zs = []
    rng = np.random.default_rng(a.seed)
    for idx in length_batches(train, a.batch_size, False, rng, key="h"):
        b = make_batch([train[i] for i in idx], device, punct, need_mel=True)
        z = compute_delivery_vector(b["dur"], b["pause"], b["x_mask"], h=b["h"], mu_y=b["mu_y"], y_mask=b["y_mask"])
        zs.append(z.cpu())
    z_all = torch.cat(zs, dim=0)
    z_mean, z_std = z_all.mean(0), z_all.std(0).clamp_min(1e-3)
    print("delivery stats mean:", [round(float(v), 3) for v in z_mean], "std:", [round(float(v), 3) for v in z_std], flush=True)

    prior = StyleFlowPrior(text_dim=192, style_dim=DELIVERY_DIM, hidden_dim=128, n_layers=3).to(device)
    prior.set_stats(z_mean, z_std)
    ema = copy.deepcopy(prior).eval()
    opt = torch.optim.AdamW(prior.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = a.epochs * len(length_batches(train, a.batch_size, False, rng, key="h"))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, steps), pct_start=0.05)

    os.makedirs(a.out_dir, exist_ok=True)
    best, t0 = float("inf"), time.time()
    amp = device.type == "cuda"
    for epoch in range(1, a.epochs + 1):
        prior.train()
        tl, n = 0.0, 0
        for idx in length_batches(train, a.batch_size, True, rng, key="h"):
            b = make_batch([train[i] for i in idx], device, punct, need_mel=True)
            z_raw = compute_delivery_vector(b["dur"], b["pause"], b["x_mask"], h=b["h"], mu_y=b["mu_y"], y_mask=b["y_mask"])
            z_norm = prior.normalise(z_raw)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = prior.compute_loss(b["x"], b["x_mask"], z_norm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
            opt.step()
            sched.step()
            ema_update(ema, prior, a.ema)
            tl += float(loss)
            n += 1

        ema.eval()
        vtot, vn = 0.0, 0
        torch.manual_seed(0)
        with torch.no_grad():
            for rows in valids.values():
                for idx in length_batches(rows, a.batch_size, False, rng, key="h"):
                    b = make_batch([rows[i] for i in idx], device, punct, need_mel=True)
                    z_raw = compute_delivery_vector(b["dur"], b["pause"], b["x_mask"], h=b["h"], mu_y=b["mu_y"], y_mask=b["y_mask"])
                    z_norm = ema.normalise(z_raw)
                    vtot += float(ema.compute_loss(b["x"], b["x_mask"], z_norm)) * len(idx)
                    vn += len(idx)
        vl = vtot / max(1, vn)
        star = ""
        if vl < best:
            best = vl
            torch.save({"model_config": prior.config, "ema": ema.state_dict(), "epoch": epoch, "val": vl}, os.path.join(a.out_dir, "style_prior_best.pt"))
            star = " *"
        print(f"[prior] epoch {epoch:2d} train {tl/max(1,n):.4f} val(ema) {vl:.4f} {time.time()-t0:.0f}s{star}", flush=True)
    print(f"[prior] done; best val {best:.4f}", flush=True)


def train_duration(a, train, valids, device, punct):
    prior = load_style_prior(a.style_prior, device) if a.style_prior else None
    user = json.loads(a.model)
    base = dict(
        in_channels=192, filter_channels=256, n_layers=4, kernel_size=5, p_dropout=0.1,
        bert_dim=0, cfg_dropout=0.0 if user.get("velocity") == "ode" else 0.15,
        grad_scale=1.0, infer_cfg_scale=0.0, infer_temperature=1.0,
    )
    if prior is not None and "style_dim" not in user:
        user["style_dim"] = prior.style_dim
    cfg = {**base, **user}
    model = FlowDurationPredictor(**cfg).to(device)
    ema = copy.deepcopy(model).eval()
    print(f"[dp] {sum(p.numel() for p in model.parameters())/1e6:.2f}M params | cfg={json.dumps(cfg)}", flush=True)

    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    steps = a.epochs * len(length_batches(train, a.batch_size, False, rng, key="x"))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, steps), pct_start=0.05)

    os.makedirs(a.out_dir, exist_ok=True)
    val_all = [r for v in valids.values() for r in v]
    pace_rows = [val_all[i] for i in np.random.default_rng(0).permutation(len(val_all))[:256]]
    best, t0 = float("inf"), time.time()
    amp = device.type == "cuda"
    need_mel = prior is not None

    for epoch in range(1, a.epochs + 1):
        model.train()
        tl, n = 0.0, 0
        for idx in length_batches(train, a.batch_size, True, rng, key="x"):
            b = make_batch([train[i] for i in idx], device, punct, need_mel=need_mel)
            style_z = None
            if prior is not None:
                if a.style_prior_prob > 0.0 and rng.random() < a.style_prior_prob:
                    with torch.no_grad():
                        style_z = prior.sample(b["x"], b["x_mask"], n_steps=8, temperature=0.8)
                else:
                    z_raw = compute_delivery_vector(b["dur"], b["pause"], b["x_mask"], h=b["h"], mu_y=b["mu_y"], y_mask=b["y_mask"])
                    style_z = prior.normalise(z_raw)
                    if a.style_noise > 0.0:
                        style_z = style_z + a.style_noise * torch.randn_like(style_z)
            g = b["spk"] if model.spk_proj is not None else None
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = model.compute_loss(
                    b["x"], b["x_mask"], b["dur"].unsqueeze(1).float(), b["x_lengths"],
                    g=g, pause_mask=b["pause"], clause_pos=b["clause"], style_z=style_z,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema_update(ema, model, a.ema)
            tl += float(loss)
            n += 1

        ema.eval()
        per = {}
        torch.manual_seed(0)
        with torch.no_grad():
            for nm, rows in valids.items():
                vt, vn = 0.0, 0
                for idx in length_batches(rows, a.batch_size, False, rng, key="x"):
                    b = make_batch([rows[i] for i in idx], device, punct, need_mel=False)
                    style_z = prior.sample(b["x"], b["x_mask"], n_steps=8, temperature=0.7) if prior is not None else None
                    g = b["spk"] if ema.spk_proj is not None else None
                    vt += float(ema.compute_loss(
                        b["x"], b["x_mask"], b["dur"].unsqueeze(1).float(), b["x_lengths"],
                        g=g, pause_mask=b["pause"], clause_pos=b["clause"], style_z=style_z,
                    )) * len(idx)
                    vn += len(idx)
                per[nm] = vt / max(1, vn)
            # Pace stats on 256 val rows
            s_raw = s_ceil = r_tot = 0.0
            for idx in length_batches(pace_rows, 32, False, rng, key="x"):
                b = make_batch([pace_rows[i] for i in idx], device, punct, need_mel=False)
                style_z = prior.sample(b["x"], b["x_mask"], n_steps=8, temperature=0.7) if prior is not None else None
                g = b["spk"] if ema.spk_proj is not None else None
                t_sp, t_pa = (a.val_temp_speech, a.val_temp_pause)
                temp = torch.where(b["pause"].unsqueeze(1), torch.full_like(b["x_mask"], t_pa), torch.full_like(b["x_mask"], t_sp))
                logw = ema(b["x"], b["x_mask"], g=g, temperature=temp, pause_mask=b["pause"], clause_pos=b["clause"], style_z=style_z, n_steps=a.sample_steps)
                raw = torch.exp(logw) * b["x_mask"]
                s_raw += float(raw.sum())
                s_ceil += float((torch.ceil(raw) * b["x_mask"]).sum())
                r_tot += float(b["dur"].float().sum())
        vl = float(np.mean(list(per.values())))
        star = ""
        if vl < best:
            best = vl
            torch.save({"model_config": cfg, "ema": ema.state_dict(), "epoch": epoch, "val": vl, "style_prior": a.style_prior}, os.path.join(a.out_dir, "duration_best.pt"))
            star = " *"
        torch.save({"model_config": cfg, "ema": ema.state_dict(), "epoch": epoch, "val": vl, "style_prior": a.style_prior}, os.path.join(a.out_dir, "duration_last.pt"))
        pstr = " ".join(f"{k[-10:]}={v:.4f}" for k, v in per.items())
        print(f"[dp] epoch {epoch:2d} train {tl/max(1,n):.4f} val(ema) {vl:.4f} [{pstr}] len x{s_raw/max(1,r_tot):.3f} raw / x{s_ceil/max(1,r_tot):.3f} ceil {time.time()-t0:.0f}s{star}", flush=True)
    print(f"[dp] done; best val {best:.4f}", flush=True)


def train_prosody(a, train, valids, device, punct):
    prior = load_style_prior(a.style_prior, device) if a.style_prior else None
    user = json.loads(a.model)
    base = dict(
        in_channels=80, text_channels=192, hidden_channels=256, n_blocks=6, kernel_size=7,
        p_dropout=0.1, cfg_dropout=0.0 if user.get("velocity") == "ode" else 0.15,
    )
    if prior is not None and "style_dim" not in user:
        user["style_dim"] = prior.style_dim
    cfg = {**base, **user}
    model = ProsodyCFM(**cfg).to(device)
    ema = copy.deepcopy(model).eval()
    print(f"[prosody] {sum(p.numel() for p in model.parameters())/1e6:.2f}M params | cfg={json.dumps(cfg)}", flush=True)

    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    steps_per_ep = len(length_batches(train, a.batch_size, False, rng, key="h"))
    total = max(1, a.epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))

    os.makedirs(a.out_dir, exist_ok=True)
    best, step, t0 = float("inf"), 0, time.time()
    amp = device.type == "cuda"

    for epoch in range(1, a.epochs + 1):
        model.train()
        tl, n = 0.0, 0
        for idx in length_batches(train, a.batch_size, True, rng, key="h"):
            b = make_batch([train[i] for i in idx], device, punct, need_mel=True)
            style_z = None
            if prior is not None:
                if a.style_prior_prob > 0.0 and rng.random() < a.style_prior_prob:
                    with torch.no_grad():
                        style_z = prior.sample(b["x"], b["x_mask"], n_steps=8, temperature=0.8)
                else:
                    z_raw = compute_delivery_vector(b["dur"], b["pause"], b["x_mask"], h=b["h"], mu_y=b["mu_y"], y_mask=b["y_mask"])
                    style_z = prior.normalise(z_raw)
                    if a.style_noise > 0.0:
                        style_z = style_z + a.style_noise * torch.randn_like(style_z)
            g = b["spk"] if model.spk_proj is not None else None
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = model.compute_loss(
                    decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"],
                    y_mask=b["y_mask"], y_lengths=b["y_lengths"], g=g, style_z=style_z,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            ema_update(ema, model, min(a.ema, (1 + step) / (10 + step)))
            tl += float(loss)
            n += 1

        ema.eval()
        per = {}
        torch.manual_seed(0)
        with torch.no_grad():
            for nm, rows in valids.items():
                vt, vn = 0.0, 0
                for idx in length_batches(rows, a.batch_size, False, rng, key="h"):
                    b = make_batch([rows[i] for i in idx], device, punct, need_mel=True)
                    style_z = prior.sample(b["x"], b["x_mask"], n_steps=8, temperature=0.7) if prior is not None else None
                    g = b["spk"] if ema.spk_proj is not None else None
                    vt += float(ema.compute_loss(
                        decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"],
                        y_mask=b["y_mask"], y_lengths=b["y_lengths"], g=g, style_z=style_z,
                    )) * len(idx)
                    vn += len(idx)
                per[nm] = vt / max(1, vn)
        vl = float(np.mean(list(per.values())))
        star = ""
        if vl < best:
            best = vl
            torch.save({"model_config": cfg, "ema": ema.state_dict(), "epoch": epoch, "val_loss": vl, "style_prior": a.style_prior}, os.path.join(a.out_dir, "prosody_cfm_best.pt"))
            star = " *"
        torch.save({"model_config": cfg, "ema": ema.state_dict(), "epoch": epoch, "val_loss": vl, "style_prior": a.style_prior}, os.path.join(a.out_dir, "prosody_cfm_last.pt"))
        pstr = " ".join(f"{k[-10:]}={v:.4f}" for k, v in per.items())
        print(f"[prosody] epoch {epoch:2d} train {tl/max(1,n):.4f} val(ema) {vl:.4f} [{pstr}] lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s{star}", flush=True)
    print(f"[prosody] done; best val {best:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["prior", "duration", "prosody"])
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--repeat", type=int, nargs="+")
    ap.add_argument("--model", default="{}")
    ap.add_argument("--style-prior", help="path to style_prior_best.pt (enables shared delivery conditioning)")
    ap.add_argument("--style-noise", type=float, default=0.0, help="Gaussian jitter std added to normalised style_z during training (prevents DP overfitting exact z_raw)")
    ap.add_argument("--style-prior-prob", type=float, default=0.0, help="fraction of training batches using prior.sample() instead of ground-truth z_raw")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--sample-steps", type=int, default=8)
    ap.add_argument("--val-temp-speech", type=float, default=0.3)
    ap.add_argument("--val-temp-pause", type=float, default=1.0)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    repeats = a.repeat or [1] * len(a.cache)
    assert len(repeats) == len(a.cache)
    train, valids = load_caches(a.cache, repeats, max_rows=a.max_rows)
    punct = punct_ids()

    if a.mode == "prior":
        train_prior(a, train, valids, device, punct)
    elif a.mode == "duration":
        train_duration(a, train, valids, device, punct)
    else:
        train_prosody(a, train, valids, device, punct)


if __name__ == "__main__":
    main()
