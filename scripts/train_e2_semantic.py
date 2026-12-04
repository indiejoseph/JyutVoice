"""Train Arm E2 (SemanticEncoder + E2 Coupled ODE DP + E2 Coupled ODE ProsodyCFM) directly on E1's
Stage-3 caches (`--with-text`: id, text, lang, word2ph, x, mu, dur, h, spk, ids) + optional
`v37_meta.parquet` for unpunctuated internal breath/phrase boundary supervision.

Modes:
  --mode semantic   Build unit vocab and pretrain SemanticEncoder on 4 free per-unit prosody/boundary heads.
  --mode duration   Train E2 Coupled ODE FlowDurationPredictor conditioned on SemanticEncoder (bert_dim) + StyleFlowPrior.
  --mode prosody    Train E2 Coupled ODE ProsodyCFM conditioned on SemanticEncoder (sem_dim) + StyleFlowPrior.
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

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from jyutvoice.models.flow_duration_predictor import FlowDurationPredictor  # noqa: E402
from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402
from jyutvoice.models.semantic import SemanticEncoder, aux_loss  # noqa: E402
from jyutvoice.models.semantic_e2 import (  # noqa: E402
    build_unit_vocab,
    load_v37_pause_map,
    prepare_semantic_batch,
    semantic_to_frame_cond,
    semantic_to_token_cond,
)
from jyutvoice.models.style_flow import compute_delivery_vector  # noqa: E402
from train_fix1_stage23 import (  # noqa: E402
    ema_update,
    length_batches,
    load_caches,
    load_style_prior,
    make_batch,
    punct_ids,
)

AUX_WEIGHTS = [1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0]  # energy, pitch_dyn, stretch, pause_boundary


def load_semantic(path: str, device: torch.device):
    ck = torch.load(path, map_location=device, weights_only=False)
    sem = SemanticEncoder(**ck["sem_config"]).to(device)
    sem.load_state_dict(ck["sem_ema"])
    return sem, ck["vocab"]


def train_semantic_pretrain(a, train, valids, device, punct, pause_map):
    vocab = build_unit_vocab(train, min_count=a.min_vocab_count, max_vocab=a.max_vocab)
    sem = SemanticEncoder(vocab_size=len(vocab), d_model=128, n_layers=4, n_heads=4, d_ff=384, style_dim=64).to(device)
    ema = copy.deepcopy(sem).eval()
    print(f"[e2-sem] vocab={len(vocab)} | {sum(p.numel() for p in sem.parameters())/1e6:.2f}M params", flush=True)

    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(sem.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = a.epochs * len(length_batches(train, a.batch_size, False, rng, key="h"))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, steps), pct_start=0.05)

    os.makedirs(a.out_dir, exist_ok=True)
    best, t0 = float("inf"), time.time()
    amp = device.type == "cuda"
    for epoch in range(1, a.epochs + 1):
        sem.train()
        tl, n = 0.0, 0
        for idx in length_batches(train, a.batch_size, True, rng, key="h"):
            rows = [train[i] for i in idx]
            b = make_batch(rows, device, punct, need_mel=True)
            sb = prepare_semantic_batch(rows, vocab, b, device, pause_map=pause_map, compute_targets=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                out = sem(sb["unit_ids"], sb["unit_mask"])
                loss = aux_loss(out["heads"], sb["target"], sb["target_mask"], AUX_WEIGHTS)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sem.parameters(), 1.0)
            opt.step()
            sched.step()
            ema_update(ema, sem, a.ema)
            tl += float(loss.detach())
            n += 1

        ema.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for vrows in valids.values():
                for idx in length_batches(vrows, a.batch_size, False, rng, key="h"):
                    rows = [vrows[i] for i in idx]
                    b = make_batch(rows, device, punct, need_mel=True)
                    sb = prepare_semantic_batch(rows, vocab, b, device, pause_map=pause_map, compute_targets=True)
                    out = ema(sb["unit_ids"], sb["unit_mask"])
                    vt += float(aux_loss(out["heads"], sb["target"], sb["target_mask"], AUX_WEIGHTS)) * len(idx)
                    vn += len(idx)
        vl = vt / max(1, vn)
        star = ""
        if vl < best:
            best = vl
            torch.save(
                {"sem_config": sem.config, "sem_ema": ema.state_dict(), "vocab": vocab, "epoch": epoch, "val": vl},
                os.path.join(a.out_dir, "semantic_best.pt"),
            )
            star = " *"
        print(f"[e2-sem] epoch {epoch:2d} train {tl/max(1,n):.4f} val(ema) {vl:.4f} {time.time()-t0:.0f}s{star}", flush=True)
    print(f"[e2-sem] done; best val {best:.4f}", flush=True)


def train_e2_duration(a, train, valids, device, punct, pause_map):
    prior = load_style_prior(a.style_prior, device)
    sem, vocab = load_semantic(a.semantic_ckpt, device)
    sem_dim = sem.d_model + sem.style_dim
    user = json.loads(a.model)
    base = dict(
        in_channels=192, filter_channels=256, n_layers=4, kernel_size=5, p_dropout=0.1,
        bert_dim=sem_dim, style_dim=prior.style_dim, spk_embed_dim=0,
        velocity="ode", norm="channel", pause_embed=True, clause_pos=True,
        n_vel_attn=2, vel_heads=4, aux_total_weight=0.1, style_dropout=0.35, cfg_dropout=0.0,
    )
    cfg = {**base, **user}
    model = FlowDurationPredictor(**cfg).to(device)
    ema = copy.deepcopy(model).eval()
    sem_ema = copy.deepcopy(sem).eval()
    print(f"[e2-dp] dp={sum(p.numel() for p in model.parameters())/1e6:.2f}M sem={sum(p.numel() for p in sem.parameters())/1e6:.2f}M", flush=True)

    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": a.lr}, {"params": sem.parameters(), "lr": a.lr * 0.25}],
        weight_decay=0.0,
    )
    steps = a.epochs * len(length_batches(train, a.batch_size, False, rng, key="x"))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 0.25], total_steps=max(1, steps), pct_start=0.05)

    os.makedirs(a.out_dir, exist_ok=True)
    best, t0 = float("inf"), time.time()
    amp = device.type == "cuda"
    for epoch in range(1, a.epochs + 1):
        model.train()
        sem.train()
        tl, n = 0.0, 0
        for idx in length_batches(train, a.batch_size, True, rng, key="x"):
            rows = [train[i] for i in idx]
            b = make_batch(rows, device, punct, need_mel=True)
            sb = prepare_semantic_batch(rows, vocab, b, device, pause_map=pause_map, compute_targets=True)
            if a.style_prior_prob > 0.0 and rng.random() < a.style_prior_prob:
                with torch.no_grad():
                    style_z = prior.sample(b["x"], b["x_mask"], n_steps=8, temperature=0.8)
            else:
                z_raw = compute_delivery_vector(b["dur"], b["pause"], b["x_mask"], h=b["h"], mu_y=b["mu_y"], y_mask=b["y_mask"])
                style_z = prior.normalise(z_raw)
                if a.style_noise > 0.0:
                    style_z = style_z + a.style_noise * torch.randn_like(style_z)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                sem_out = sem(sb["unit_ids"], sb["unit_mask"])
                tok_sem = semantic_to_token_cond(sem_out, sb["unit_of_tok"], b["x_mask"])
                if a.sem_dropout > 0.0:
                    keep = (torch.rand(tok_sem.shape[0], 1, 1, device=device) >= a.sem_dropout).to(tok_sem.dtype)
                    tok_sem = tok_sem * keep
                loss_dp = model.compute_loss(
                    b["x"], b["x_mask"], b["dur"].unsqueeze(1).float(), b["x_lengths"],
                    bert=tok_sem, pause_mask=b["pause"], clause_pos=b["clause"], style_z=style_z,
                )
                loss_aux = aux_loss(sem_out["heads"], sb["target"], sb["target_mask"], AUX_WEIGHTS)
                loss = loss_dp + a.aux_weight * loss_aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(sem.parameters()), 1.0)
            opt.step()
            sched.step()
            ema_update(ema, model, a.ema)
            ema_update(sem_ema, sem, a.ema)
            tl += float(loss_dp.detach())
            n += 1

        ema.eval()
        sem_ema.eval()
        per = {}
        torch.manual_seed(0)
        with torch.no_grad():
            for nm, vrows in valids.items():
                vt, vn = 0.0, 0
                for idx in length_batches(vrows, a.batch_size, False, rng, key="x"):
                    rows = [vrows[i] for i in idx]
                    b = make_batch(rows, device, punct, need_mel=False)
                    sb = prepare_semantic_batch(rows, vocab, b, device, compute_targets=False)
                    style_z = prior.sample(b["x"], b["x_mask"], n_steps=8, temperature=0.7)
                    sem_out = sem_ema(sb["unit_ids"], sb["unit_mask"])
                    tok_sem = semantic_to_token_cond(sem_out, sb["unit_of_tok"], b["x_mask"])
                    vt += float(ema.compute_loss(
                        b["x"], b["x_mask"], b["dur"].unsqueeze(1).float(), b["x_lengths"],
                        bert=tok_sem, pause_mask=b["pause"], clause_pos=b["clause"], style_z=style_z,
                    )) * len(idx)
                    vn += len(idx)
                per[nm] = vt / max(1, vn)
        vl = float(np.mean(list(per.values())))
        star = ""
        payload = {
            "model_config": cfg, "ema": ema.state_dict(), "epoch": epoch, "val": vl,
            "style_prior": a.style_prior, "sem_config": sem.config, "sem_ema": sem_ema.state_dict(), "vocab": vocab,
        }
        if vl < best:
            best = vl
            torch.save(payload, os.path.join(a.out_dir, "duration_best.pt"))
            star = " *"
        torch.save(payload, os.path.join(a.out_dir, "duration_last.pt"))
        pstr = " ".join(f"{k[-8:]}={v:.4f}" for k, v in per.items())
        print(f"[e2-dp] epoch {epoch:2d} train {tl/max(1,n):.4f} val(ema) {vl:.4f} [{pstr}] {time.time()-t0:.0f}s{star}", flush=True)
    print(f"[e2-dp] done; best val {best:.4f}", flush=True)


def train_e2_prosody(a, train, valids, device, punct, pause_map):
    prior = load_style_prior(a.style_prior, device)
    sem, vocab = load_semantic(a.semantic_ckpt, device)
    sem_dim = sem.d_model + sem.style_dim
    user = json.loads(a.model)
    base = dict(
        in_channels=80, text_channels=192, hidden_channels=256, n_blocks=6, kernel_size=7,
        p_dropout=0.1, cfg_dropout=0.0, velocity="ode", norm="channel", spk_embed_dim=0,
        n_ode_attn=2, ode_heads=4, style_dim=prior.style_dim, style_dropout=0.15, sem_dim=sem_dim,
    )
    cfg = {**base, **user}
    model = ProsodyCFM(**cfg).to(device)
    ema = copy.deepcopy(model).eval()
    sem_ema = copy.deepcopy(sem).eval()
    print(f"[e2-pro] pro={sum(p.numel() for p in model.parameters())/1e6:.2f}M sem={sum(p.numel() for p in sem.parameters())/1e6:.2f}M", flush=True)

    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": a.lr}, {"params": sem.parameters(), "lr": a.lr * 0.25}],
        weight_decay=1e-2,
    )
    steps_per_ep = len(length_batches(train, a.batch_size, False, rng, key="h"))
    total = max(1, a.epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))

    os.makedirs(a.out_dir, exist_ok=True)
    best, step, t0 = float("inf"), 0, time.time()
    amp = device.type == "cuda"
    for epoch in range(1, a.epochs + 1):
        model.train()
        sem.train()
        tl, n = 0.0, 0
        for idx in length_batches(train, a.batch_size, True, rng, key="h"):
            rows = [train[i] for i in idx]
            b = make_batch(rows, device, punct, need_mel=True)
            sb = prepare_semantic_batch(rows, vocab, b, device, pause_map=pause_map, compute_targets=True)
            if a.style_prior_prob > 0.0 and rng.random() < a.style_prior_prob:
                with torch.no_grad():
                    style_z = prior.sample(b["x"], b["x_mask"], n_steps=8, temperature=0.8)
            else:
                z_raw = compute_delivery_vector(b["dur"], b["pause"], b["x_mask"], h=b["h"], mu_y=b["mu_y"], y_mask=b["y_mask"])
                style_z = prior.normalise(z_raw)
                if a.style_noise > 0.0:
                    style_z = style_z + a.style_noise * torch.randn_like(style_z)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                sem_out = sem(sb["unit_ids"], sb["unit_mask"])
                sem_y = semantic_to_frame_cond(sem_out, sb["unit_of_tok"], b["attn"], b["y_mask"])
                if a.sem_dropout > 0.0:
                    keep = (torch.rand(sem_y.shape[0], 1, 1, device=device) >= a.sem_dropout).to(sem_y.dtype)
                    sem_y = sem_y * keep
                loss_pro = model.compute_loss(
                    decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"],
                    y_mask=b["y_mask"], y_lengths=b["y_lengths"], sem_y=sem_y, style_z=style_z,
                )
                loss_aux = aux_loss(sem_out["heads"], sb["target"], sb["target_mask"], AUX_WEIGHTS)
                loss = loss_pro + a.aux_weight * loss_aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(sem.parameters()), 1.0)
            opt.step()
            sched.step()
            step += 1
            d = min(a.ema, (1 + step) / (10 + step))
            ema_update(ema, model, d)
            ema_update(sem_ema, sem, d)
            tl += float(loss_pro.detach())
            n += 1

        ema.eval()
        sem_ema.eval()
        per = {}
        torch.manual_seed(0)
        with torch.no_grad():
            for nm, vrows in valids.items():
                vt, vn = 0.0, 0
                for idx in length_batches(vrows, a.batch_size, False, rng, key="h"):
                    rows = [vrows[i] for i in idx]
                    b = make_batch(rows, device, punct, need_mel=True)
                    sb = prepare_semantic_batch(rows, vocab, b, device, compute_targets=False)
                    style_z = prior.sample(b["x"], b["x_mask"], n_steps=8, temperature=0.7)
                    sem_out = sem_ema(sb["unit_ids"], sb["unit_mask"])
                    sem_y = semantic_to_frame_cond(sem_out, sb["unit_of_tok"], b["attn"], b["y_mask"])
                    vt += float(ema.compute_loss(
                        decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"],
                        y_mask=b["y_mask"], y_lengths=b["y_lengths"], sem_y=sem_y, style_z=style_z,
                    )) * len(idx)
                    vn += len(idx)
                per[nm] = vt / max(1, vn)
        vl = float(np.mean(list(per.values())))
        star = ""
        payload = {
            "model_config": cfg, "ema": ema.state_dict(), "epoch": epoch, "val_loss": vl,
            "style_prior": a.style_prior, "sem_config": sem.config, "sem_ema": sem_ema.state_dict(), "vocab": vocab,
        }
        if vl < best:
            best = vl
            torch.save(payload, os.path.join(a.out_dir, "prosody_cfm_best.pt"))
            star = " *"
        torch.save(payload, os.path.join(a.out_dir, "prosody_cfm_last.pt"))
        pstr = " ".join(f"{k[-8:]}={v:.4f}" for k, v in per.items())
        print(f"[e2-pro] epoch {epoch:2d} train {tl/max(1,n):.4f} val(ema) {vl:.4f} [{pstr}] {time.time()-t0:.0f}s{star}", flush=True)
    print(f"[e2-pro] done; best val {best:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["semantic", "duration", "prosody"])
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--repeat", type=int, nargs="+")
    ap.add_argument("--v37-meta", default=None, help="v37_meta.parquet with internal pause_start/pause_dur")
    ap.add_argument("--style-prior", default=None)
    ap.add_argument("--semantic-ckpt", default=None)
    ap.add_argument("--model", default="{}")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--sem-dropout", type=float, default=0.15)
    ap.add_argument("--style-noise", type=float, default=0.1)
    ap.add_argument("--style-prior-prob", type=float, default=0.2)
    ap.add_argument("--min-vocab-count", type=int, default=5)
    ap.add_argument("--max-vocab", type=int, default=12000)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    repeats = a.repeat or [1] * len(a.cache)
    train, valids = load_caches(a.cache, repeats, max_rows=a.max_rows)
    pause_map = load_v37_pause_map(a.v37_meta)
    print(f"Loaded {len(pause_map)} v37 internal-pause rows", flush=True)
    punct = punct_ids()

    if a.mode == "semantic":
        train_semantic_pretrain(a, train, valids, device, punct, pause_map)
    elif a.mode == "duration":
        train_e2_duration(a, train, valids, device, punct, pause_map)
    else:
        train_e2_prosody(a, train, valids, device, punct, pause_map)


if __name__ == "__main__":
    main()
