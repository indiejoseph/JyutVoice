"""Train the frame-level prosody model (ProsodyCFM) on cached encoder features (scripts/build_prosody_cache.py).

    python scripts/train_prosody_cfm.py --cache ~/teacher/prosody_cache_teacher.pt [more caches ...] --out-dir checkpoints_prosody --epochs 60 --device cuda

With several caches (e.g. real corpus rows and teacher rows) the training rows are pooled, each cache keeps its own validation set (named by file) and the model kept as
"best" has the lowest mean validation loss over them; `--repeat 2 1` repeats the first cache's training rows twice per epoch (one number per cache).

The text encoder predicts one average vector per token, which explains only ~65-75% of the variance of the real CosyVoice2 flow-encoder states (decoder_h) and moves
~12% less per frame (scripts/diag_mu_smoothing.py). ProsodyCFM is a conditional flow-matching model that generates decoder_h at 50 Hz from the frozen encoder's expanded
output (mu_y), its hidden states (h_text_y), the position inside the phone, the phone's length and the speaker x-vector, i.e. it samples the missing detail instead of
averaging it. The result replaces mu_y in `JyutVoiceTTS.synthesise`.

`--contour` adds the contour head (ProsodyCFM(contour=True), jyutvoice/prosody/contour_head.py; docs/intmeanflow-decoder-plan.md section 2 "ProsodyCFM extra output channels"): it samples the three
relative contour channels the S2 / S3 decoder takes, from the text-side features only (no speaker input). Needs a cache built with `scripts/build_prosody_cache.py --contours` (rows have `ctr`, the
contour on the 50 Hz grid, and `ctr_sd`, the F0 sd in semitones; rows without audio have `ctr` None and only enter the decoder_h loss). `--init-from` + `--contour` + `--ctr-only` trains just the head on top
of an existing model, whose decoder_h branch is then bit-identical (frozen, and its loss is not computed). `--resume` / `--time-limit-s` make a long run restartable (exit code 3 = stopped by the time limit).

Every `--eval-every` epochs the EMA model is sampled on validation rows and compared with the real features and with the encoder's mean mu_y:
    R2 / std ratio / delta ratio as in diag_mu_smoothing.py, where the ratios of a good sample are near 1.0 (the mean's are 0.85-0.9) and the R2 of one sample is below the
    mean's (a sample is not the mean); `mean of K` is the R2 of the average of K samples, which approaches what the regression would give.
Writes <out-dir>/prosody_cfm_best.pt (lowest validation flow-matching loss, EMA weights) and prosody_cfm_last.pt: {"model_config", "ema", "epoch", "val_loss"}.

`--semantic` (caches from scripts/build_semantic_cache.py) adds the semantic stream: a small text-unit encoder (jyutvoice/models/semantic.py) whose per-unit and per-sentence
vectors modulate ProsodyCFM's condition (FiLM, zero-initialised), trained jointly with auxiliary heads on the measured prosody and the LLM labels. `--init-from` warm-starts
from a baseline checkpoint, which then behaves identically at step 0. The validation line shows the loss with the row's own text (`real`, the criterion for "best"), with
another row's semantics (`shuffle`) and without (`none`): the model reads the text only if real < none and shuffle > real. The checkpoint then also holds "semantic".
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from jyutvoice.models.prosody_cfm import ProsodyCFM, mark_class_table, mark_features  # noqa: E402
from jyutvoice.models.semantic import HEADS, SemanticEncoder  # noqa: E402
from jyutvoice.prosody import contour_head as chead  # noqa: E402
from jyutvoice.prosody import semantic_rows as srows  # noqa: E402
from jyutvoice.prosody.duration_jitter import jitter_row  # noqa: E402
from jyutvoice.prosody.semantic_train import SemanticStream  # noqa: E402


def attn_from_durations(dur, t_mel):
    """(B, T_text) integer frames per token -> (B, T_text, t_mel) 0/1 monotonic alignment (padding tokens have 0 frames)."""
    cum = dur.cumsum(-1)
    start = cum - dur
    frames = torch.arange(t_mel, device=dur.device)[None, None, :]
    return ((frames >= start[:, :, None]) & (frames < cum[:, :, None])).float()


SYMBOLS_JSON = None  # set from --symbols-json: the symbol list as JSON, for machines without the text package's dependencies (pycantonese, ...)


def class_table():
    """Punctuation class of every symbol id (the text package is only imported when a punctuation-aware model asks for it and no --symbols-json was given)."""
    if SYMBOLS_JSON:
        with open(SYMBOLS_JSON, encoding="utf-8") as f:
            return mark_class_table(json.load(f))
    from jyutvoice.text.symbols import symbols

    return mark_class_table(symbols)


def make_batch(rows, device, table=None, contour=False):
    """Pad a list of cached rows into the tensors ProsodyCFM.compute_loss takes; with `table` (the punctuation class of every symbol id) also `mark_y` / `dist_y`
    from the rows' `ids` (cache built by scripts/build_prosody_cache.py with token ids). With `contour` (the contour head, cache built with `--contours`): `ctr` (B, 3, T_mel) raw units, `ctr_ok` (B,) bool
    (the row has a contour: it has audio), `expr` (B,) the row's F0 sd in semitones (0 = unknown), and `pause_y` / `clause_y` (B, 1, T_mel) from the ids (the punctuation ids come from `table`, or
    from the symbol list when none is given)."""
    B = len(rows)
    tt = max(r["x"].shape[0] for r in rows)
    ty = max(r["h"].shape[0] for r in rows)
    x = torch.zeros(B, 192, tt)
    mu = torch.zeros(B, 80, tt)
    dur = torch.zeros(B, tt, dtype=torch.long)
    h = torch.zeros(B, 80, ty)
    y_lengths = torch.zeros(B, dtype=torch.long)
    for i, r in enumerate(rows):
        n, m = r["x"].shape[0], r["h"].shape[0]
        x[i, :, :n] = r["x"].float().T
        mu[i, :, :n] = r["mu"].float().T
        dur[i, :n] = r["dur"].long()
        h[i, :, :m] = r["h"].float().T
        y_lengths[i] = m
    spk = F.normalize(torch.stack([r["spk"] for r in rows]).float(), dim=1)
    # Only the padding is done on the CPU: the alignment and the two expansions below are (B, T_text, T_mel) matmuls, ~0.6 GFLOP a batch, which on the CPU
    # left the GPU idle most of the time (winrex 2026-11-25: ~1000% CPU, 30% GPU). Same values, computed on `device`.
    x, mu, dur, h, y_lengths, spk = (t.to(device, non_blocking=True) for t in (x, mu, dur, h, y_lengths, spk))
    y_mask = (torch.arange(ty, device=device)[None, :] < y_lengths[:, None]).float().unsqueeze(1)
    attn = attn_from_durations(dur, ty)
    mu_y = torch.matmul(mu, attn)  # (B, 80, T_mel): each token's vector repeated over its frames
    h_text_y = torch.matmul(x, attn)  # (B, 192, T_mel)
    out = dict(h=h, mu_y=mu_y, h_text_y=h_text_y, attn=attn, y_mask=y_mask, y_lengths=y_lengths, spk=spk)
    ids = None
    if table is not None or contour:
        ids = torch.zeros(B, tt, dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : r["ids"].shape[0]] = r["ids"].long()
    if table is not None:
        out["mark_y"], out["dist_y"] = mark_features(ids.to(device), attn, table)
    if contour:
        ctr = torch.zeros(B, 3, ty)
        ok = torch.zeros(B, dtype=torch.bool)
        expr = torch.zeros(B)
        for i, r in enumerate(rows):
            c = r.get("ctr")
            if c is not None:
                m = r["h"].shape[0]
                ctr[i, :, :m] = c.float().T[:, :m]
                ok[i] = True
                sd = float(r.get("ctr_sd", float("nan")))
                expr[i] = 0.0 if sd != sd else sd  # nan: the clip has no usable pitch, no target
        punct = (table if table is not None else class_table()) > 0
        pause_tok = torch.zeros(B, tt, dtype=torch.bool)
        valid = torch.zeros(B, tt, dtype=torch.bool)
        for i, r in enumerate(rows):
            n = r["ids"].shape[0]
            pause_tok[i, :n] = chead.pause_tokens(r["ids"].long(), punct, edge=3)
            valid[i, :n] = True
        out["pause_y"], out["clause_y"] = chead.frame_pause_features(attn.cpu(), pause_tok, valid)
        out["ctr"], out["ctr_ok"], out["expr"] = ctr, ok, expr
    return {k: v.to(device) for k, v in out.items()}


def length_batches(rows, batch_size, shuffle, rng):
    """Batches of rows of similar mel length (sorted, cut into consecutive groups, group order shuffled)."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["h"].shape[0] + (rng.random() * 20 if shuffle else 0))
    groups = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(groups)
    return groups


def frame_stats(h, m):
    """R2, temporal-std ratio and frame-to-frame-change ratio of m against h, both (T, 80)."""
    h, m = h.double(), m.double()
    var = ((h - h.mean(0, keepdim=True)) ** 2).sum().clamp_min(1e-9)
    r2 = 1 - ((h - m) ** 2).sum() / var
    std = (m.std(0) / (h.std(0) + 1e-9)).mean()
    delta = (m[1:] - m[:-1]).norm() / ((h[1:] - h[:-1]).norm() + 1e-9)
    return float(r2), float(std), float(delta)


@torch.no_grad()
def sample_stats(model, rows, device, steps, cfg_scale, temperature, k_mean=4, batch_size=16, sem=None):
    """Mean over rows of frame_stats for: the encoder's mu_y, one sample, and the mean of k_mean samples."""
    acc = {"mu": [], "sample": [], "mean_k": []}
    table = class_table() if getattr(model, "use_mark", False) else None
    for g in length_batches(rows, batch_size, False, random.Random(0)):
        b = make_batch([rows[i] for i in g], device, table)
        sem_y = sem.condition([rows[i] for i in g], b, device)[0] if sem is not None else None
        samples = [model(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=b["spk"], n_steps=steps, cfg_scale=cfg_scale, temperature=temperature, mark_y=b.get("mark_y"), dist_y=b.get("dist_y"), sem_y=sem_y) for _ in range(k_mean)]
        for j in range(len(g)):
            t = int(b["y_lengths"][j])
            h = b["h"][j, :, :t].T.cpu()
            acc["mu"].append(frame_stats(h, b["mu_y"][j, :, :t].T.cpu()))
            acc["sample"].append(frame_stats(h, samples[0][j, :, :t].T.cpu()))
            acc["mean_k"].append(frame_stats(h, torch.stack([s[j, :, :t].T.cpu() for s in samples]).mean(0)))
    return {k: torch.tensor(v).mean(0).tolist() for k, v in acc.items()}


def loss_kwargs(b, ctr_weight=1.0, h_weight=1.0):
    """The contour keyword arguments of `compute_loss` from a batch built with `make_batch(..., contour=True)` (none for a batch without the contour fields)."""
    if "ctr" not in b:
        return {}
    return dict(ctr=b["ctr"], ctr_ok=b["ctr_ok"], expr=b["expr"], pause_y=b["pause_y"], clause_y=b["clause_y"], ctr_weight=ctr_weight, h_weight=h_weight)


@torch.no_grad()
def val_loss(model, rows, device, batch_size=16, draws=2, sem=None, sem_mode="real", contour=False, ctr_weight=1.0, h_weight=1.0):
    """Mean flow-matching loss over `rows` (fixed noise); with a semantic stream `sem`, conditioned as `sem_mode` says (real / shuffle / none). With `contour` the loss includes the contour head's
    part (`ctr_weight`, `h_weight` as in `compute_loss`); batches without a row that has a contour then do not count."""
    model.eval()
    if sem is not None:
        sem.enc.eval()
    torch.manual_seed(0)
    tot, n = 0.0, 0
    table = class_table() if getattr(model, "use_mark", False) else None
    for _ in range(draws):
        for g in length_batches(rows, batch_size, False, random.Random(0)):
            b = make_batch([rows[i] for i in g], device, table, contour=contour)
            if contour and h_weight == 0.0 and not bool(b["ctr_ok"].any()):
                continue
            sem_y = sem.condition([rows[i] for i in g], b, device, sem_mode)[0] if sem is not None else None
            tot += float(model.compute_loss(decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"], y_mask=b["y_mask"], y_lengths=b["y_lengths"], g=b["spk"], mark_y=b.get("mark_y"), dist_y=b.get("dist_y"), sem_y=sem_y,
                                             **(loss_kwargs(b, ctr_weight, h_weight) if contour else {})))  # fmt: skip
            n += 1
    return tot / max(1, n)


def set_trainable(model, ctr_only):
    """requires_grad for every parameter: all of them, or (`ctr_only`) just the contour head's `ctr_*` ones, which leaves decoder_h's branch exactly as it was. Returns the trainable parameters."""
    if ctr_only and not getattr(model, "contour", False):
        raise ValueError("--ctr-only needs the contour head (--contour, or a checkpoint that has it)")
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("ctr_") or not ctr_only)
    return [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def ema_update(ema, model, decay, extra=()):
    """ema <- decay * ema + (1 - decay) * model for the TRAINABLE parameters of `model` (and the (ema, model) parameter lists in `extra`); a frozen parameter is not touched, so it stays bit-identical to
    what it was loaded as (x * d + x * (1 - d) is not always x in floating point). One fused call over all tensors."""
    ep, mp = dict(ema.named_parameters()), dict(model.named_parameters())
    pe = [ep[n] for n, p in mp.items() if p.requires_grad]
    pm = [p.detach() for p in mp.values() if p.requires_grad]
    for e_list, m_list in extra:
        pe += list(e_list)
        pm += [q.detach() for q in m_list]
    if pe:
        torch._foreach_mul_(pe, decay)
        torch._foreach_add_(pe, pm, alpha=1 - decay)


def save_state(path, model, ema, opt, sched, epoch, step, best, extra=None):
    """Everything a restart needs, written atomically (a run stopped by the time limit, or killed, continues from the last finished epoch)."""
    state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch, "step": step, "best": best}
    if extra:
        state.update(extra)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_state(path, model, ema, opt, sched):
    """Restores what `save_state` wrote; returns (epoch, step, best)."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"])
    ema.load_state_dict(st["ema"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    return st["epoch"], st["step"], st["best"]


def contour_defaults(rows):
    """What a user of the head needs when no target expressiveness is given: the mean and the 10th / 90th percentile of the F0 sd (semitones) over the rows that have a contour and a usable pitch."""
    vals = [float(r["ctr_sd"]) for r in rows if r.get("ctr") is not None and r.get("ctr_sd") is not None and float(r["ctr_sd"]) == float(r["ctr_sd"])]
    if not vals:
        nan = float("nan")
        return {"expr_mean": nan, "expr_p10": nan, "expr_p90": nan, "n_rows": 0}
    v = sorted(vals)
    return {"expr_mean": sum(v) / len(v), "expr_p10": v[int(0.1 * (len(v) - 1))], "expr_p90": v[int(0.9 * (len(v) - 1))], "n_rows": len(v)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, nargs="+")
    ap.add_argument("--repeat", type=int, nargs="+", help="times each cache's training rows are used per epoch (default 1 each)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--kernel", type=int, default=7)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--cfg-dropout", type=float, default=0.15)
    ap.add_argument("--symbols-json", help="JSON list of the symbols (jyutvoice.text.symbols.symbols) for --marks where the text package cannot be imported")
    ap.add_argument("--marks", action="store_true", help="punctuation-aware: every frame also gets the class of the next punctuation mark and the frames until it (needs a cache with token ids)")
    ap.add_argument("--residual", action="store_true", help="generate decoder_h - mu_y instead of decoder_h (ProsodyCFM(residual=True))")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-rows", type=int, default=96)
    ap.add_argument("--sample-steps", type=int, default=10)
    ap.add_argument("--cfg-scale", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--semantic", action="store_true", help="add the semantic stream (needs caches from scripts/build_semantic_cache.py)")
    ap.add_argument("--dur-jitter-prob", type=float, default=0.0, help="share of the training rows whose durations are jittered (log-normal, rounded, at least 1 frame) with the target features re-sampled to them, jyutvoice/prosody/duration_jitter.py: the model then also sees durations that are not exactly the alignment of its target, as at inference (default 0: off)")
    ap.add_argument("--dur-jitter-sigma", type=float, default=0.3, help="with --dur-jitter-prob: log-normal sigma of the duration factor for tokens under 8 frames (longer tokens, pauses, use a third of it)")
    ap.add_argument("--init-from", help="warm start ProsodyCFM from a checkpoint (its model_config is used; new semantic weights start at zero)")
    ap.add_argument("--sem-d-model", type=int, default=128)
    ap.add_argument("--sem-layers", type=int, default=4)
    ap.add_argument("--sem-heads", type=int, default=4)
    ap.add_argument("--sem-ff", type=int, default=384)
    ap.add_argument("--sem-style-dim", type=int, default=64)
    ap.add_argument("--sem-dropout", type=float, default=0.1, help="share of the training batch whose semantic input is zeroed")
    ap.add_argument("--ctrl", action="store_true", help="with --semantic: the unit's energy and pitch (measured in training, predicted at inference, or set by the user) are extra conditioning channels")
    ap.add_argument("--ctrl-dropout", type=float, default=0.3, help="with --ctrl: share of training rows whose control channels are blanked")
    ap.add_argument("--sem-lr-mult", type=float, default=1.0, help="learning rate of the semantic encoder relative to ProsodyCFM's")
    ap.add_argument("--aux-weight", type=float, default=0.1, help="weight of the heads' loss on the measured prosody and the LLM labels")
    ap.add_argument("--vocab-min-count", type=int, default=2, help="text units seen fewer times in the training rows share one <unk>")
    ap.add_argument("--norm", default="group", choices=["group", "channel"], help="norm of the context blocks (docs/phase1-coupled-delivery.md 2a); `channel` does not depend on padding")
    ap.add_argument("--velocity", default="pointwise", choices=["pointwise", "coupled"], help="coupled: the noisy state goes through narrow ConvNeXt blocks at every step (the light Phase 1 model: --norm channel --velocity coupled)")
    ap.add_argument("--n-vel-blocks", type=int, default=2)
    ap.add_argument("--vel-channels", type=int, default=128)
    ap.add_argument("--contour", action="store_true", help="the contour head (ProsodyCFM(contour=True)): samples f0_rel / voiced / energy_rel for the S2 / S3 decoder from the text-side features, no speaker input; the cache needs `--contours`")
    ap.add_argument("--ctr-only", action="store_true", help="with --contour (typically with --init-from): train only the head; decoder_h's branch stays bit-identical and its loss is not computed")
    ap.add_argument("--ctr-weight", type=float, default=1.0, help="weight of the contour flow-matching loss against the decoder_h one")
    ap.add_argument("--ctr-hidden", type=int, default=128)
    ap.add_argument("--ctr-blocks", type=int, default=3)
    ap.add_argument("--ctr-vel-blocks", type=int, default=2)
    ap.add_argument("--ctr-expr-dropout", type=float, default=0.3, help="share of training rows whose expressiveness target (the F0 sd) is hidden from the head, so it also works without one")
    ap.add_argument("--ctr-temperature", type=float, default=1.0, help="noise temperature of the contour flow when sampled for the evaluation")
    ap.add_argument("--resume", action="store_true", help="continue from <out-dir>/state.pt (written after every epoch) when it exists")
    ap.add_argument("--time-limit-s", type=float, default=0.0, help="stop cleanly after the epoch that ends past this many seconds (state.pt is written, exit code 3): run the same command with --resume to go on")
    a = ap.parse_args()
    global SYMBOLS_JSON
    SYMBOLS_JSON = a.symbols_json
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    caches = [torch.load(c, map_location="cpu", weights_only=False) for c in a.cache]
    names = [os.path.basename(c) for c in a.cache]
    reps = a.repeat or [1] * len(caches)
    assert len(reps) == len(caches)
    train = [r for c, k in zip(caches, reps) for _ in range(k) for r in c["train"]]
    valids = {n: c["valid"] for n, c in zip(names, caches)}
    if a.ctr_only and not a.contour:
        raise SystemExit("--ctr-only needs --contour")
    if a.contour:
        have = sum(r.get("ctr") is not None for r in train)
        print(f"contour head: {have} of {len(train)} training rows have a contour ({have / max(1, len(train)):.1%})", flush=True)
        if have == 0:
            raise SystemExit("--contour: no training row has a contour; build the cache with scripts/build_prosody_cache.py --contours (needs audio in the dataset rows)")
        if a.ctr_only:  # rows without a contour only have a decoder_h loss, which this run does not compute
            train = [r for r in train if r.get("ctr") is not None]
            valids = {n: [r for r in v if r.get("ctr") is not None] for n, v in valids.items()}
            valids = {n: v for n, v in valids.items() if v}
            if not valids:
                raise SystemExit("--ctr-only: no validation row has a contour")
    for n, c in zip(names, caches):
        print(f"{n}: {len(c['train'])} train rows ({sum(r['h'].shape[0] for r in c['train']) / 50 / 3600:.1f} h), {len(c['valid'])} valid rows, meta {c.get('meta')}", flush=True)
    print(f"pooled training rows per epoch: {len(train)}", flush=True)
    cfgd = dict(in_channels=80, text_channels=192, hidden_channels=a.hidden, n_blocks=a.blocks, kernel_size=a.kernel, p_dropout=a.dropout, spk_embed_dim=192, cfg_dropout=a.cfg_dropout, residual=a.residual, use_mark=a.marks)
    if (a.norm, a.velocity) != ("group", "pointwise"):  # only when asked for: the config of an ordinary run stays what it was
        cfgd.update(norm=a.norm, velocity=a.velocity, n_vel_blocks=a.n_vel_blocks, vel_channels=a.vel_channels)
    ctr_cfg = dict(contour=True, ctr_hidden=a.ctr_hidden, ctr_blocks=a.ctr_blocks, ctr_vel_blocks=a.ctr_vel_blocks, ctr_expr_dropout=a.ctr_expr_dropout)
    init = None
    if a.init_from:
        init = torch.load(a.init_from, map_location="cpu", weights_only=False)
        cfgd = {k: v for k, v in init["model_config"].items() if k not in ("sem_dim", "sem_dropout")}
        print(f"warm start from {a.init_from} (epoch {init.get('epoch')}, val {init.get('val_loss')}); its model_config replaces the size flags: {cfgd}", flush=True)
    if a.contour:
        cfgd = {**ctr_cfg, **{k: v for k, v in cfgd.items() if k.startswith("ctr_") or k == "contour"}} if init is not None and cfgd.get("contour") else {**cfgd, **ctr_cfg}
    stream = ema_stream = None
    if a.semantic:
        lacking = sum("units" not in r for r in train)
        if lacking:
            raise SystemExit(f"--semantic: {lacking} training rows have no text units; build the cache with scripts/build_semantic_cache.py")
        fitted = srows.fit_all(train)
        vocab = srows.build_vocab(train, a.vocab_min_count)
        for r in train + [r for v in valids.values() for r in v]:
            srows.attach_targets([r], fitted)
        enc = SemanticEncoder(len(vocab), a.sem_d_model, a.sem_layers, a.sem_heads, a.sem_ff, a.sem_style_dim).to(dev)
        stream = SemanticStream(enc, vocab, fitted, [1.0] * len(HEADS), use_ctrl=a.ctrl)
        cfgd = {**cfgd, "sem_dim": stream.sem_dim, "sem_dropout": a.sem_dropout}
        ema_enc = copy.deepcopy(enc).eval()
        for p in ema_enc.parameters():
            p.requires_grad_(False)
        ema_stream = SemanticStream(ema_enc, vocab, fitted, [1.0] * len(HEADS), use_ctrl=a.ctrl)
        print(f"semantic stream: {len(vocab)} unit ids, encoder {sum(p.numel() for p in enc.parameters()) / 1e6:.2f}M parameters, sem_dim {stream.sem_dim}", flush=True)
    model = ProsodyCFM(**cfgd).to(dev)
    if init is not None:
        missing, unexpected = model.load_state_dict(init["ema"], strict=False)
        assert not unexpected and all(k.startswith(("sem_film", "ctr_")) for k in missing), (missing, unexpected)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    print(f"ProsodyCFM {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    table = class_table() if (a.marks or getattr(model, "use_mark", False)) else None
    trainable = set_trainable(model, a.ctr_only)
    h_weight = 0.0 if a.ctr_only else 1.0
    if a.ctr_only:
        print(f"--ctr-only: training {sum(p.numel() for p in trainable) / 1e6:.3f}M head parameters; decoder_h's branch is frozen", flush=True)
    groups = [{"params": trainable, "lr": a.lr}]
    if stream is not None:
        groups.append({"params": list(stream.enc.parameters()), "lr": a.lr * a.sem_lr_mult})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = len(length_batches(train, a.batch_size, False, rng))
    total = a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))  # warmup, cosine to 5%
    os.makedirs(a.out_dir, exist_ok=True)
    best, step, t0 = float("inf"), 0, time.time()
    amp = dev.type == "cuda"
    state_path = os.path.join(a.out_dir, "state.pt")
    start_epoch, vl = 0, float("nan")
    if a.resume and os.path.exists(state_path):
        if stream is not None:
            raise SystemExit("--resume is not supported with --semantic")
        start_epoch, step, best = load_state(state_path, model, ema, opt, sched)
        print(f"resumed from {state_path}: epoch {start_epoch}, step {step}, best val {best:.4f}", flush=True)
    ctr_meta = contour_defaults(train) if a.contour else None

    def checkpoint(epoch, vl):
        ck = {"model_config": cfgd, "ema": ema.state_dict(), "epoch": epoch, "val_loss": vl}
        if ema_stream is not None:
            ck["semantic"] = ema_stream.state()
        if ctr_meta is not None:
            ck["contour"] = {**ctr_meta, "ctr_only": a.ctr_only, "ctr_weight": a.ctr_weight, "init_from": a.init_from}
        return ck

    for epoch in range(start_epoch + 1, a.epochs + 1):
        model.train()
        if stream is not None:
            stream.enc.train()
        tot, n, tot_aux = 0.0, 0, 0.0
        for g in length_batches(train, a.batch_size, True, rng):
            rs = [train[i] for i in g]
            if a.dur_jitter_prob > 0:
                rs = [jitter_row(r, rng, a.dur_jitter_sigma, a.dur_jitter_sigma / 3) if rng.random() < a.dur_jitter_prob else r for r in rs]
            b = make_batch(rs, dev, table, contour=a.contour)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                sem_y, aux = stream.condition(rs, b, dev, mode="oracle", ctrl_dropout=a.ctrl_dropout) if stream is not None else (None, None)
                loss = model.compute_loss(decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"], y_mask=b["y_mask"], y_lengths=b["y_lengths"], g=b["spk"], mark_y=b.get("mark_y"), dist_y=b.get("dist_y"), sem_y=sem_y,
                                         **(loss_kwargs(b, a.ctr_weight, h_weight) if a.contour else {}))  # fmt: skip
                if aux is not None:
                    tot_aux += float(aux)
                    loss = loss + a.aux_weight * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for grp in groups for p in grp["params"]], 1.0)
            opt.step()
            sched.step()
            step += 1
            decay = min(a.ema, (1 + step) / (10 + step))
            ema_update(ema, model, decay, extra=[(ema_stream.enc.parameters(), stream.enc.parameters())] if stream is not None else ())  # one fused call over all tensors
            tot += float(loss)
            n += 1
        vls = {nm: val_loss(ema, v, dev, sem=ema_stream, contour=a.contour, ctr_weight=a.ctr_weight, h_weight=h_weight) for nm, v in valids.items()}
        vl = sum(vls.values()) / len(vls)
        line = f"epoch {epoch:3d} train {tot / n:.4f} val(ema) {vl:.4f}" + ("" if len(vls) == 1 else " [" + " ".join(f"{nm.split('.')[0][-14:]} {v:.4f}" for nm, v in vls.items()) + "]") + f" lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s"
        if stream is not None:
            alt = {m: sum(val_loss(ema, v, dev, sem=ema_stream, sem_mode=m) for v in valids.values()) / len(valids) for m in (("shuffle", "none", "oracle") if a.ctrl else ("shuffle", "none"))}
            line += f" | aux {tot_aux / n:.3f} | val shuffle {alt['shuffle']:.4f} none {alt['none']:.4f}" + (f" oracle {alt['oracle']:.4f}" if a.ctrl else "") + f" (real - none {vl - alt['none']:+.4f}, shuffle - real {alt['shuffle'] - vl:+.4f})"
        if vl < best:
            best = vl
            torch.save(checkpoint(epoch, vl), os.path.join(a.out_dir, "prosody_cfm_best.pt"))
            line += " *"
        print(line, flush=True)
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            fmt = lambda v: f"R2 {v[0]:.3f} std ratio {v[1]:.3f} delta ratio {v[2]:.3f}"  # noqa: E731
            for nm, v in valids.items():
                if not a.ctr_only:  # with --ctr-only decoder_h's branch is the one that was loaded: nothing to measure
                    st = sample_stats(ema, v[: a.eval_rows], dev, a.sample_steps, a.cfg_scale, a.temperature, sem=ema_stream)
                    print(f"   [{nm}] encoder mean mu_y: {fmt(st['mu'])}\n   [{nm}] one sample       : {fmt(st['sample'])}\n   [{nm}] mean of 4 samples: {fmt(st['mean_k'])}", flush=True)
                if a.contour:
                    sys.modules.setdefault("train_prosody_cfm", sys.modules[__name__])  # the gate module imports this one: reuse the running copy (its --symbols-json)
                    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                    import eval_contour_head as ev

                    res = ev.evaluate(ema, v[: a.eval_rows], dev, a.sample_steps, seeds=2, temperature=a.temperature, ctr_temperature=a.ctr_temperature)
                    print("   [" + nm + "] contour gate\n" + "\n".join("      " + ln for ln in ev.format_report(res).splitlines()), flush=True)
        if stream is None:  # (a semantic run is not restartable: its encoder and vocabulary are not in the state)
            save_state(state_path, model, ema, opt, sched, epoch, step, best)
        if a.time_limit_s and time.time() - t0 > a.time_limit_s and epoch < a.epochs:
            print(f"time limit {a.time_limit_s:.0f} s reached after epoch {epoch}: state saved, run again with --resume", flush=True)
            torch.save(checkpoint(epoch, vl), os.path.join(a.out_dir, "prosody_cfm_last.pt"))
            sys.exit(3)
        if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
            print("time limit reached", flush=True)
            break
    torch.save(checkpoint(epoch, vl), os.path.join(a.out_dir, "prosody_cfm_last.pt"))
    json.dump({"args": vars(a), "best_val": best, "epochs_run": epoch}, open(os.path.join(a.out_dir, "run.json"), "w"))
    print(f"done; best val {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
