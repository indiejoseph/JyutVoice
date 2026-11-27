"""Stage S2 of docs/intmeanflow-decoder-plan.md: fine-tune CosyVoice2's flow decoder on REAL mel with three relative contour channels (pitch, voiced flag, energy; `scripts/build_s2_contours.py`) so that it
follows the contour it is given. The result is the slow (10-step) teacher T2 of stage S3.

  * plain conditional flow matching on real mel (the original loss: cosine time schedule, sigma_min 1e-6, masked MSE of the velocity), initialised directly from `flow_decoder.pt` (NOT from the S1 student:
    T2 has to be a sharp multi-step model); the speaker layer stays frozen
  * the contour enters through a zero-initialised 1x1 projection added to `mu` (`jyutvoice/flow/contour.py`), so step 0 is exactly the pretrained decoder; the projection has its own, larger learning rate
  * contour dropout: with probability `--ctr-drop` (0.25) the contour is zeroed alone, and it is zeroed together with mu / x-vector in the original classifier-free-guidance dropout (`--cfg-drop`, 0.2);
    an all-zero contour therefore means "no contour" and contour guidance is possible
  * the x-vector of a clip is swapped for that of ANOTHER clip of the same speaker (`--swap-prob`, default 1): a clip of the same recording with cosine >= `--swap-min-cos`, or, with `--partners`
    (scripts/build_s2_partners.py), an x-vector neighbour of the same source with cosine >= `--swap-min-cos-other`; a clip without a partner keeps its own vector. So the decoder cannot read the clip's pitch
    style from the vector and has to take it from the contour channels; the timbre still comes from the vector
  * data: the `s1ds` parts of the S1 cache that have contours; clips with too few voiced frames to have a pitch are not drawn; sampling source -> recording -> clip as in S1
  * resumable and chainable like train_s1.py (the data of a step depends on (seed, step) only; exit code 3 = stopped by `--time-limit-s`)
  * every `--eval-every` steps, per source: the flow-matching loss on held-out clips with the true contour, with a zero contour and with another clip's contour (same noise and times). A decoder that follows the
    contour has loss(true) < loss(zero) < loss(other): `gain_zero` and `gain_other` are the relative differences; at step 0 both are 0

    JV_ROOT=<code tree> python scripts/train_s2.py --cache <S1 cache> --ctr <contour dir> --out runs/s2 --total-steps 30000 --bs 16 --resume --time-limit-s 30000
"""
import argparse
import collections
import concurrent.futures
import json
import math
import os
import sys
import threading
import time

import numpy as np
import torch

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_s2_contours as bc  # noqa: E402
import precompute_s1_cache as pc  # noqa: E402
import train_s1 as t1  # noqa: E402
from jyutvoice.flow.contour import ContourEstimator  # noqa: E402

SIGMA_MIN = 1e-6


class S2Cache(pc.S1Cache):
    """The S1 cache restricted to the parts with a name prefix, plus the contour channels of each clip. A clip is drawable when its contour was made (`ok`) and it has at least `min_voiced` voiced frames.
    `crop` and `clip` return (mu (80, T), mel (80, T), spk (192,), contour (3, T), id); the contour is raw (st, flag, dB)."""

    def __init__(self, directory, ctr_dir, prefix="s1ds", min_voiced=bc.MIN_VOICED, exclude=None, max_open=64, partners_path=None):
        super().__init__(directory, exclude=exclude, max_open=max_open, prefix=prefix)
        self.ctr_dir, self._ctr_open = ctr_dir, collections.OrderedDict()
        metas, self.keep, self.f0_sd, self.missing = {}, [], [], 0
        for i, (pi, start, n, j) in enumerate(self.index):
            name = os.path.basename(self.parts[pi]["prefix"])
            if name not in metas:
                path = os.path.join(ctr_dir, name + ".ctr.meta.npz")
                metas[name] = dict(np.load(path)) if os.path.exists(path) else None
            m = metas[name]
            if m is None:
                self.keep.append(False); self.f0_sd.append(float("nan")); self.missing += 1
                continue
            if int(m["lens"][j]) != n:
                raise ValueError(f"contour part {name}: clip {j} has {int(m['lens'][j])} frames, the cache part has {n}")
            self.keep.append(bool(m["ok"][j]) and int(m["voiced_frames"][j]) >= min_voiced)
            self.f0_sd.append(float(m["f0_sd_st"][j]))
        self.train_idx = [i for i in self.train_idx if self.keep[i]]
        self.eval_idx = [i for i in self.eval_idx if self.keep[i]]
        self.kept_hours = sum(self.index[i][2] for i in range(len(self.index)) if self.keep[i]) / 50 / 3600
        self._groups = None
        self.flat_swaps = 0
        self.neighbours = self._load_neighbours(partners_path) if partners_path else {}
        self._lock = threading.RLock()  # the reader thread prepares batches while the main thread evaluates: both go through the memmap caches

    def _load_neighbours(self, path):
        """{clip index: [(neighbour clip index, cosine), ...]} from scripts/build_s2_partners.py: x-vector neighbours of the same source (any recording), drawable clips only."""
        z = np.load(path, allow_pickle=True)
        pos = {cid: i for i, cid in enumerate(self.ids)}
        ids, nbr, cos = [str(x) for x in z["ids"]], z["nbr"], z["cos"].astype(np.float32)
        out = {}
        for r, cid in enumerate(ids):
            i = pos.get(cid)
            if i is None or not self.keep[i]:
                continue
            lst = [(pos[ids[j]], float(cos[r, c])) for c, j in enumerate(nbr[r]) if j >= 0 and ids[j] in pos and self.keep[pos[ids[j]]]]
            if lst:
                out[i] = lst
        return out

    def _ctr_map(self, pi):
        if pi in self._ctr_open:
            self._ctr_open.move_to_end(pi)
        else:
            self._ctr_open[pi] = np.load(os.path.join(self.ctr_dir, os.path.basename(self.parts[pi]["prefix"]) + ".ctr.npy"), mmap_mode="r")
            while len(self._ctr_open) > self.max_open:
                self._ctr_open.popitem(last=False)
        return self._ctr_open[pi]

    def clip(self, i):
        with self._lock:
            mu, mel, spk, cid = super().clip(i)
            pi, start, n, _ = self.index[i]
            return mu, mel, spk, np.asarray(self._ctr_map(pi)[start : start + n], dtype=np.float32).T, cid

    def crop(self, i, frames, rng):
        pi, start, n, j = self.index[i]
        if n < frames:
            raise ValueError(f"clip {self.ids[i]} has {n} frames, crop wants {frames}")
        o = start + int(rng.randint(0, n - frames + 1))
        sl = slice(o, o + frames)
        with self._lock:
            mel, mu = self._maps(pi)
            ctr = self._ctr_map(pi)
            return np.asarray(mu[sl], dtype=np.float32).T, np.asarray(mel[sl], dtype=np.float32).T, self.parts[pi]["spk"][j], np.asarray(ctr[sl], dtype=np.float32).T, self.ids[i]

    def spk_of(self, i):
        pi, _, _, j = self.index[i]
        return np.asarray(self.parts[pi]["spk"][j], dtype=np.float32)

    def partners(self, i):
        """Drawable clips of the same source and recording as clip i (itself excluded), in index order."""
        if self._groups is None:
            g = {}
            for k in self.train_idx + self.eval_idx:
                g.setdefault((self.source[k], t1.group_key(self.ids[k])), []).append(k)
            self._groups = g
        return [k for k in self._groups.get((self.source[i], t1.group_key(self.ids[i])), []) if k != i]

    def swapped_spk(self, i, rng, min_cos=0.6, min_cos_other=0.7, flat_prob=0.0, flat_margin=1.5):
        """(x-vector, swapped): the unit x-vector of a random other clip of the same speaker, else clip i's own. Candidates: other clips of the same recording with cosine >= `min_cos`, and (when a partners
        file was given) x-vector neighbours of the same source with stored cosine >= `min_cos_other`. The generator is consumed exactly once (twice when `flat_prob` > 0), so the data of a step does not depend
        on whether a partner exists. With probability `flat_prob` the partner is drawn among the candidates whose clip-level F0 sd is at least `flat_margin` semitones LOWER than clip i's (when there is one):
        the x-vector then describes a flatter delivery than the target and the contour, which is what teaches the decoder that the contour, not the x-vector, sets the pitch range (the flat voices of the S2 probe)."""
        cand = [k for k in self.partners(i) if float(np.dot(self.spk_of(k), self.spk_of(i))) >= min_cos]
        cand += [k for k, c in self.neighbours.get(i, []) if c >= min_cos_other and k not in cand]
        u = rng.rand()
        u2 = rng.rand() if flat_prob > 0 else 1.0
        if not cand:
            return self.spk_of(i), False
        if u2 < flat_prob:
            flat = [k for k in cand if self.f0_sd[k] <= self.f0_sd[i] - flat_margin]
            if flat:
                self.flat_swaps += 1
                return self.spk_of(flat[min(int(u * len(flat)), len(flat) - 1)]), True
        return self.spk_of(cand[min(int(u * len(cand)), len(cand) - 1)]), True


def collate(cache, idx, frames, rng, swap_prob=1.0, swap_min_cos=0.6, swap_min_cos_other=0.7, flat_prob=0.0, flat_margin=1.5):
    """(mu (B, C, T), x1 (B, C, T), spk (B, 192), mask (B, 1, T), contour (B, 3, T), n_swapped): crops of `frames` frames, a shorter clip zero-padded and masked (the contour padding is zero too)."""
    mus, x1s, spks, masks, ctrs, n_sw = [], [], [], [], [], 0
    for i in idx:
        n = cache.index[i][2]
        if n >= frames:
            mu, x1, spk, ctr, _ = cache.crop(i, frames, rng)
            m = np.ones(frames, dtype=np.float32)
        else:
            mu0, x10, spk, ctr0, _ = cache.clip(i)
            mu = np.zeros((mu0.shape[0], frames), np.float32); x1 = np.zeros((x10.shape[0], frames), np.float32); ctr = np.zeros((3, frames), np.float32)
            mu[:, :n], x1[:, :n], ctr[:, :n] = mu0, x10, ctr0
            m = np.zeros(frames, dtype=np.float32); m[:n] = 1.0
        if swap_prob > 0 and rng.rand() < swap_prob:
            spk, did = cache.swapped_spk(i, rng, swap_min_cos, swap_min_cos_other, flat_prob, flat_margin)
            n_sw += int(did)
        mus.append(mu); x1s.append(x1); spks.append(np.asarray(spk, dtype=np.float32)); masks.append(m); ctrs.append(ctr)
    t = torch.from_numpy
    return t(np.stack(mus)), t(np.stack(x1s)), t(np.stack(spks)), t(np.stack(masks)).unsqueeze(1), t(np.stack(ctrs)), n_sw


def make_batch(cache, sampler, a, step):
    """Everything optimizer step `step` needs, a function of (seed, step) only: crops, swapped x-vectors, flow-matching times and noise, and the two dropout draws."""
    _, gen, rng = t1.superbatch_rng(a.seed, step)
    idx = sampler.draw(a.bs, rng)
    mu, x1, spk, mask, ctr, n_sw = collate(cache, idx, a.frames, rng, a.swap_prob, a.swap_min_cos, getattr(a, "swap_min_cos_other", 0.7), getattr(a, "swap_flat_prob", 0.0), getattr(a, "swap_flat_margin", 1.5))
    u = torch.rand(a.bs, generator=gen)
    t = 1 - torch.cos(u * 0.5 * math.pi)  # the original cosine time schedule
    z0 = torch.randn(x1.shape, generator=gen)
    cfg_keep = (torch.rand(a.bs, generator=gen) > a.cfg_drop).float()
    ctr_keep = (torch.rand(a.bs, generator=gen) > a.ctr_drop).float()
    return dict(mu=mu, x1=x1, spk=spk, mask=mask, ctr=ctr, t=t, z0=z0, cfg_keep=cfg_keep, ctr_keep=ctr_keep, n_swapped=n_sw)


def fm_loss(model, affine, b, device, amp, drop=True):
    """Conditional flow-matching loss of one batch (masked MSE of the velocity). With `drop` the classifier-free-guidance and contour dropouts are applied as drawn in the batch."""
    mu, x1, spk, mask, ctr, t, z0 = (b[k].to(device) for k in ("mu", "x1", "spk", "mask", "ctr", "t", "z0"))
    tt = t.view(-1, 1, 1)
    y = (1 - (1 - SIGMA_MIN) * tt) * z0 + tt * x1
    target = x1 - (1 - SIGMA_MIN) * z0
    spks = affine(spk)
    cond = torch.zeros_like(mu)
    if drop:
        keep = b["cfg_keep"].to(device)
        mu, spks = mu * keep.view(-1, 1, 1), spks * keep.view(-1, 1)
        ctr = ctr * (keep * b["ctr_keep"].to(device)).view(-1, 1, 1)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        pred = model(y, mask, mu, t, spks, cond, contour=ctr)
    return ((pred.float() * mask - target * mask) ** 2).sum() / (mask.sum() * pred.shape[1])


def lr_for(step, total, base, warmup, min_frac):
    return t1.lr_at(step, total, base, warmup, min_frac)


def save_ckpt(path, model, opt, step):
    tmp = path + ".tmp"
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step), tmp)
    os.replace(tmp, path)


def make_optimizer(model, a):
    est = [p for n, p in model.named_parameters() if not n.startswith("proj.") and p.requires_grad]
    groups = [dict(params=list(model.proj.parameters()), lr=a.proj_lr, base=a.proj_lr)]
    if est:  # none when the backbone is frozen
        groups.insert(0, dict(params=est, lr=a.lr, base=a.lr))
    return torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.99))


def train_loop(model, affine, cache, sampler, a, device, resume=False, should_stop=None, log=print, eval_cb=None):
    """Returns dict(step, finished, loss_first, loss_last, wall_s, steps_run, peak_mem_gb, swapped_frac)."""
    opt = make_optimizer(model, a)
    step = 0
    if resume and os.path.exists(a.ckpt_path):
        ck = torch.load(a.ckpt_path, map_location="cpu")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = int(ck["step"])
        log(f"resumed from {a.ckpt_path} at step {step}")
    model.train()
    losses, t0, n_swapped, n_seen = [], time.time(), 0, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    finished = True
    n_ahead = max(0, int(getattr(a, "prefetch", 0)))
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1) if n_ahead else None  # ONE reader thread: the cache is not thread-safe and the loop does not touch it
    pending = {}

    def fetch(s):
        if pool is None:
            return make_batch(cache, sampler, a, s)
        for k in range(s, min(s + n_ahead + 1, a.total_steps)):
            if k not in pending:
                pending[k] = pool.submit(make_batch, cache, sampler, a, k)
        return pending.pop(s).result()

    while step < a.total_steps:
        if should_stop is not None and should_stop():
            save_ckpt(a.ckpt_path, model, opt, step)
            finished = False
            break
        b = fetch(step)
        for g in opt.param_groups:
            g["lr"] = lr_for(step, a.total_steps, g["base"], a.warmup, a.min_lr_frac)
        loss = fm_loss(model, affine, b, device, a.amp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        losses.append(loss.item()); n_swapped += b["n_swapped"]; n_seen += a.bs
        if a.log_every and step % a.log_every == 0:
            log(f"step {step}/{a.total_steps} loss {losses[-1]:.4f} grad {float(gn):.2f} lr {opt.param_groups[0]['lr']:.2e} proj {float(model.proj.weight.abs().mean()):.4f} swapped {n_swapped / max(n_seen, 1):.2f}" + (f" flat {cache.flat_swaps / max(n_seen, 1):.2f}" if getattr(a, "swap_flat_prob", 0.0) > 0 else "") + f" {time.time() - t0:.0f} s")
        if a.ckpt_every and step % a.ckpt_every == 0 and step < a.total_steps:
            save_ckpt(a.ckpt_path, model, opt, step)
        if eval_cb is not None and a.eval_every and step % a.eval_every == 0 and step < a.total_steps:
            eval_cb(step)
            model.train()
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)
    if finished:
        save_ckpt(a.ckpt_path, model, opt, step)
    k = max(1, len(losses) // 10)
    return dict(step=step, finished=finished, loss_first=float(np.mean(losses[:k])) if losses else None, loss_last=float(np.mean(losses[-k:])) if losses else None, wall_s=round(time.time() - t0, 1),
                steps_run=len(losses), swapped_frac=round(n_swapped / max(n_seen, 1), 3), peak_mem_gb=(torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else None)


def eval_rows(cache, per_source, frames):
    """{source: [index, ...]}: up to `per_source` held-out drawable clips per source (evenly spread over the sorted ids), at least `frames` long."""
    by = {}
    for i in cache.eval_idx:
        if cache.index[i][2] >= frames:
            by.setdefault(cache.source[i], []).append(i)
    return {s: [sorted(ix, key=lambda i: cache.ids[i])[int(k * len(ix) / per_source)] for k in range(min(per_source, len(ix)))] for s, ix in sorted(by.items())}


@torch.no_grad()
def evaluate(model, affine, cache, rows_by_source, frames, device, amp, seed=1234, n_t=5):
    """Per source and mean: flow-matching loss on held-out clips (first `frames` frames, own x-vector, no dropout) at `n_t` fixed times with fixed noise, with the true contour (`loss_true`), a zero contour
    (`loss_zero`) and the contour of the next clip of the source (`loss_other`); `gain_zero` / `gain_other` = (loss_variant - loss_true) / loss_variant, positive when the decoder uses the contour."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for s, idx in rows_by_source.items():
        parts = {k: [] for k in ("true", "zero", "other")}
        clips = []
        for i in idx:
            mu, x1, spk, ctr, _ = cache.clip(i)
            clips.append((mu[:, :frames], x1[:, :frames], np.asarray(spk, dtype=np.float32), ctr[:, :frames]))
        for k, (mu, x1, spk, ctr) in enumerate(clips):
            other = clips[(k + 1) % len(clips)][3]
            for u in torch.linspace(0.1, 0.9, n_t).tolist():
                z0 = torch.randn(1, *x1.shape, generator=gen)
                for name, c in (("true", ctr), ("zero", np.zeros_like(ctr)), ("other", other)):
                    b = dict(mu=torch.from_numpy(mu)[None], x1=torch.from_numpy(x1)[None], spk=torch.from_numpy(spk)[None], mask=torch.ones(1, 1, x1.shape[1]), ctr=torch.from_numpy(c)[None],
                             t=torch.tensor([1 - math.cos(u * 0.5 * math.pi)]), z0=z0)
                    parts[name].append(fm_loss(model, affine, b, device, amp, drop=False).item())
        lt, lz, lo = (float(np.mean(parts[k])) for k in ("true", "zero", "other"))
        out[s] = dict(loss_true=round(lt, 4), loss_zero=round(lz, 4), loss_other=round(lo, 4), gain_zero=round((lz - lt) / lz, 4), gain_other=round((lo - lt) / lo, 4))
    keys = next(iter(out.values())).keys() if out else []
    out["_mean"] = {k: round(float(np.mean([v[k] for v in out.values()])), 4) for k in keys}
    return out


def build_model(device, pretrained, hidden=0, freeze_backbone=False):
    """(ContourEstimator around the pretrained estimator, frozen speaker layer). `hidden` > 0: the conv adapter of `jyutvoice.flow.contour.ContourAdapter`; `freeze_backbone`: only the adapter trains."""
    from hyperpyyaml import load_hyperpyyaml

    from jyutvoice.utils.onnx_infer import load_flow_decoder

    cfg = load_hyperpyyaml(open(os.path.join(ROOT, "configs/onnx_infer.yaml")))
    decoder, affine = load_flow_decoder(cfg, os.path.join(pretrained, "flow_decoder.pt"), device, unpadded_attention=False)
    model = ContourEstimator(decoder.estimator, mu_channels=80, hidden=hidden, freeze_backbone=freeze_backbone).to(device)
    model.rand_noise = decoder.rand_noise  # the decoder's fixed noise buffer (the sampler of the evaluation script uses it, like inference does)
    affine.requires_grad_(False)
    return model, affine.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="S1 cache directory")
    ap.add_argument("--ctr", required=True, help="contour directory (scripts/build_s2_contours.py)")
    ap.add_argument("--prefix", default="s1ds", help="cache parts to use (those that have contours)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    ap.add_argument("--total-steps", type=int, required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--lr", type=float, default=1e-5, help="estimator")
    ap.add_argument("--proj-lr", type=float, default=3e-4, help="the zero-initialised contour projection")
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--cfg-drop", type=float, default=0.2, help="the original classifier-free-guidance dropout of mu / x-vector (the contour goes with them)")
    ap.add_argument("--ctr-drop", type=float, default=0.25, help="extra dropout of the contour alone")
    ap.add_argument("--swap-prob", type=float, default=1.0)
    ap.add_argument("--swap-min-cos", type=float, default=0.6, help="same-recording partner: minimum x-vector cosine")
    ap.add_argument("--swap-min-cos-other", type=float, default=0.7, help="x-vector neighbour from another recording (needs --partners): minimum cosine")
    ap.add_argument("--swap-flat-prob", type=float, default=0.0, help="probability that the x-vector partner is a FLATTER clip of the same speaker (F0 sd lower by --swap-flat-margin semitones) when one exists")
    ap.add_argument("--swap-flat-margin", type=float, default=1.5)
    ap.add_argument("--freeze-estimator", action="store_true", help="train only the contour adapter; the estimator stays the teacher's (so the unconditioned decoder is unchanged)")
    ap.add_argument("--proj-hidden", type=int, default=0, help="0: the 1x1 contour projection (240 parameters); N: a conv adapter with N hidden channels")
    ap.add_argument("--partners", default=None, help="npz of scripts/build_s2_partners.py (x-vector neighbours within a source); without it only same-recording partners are used")
    ap.add_argument("--source-temp", type=float, default=0.5)
    ap.add_argument("--source-weights", default=None)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--n-eval-per-source", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--time-limit-s", type=float, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefetch", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    a.amp = dev.type == "cuda" and not a.no_amp
    a.source_weights = t1.parse_weights(a.source_weights)
    a.ckpt_path = os.path.join(a.out, "ckpt.pt")
    t_start = time.time()
    cache = S2Cache(a.cache, a.ctr, prefix=a.prefix, partners_path=a.partners)
    print(f"cache: {cache.n_clips} clips of parts '{a.prefix}*', {cache.kept_hours:.1f} h drawable, {len(cache.train_idx)} train / {len(cache.eval_idx)} eval, {cache.missing} clips without contours; "
          f"sources {sorted(set(cache.source))}", flush=True)
    sampler = t1.HierarchicalSampler(cache.ids, cache.source, cache.train_idx, a.source_temp, a.source_weights)
    print("source probabilities:", {s: round(float(p), 3) for s, p in zip(sampler.sources, sampler.p)}, flush=True)
    model, affine = build_model(dev, a.pretrained, hidden=a.proj_hidden, freeze_backbone=a.freeze_estimator)
    rows = eval_rows(cache, a.n_eval_per_source, a.frames)

    def do_eval(tag):
        ev = evaluate(model, affine, cache, rows, a.frames, dev, a.amp)
        print(f"eval {tag}:", json.dumps(ev), flush=True)
        return ev

    if a.resume and os.path.exists(a.ckpt_path):
        model.load_state_dict(torch.load(a.ckpt_path, map_location="cpu")["model"])
    ev0 = do_eval("at start")
    stop = (lambda: (time.time() - t_start) > a.time_limit_s) if a.time_limit_s else None  # noqa: E731
    res = train_loop(model, affine, cache, sampler, a, dev, resume=a.resume, should_stop=stop, log=lambda m: print(m, flush=True), eval_cb=lambda st: do_eval(f"step {st}"))
    ev1 = do_eval("at end")
    torch.save(model.estimator.state_dict(), os.path.join(a.out, "s2_estimator.pt"))
    torch.save(model.proj.state_dict(), os.path.join(a.out, "contour_proj.pt"))
    n_run = len([f for f in os.listdir(a.out) if f.startswith("run_")])
    out = dict(res, args={k: v for k, v in vars(a).items()}, samples_per_s=round(res["steps_run"] * a.bs / max(res["wall_s"], 1e-9), 2), eval_start=ev0, eval_end=ev1,
               n_params_estimator=sum(p.numel() for p in model.estimator.parameters()), n_params_added=model.n_added_parameters())
    json.dump(out, open(os.path.join(a.out, f"run_{n_run:03d}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("args", "eval_start", "eval_end")}), flush=True)
    sys.exit(0 if res["finished"] else 3)


if __name__ == "__main__":
    main()
