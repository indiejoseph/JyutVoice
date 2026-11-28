"""Stage S1 of docs/intmeanflow-decoder-plan.md at scale: IntMeanFlow distillation of CosyVoice2's flow decoder into a 1-2 step student, reading the memory-mapped cache of
`scripts/precompute_s1_cache.py` (mel x_1, mu = flow-encoder frames, unit x-vector per clip). The distillation itself (targets from the teacher's native cosine grid, CFG 0.7 in the teacher only,
masked MSE) is `scripts/distill_intmeanflow.py`; this script adds what a long run on a 12 GB MIG slice needs:

  * sampling source -> recording -> clip (`HierarchicalSampler`): a long recording or a big source cannot dominate; `--source-temp 0` = every source equally often, 1 = proportional to its clips;
    `--source-weights zjg=1,esl=2` overrides
  * crops of `--frames` frames, padded and masked when a clip is shorter
  * batches grouped by the teacher's Euler step count (`--group-steps G`: G minibatches are cut from G * bs samples sorted by that count; the teacher loop runs as many steps as its slowest sample)
  * warm-up + cosine learning rate, bf16 autocast
  * resumable: a checkpoint (student, optimizer, step) every `--ckpt-every` steps and when `--time-limit-s` runs out; the data of a super-batch depends only on (seed, index), so a resumed run ends
    with exactly the weights of an uninterrupted one. Exit code 0 = finished, 3 = stopped by the time limit (submit again with --resume)
  * every `--eval-every` steps: mel L1 of the 1- and 2-step student to the teacher's 10-step output and the energy above 4 kHz (`hf4_*`; `hf_*` is an overall level, not a band), PER SOURCE (the plain-MeanFlow defect was voice-specific)

    JV_ROOT=<code tree> python scripts/train_s1.py --cache <cache dir> --out runs/s1 --total-steps 50000 --bs 8 --resume --time-limit-s 19800
"""
import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import distill_intmeanflow as dm  # noqa: E402
import precompute_s1_cache as pc  # noqa: E402

_CLIP_NUMBER = re.compile(r"_W?\d+$")


def group_key(clip_id):
    """The recording a clip belongs to: the id without its trailing clip number (`1069-102110_00098` -> `1069-102110`, `EN_B00000_S02035_W000001` -> `EN_B00000_S02035`); an id without one is its own group."""
    return _CLIP_NUMBER.sub("", clip_id) or clip_id


class HierarchicalSampler:
    """Draws clip indices: a source (probability proportional to its clip count ** `source_temp`, or to `source_weights`), then a recording of that source uniformly, then a clip of it uniformly.
    `indices` are the positions (in `ids` / `sources`) that may be drawn."""

    def __init__(self, ids, sources, indices, source_temp=1.0, source_weights=None):
        tree = {}
        for i in indices:
            tree.setdefault(sources[i], {}).setdefault(group_key(ids[i]), []).append(i)
        self.sources = sorted(tree)
        self.groups = {s: [tree[s][g] for g in sorted(tree[s])] for s in self.sources}
        if source_weights:
            w = np.array([float(source_weights.get(s, 1.0)) for s in self.sources])
        else:
            w = np.array([sum(len(g) for g in self.groups[s]) for s in self.sources], dtype=np.float64) ** source_temp
        self.p = w / w.sum()

    def draw(self, n, rng):
        out = []
        for k in rng.choice(len(self.sources), size=n, p=self.p):
            groups = self.groups[self.sources[k]]
            g = groups[rng.randint(0, len(groups))]
            out.append(g[rng.randint(0, len(g))])
        return out


def collate_crops(cache, idx, frames, rng):
    """(mu (B, C, frames), x1 (B, C, frames), spk (B, 192), mask (B, 1, frames)) as float32 tensors. A clip of at least `frames` frames gives a random contiguous crop; a shorter one is zero-padded
    and the padding is masked."""
    mus, x1s, spks, masks = [], [], [], []
    for i in idx:
        n = cache.index[i][2]
        if n >= frames:
            mu, x1, spk, _ = cache.crop(i, frames, rng)
            m = np.ones(frames, dtype=np.float32)
        else:
            mu0, x10, spk, _ = cache.clip(i)
            mu = np.zeros((mu0.shape[0], frames), dtype=np.float32); x1 = np.zeros((x10.shape[0], frames), dtype=np.float32)
            mu[:, :n], x1[:, :n] = mu0, x10
            m = np.zeros(frames, dtype=np.float32); m[:n] = 1.0
        mus.append(mu); x1s.append(x1); spks.append(np.asarray(spk, dtype=np.float32)); masks.append(m)
    return (torch.from_numpy(np.stack(mus)), torch.from_numpy(np.stack(x1s)), torch.from_numpy(np.stack(spks)), torch.from_numpy(np.stack(masks)).unsqueeze(1))


def step_counts(t, r, native_steps=10):
    return dm.native_step_counts(t, r, native_steps)


def group_by_steps(counts, n_groups):
    """Split sample indices into `n_groups` minibatches of similar teacher step count (sorted, contiguous chunks). One group = the original order."""
    n = len(counts)
    if n_groups <= 1:
        return [list(range(n))]
    order = torch.argsort(counts, stable=True).tolist()
    return [list(map(int, c)) for c in np.array_split(np.array(order), n_groups)]


def lr_at(step, total, base, warmup, min_frac):
    if step < warmup:
        return base * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))


HF_FIRST_BIN = 62  # mel bins 62-79 of 80 = 4-8 kHz (the same band as the evaluation's `hf4`)


def channel_weights(alpha, n=80, first=None):
    """Per mel-bin weights of the velocity loss: 1 everywhere, 1 + alpha on the 4-8 kHz bins (alpha 0 = the plain loss). `first` = the first boosted bin (62 of 80; scaled for another `n`)."""
    w = torch.ones(n)
    w[(HF_FIRST_BIN * n // 80 if first is None else first):] += alpha
    return w


def masked_velocity_loss(pred, target, mask, weights):
    """Masked MSE over frames, averaged over the mel bins with `weights` (B, C, T) pred / target, (B, 1, T) mask, (C,) weights: equals the plain
    `sum(sq * mask) / (sum(mask) * C)` when the weights are all 1."""
    w = weights.to(pred.device, pred.dtype).view(1, -1, 1)
    sq = (pred.float() - target) ** 2 * mask * w
    return sq.sum() / (mask.sum() * w.sum())


def load_init_student(estimator, path):
    """Strict load of a student estimator state dict (`student_estimator.pt` of an earlier run) as the starting point of a fine-tune. Returns the number of tensors."""
    state = torch.load(path, map_location="cpu")
    state = state["student"] if isinstance(state, dict) and "student" in state else state
    estimator.load_state_dict(state)
    return len(state)


def superbatch_rng(seed, index):
    """Generators for one super-batch that depend on (seed, index) only: (python random, torch CPU generator, numpy RandomState)."""
    s = seed * 1_000_003 + index
    return random.Random(s), torch.Generator().manual_seed(s), np.random.RandomState(s % (2**32))


def save_ckpt(path, student, opt, step, extra=None):
    tmp = path + ".tmp"
    torch.save(dict(student=student.state_dict(), opt=opt.state_dict(), step=step, extra=extra or {}), tmp)
    os.replace(tmp, path)


def make_superbatch(cache, sampler, a, sb):
    """Everything the optimizer steps of super-batch `sb` need, a function of (seed, sb) only: crops, times, noise, the step-count groups and their order. (mu, x1, spk, mask, t, r, z0, groups, order)."""
    G, bs = max(1, a.group_steps), a.bs
    rng_py, gen, rng_np = superbatch_rng(a.seed, sb)
    idx = sampler.draw(bs * G, rng_np)
    mu, x1, spk, mask = collate_crops(cache, idx, a.frames, rng_np)
    t, r = dm.sample_times(bs * G, generator=gen)
    z0 = torch.randn(x1.shape, generator=gen)
    groups = group_by_steps(step_counts(t, r, a.native_steps), G)
    order = list(range(len(groups)))
    rng_py.shuffle(order)
    return mu, x1, spk, mask, t, r, z0, groups, order


def train_loop(teacher, student, affine, cache, sampler, a, device, resume=False, should_stop=None, log=print, eval_cb=None):
    """Trains `student` (a flow estimator with the time mixer) against `teacher` (the CFG-guided estimator). `a` needs bs, frames, lr, warmup, min_lr_frac, total_steps, group_steps, native_steps, seed, amp,
    ckpt_every, ckpt_path, log_every (and eval_every with `eval_cb(step)`, called at super-batch boundaries before the last step). Returns dict(step, finished, loss_first, loss_last, wall_s, teacher_s, student_s, peak_mem_gb)."""
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    step = 0
    if resume and os.path.exists(a.ckpt_path):
        ck = torch.load(a.ckpt_path, map_location="cpu")
        student.load_state_dict(ck["student"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        log(f"resumed from {a.ckpt_path} at step {step}")
    G, bs, total = max(1, a.group_steps), a.bs, a.total_steps
    save_every = max(1, a.ckpt_every // G) if a.ckpt_every else 0
    student.train()
    hf_alpha = float(getattr(a, "hf_weight", 0.0) or 0.0)
    losses, t_teacher, t_student, t0 = [], 0.0, 0.0, time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)  # noqa: E731
    finished = True
    n_ahead = max(0, int(getattr(a, "prefetch", 0)))
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1) if n_ahead else None  # ONE reader thread: S1Cache is not thread-safe, and the loop does not touch the cache itself
    pending = {}

    def fetch(sb):
        if pool is None:
            return make_superbatch(cache, sampler, a, sb)
        for k in range(sb, min(sb + n_ahead + 1, (total + G - 1) // G)):
            if k not in pending:
                pending[k] = pool.submit(make_superbatch, cache, sampler, a, k)
        return pending.pop(sb).result()

    while step < total:
        if should_stop is not None and should_stop():
            save_ckpt(a.ckpt_path, student, opt, step)
            finished = False
            break
        sb = step // G
        mu, x1, spk, mask, t, r, z0, groups, order = fetch(sb)
        for gi in order:
            if step >= total:
                break
            sel = groups[gi]
            mu_b, x1_b, spk_b, mask_b, t_b, r_b, z0_b = (v[sel].to(device) for v in (mu, x1, spk, mask, t, r, z0))
            cond = torch.zeros_like(mu_b)
            c = affine(spk_b)
            tt = t_b.view(-1, 1, 1)
            z_t = (1 - (1 - dm.SIGMA_MIN) * tt) * z0_b + tt * x1_b
            sync(); ts0 = time.time()
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=a.amp):
                vfn = dm.teacher_velocity_fn(teacher, mask_b, mu_b, c, cond)
                times, _ = dm.native_times(t_b, r_b, a.native_steps)
                target, _ = dm.integral_velocity_target(lambda z, tau: vfn(z, tau).float(), z_t, t_b, r_b, times=times)
            sync(); t_teacher += time.time() - ts0; ts0 = time.time()
            for g_ in opt.param_groups:
                g_["lr"] = lr_at(step, total, a.lr, a.warmup, a.min_lr_frac)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=a.amp):
                pred = student(z_t, mask_b, mu_b, t_b, c, cond, r=r_b)
            loss = masked_velocity_loss(pred, target, mask_b, channel_weights(hf_alpha, pred.shape[1]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sync(); t_student += time.time() - ts0
            step += 1
            losses.append(loss.item())
            if a.log_every and step % a.log_every == 0:
                log(f"step {step}/{total} loss {losses[-1]:.4f} grad {float(gn):.2f} lr {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f} s")
        if save_every and (step // G) % save_every == 0 and step < total:
            save_ckpt(a.ckpt_path, student, opt, step)
        ev_every = getattr(a, "eval_every", 0)
        if eval_cb is not None and ev_every and (step // G) % max(1, ev_every // G) == 0 and step < total:
            eval_cb(step)
            student.train()
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)
    if finished:
        save_ckpt(a.ckpt_path, student, opt, step)
    k = max(1, len(losses) // 10)
    return dict(step=step, finished=finished, loss_first=float(np.mean(losses[:k])) if losses else None, loss_last=float(np.mean(losses[-k:])) if losses else None, wall_s=round(time.time() - t0, 1),
                teacher_s=round(t_teacher, 1), student_s=round(t_student, 1), steps_run=len(losses),
                peak_mem_gb=(torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else None)


def eval_rows(cache, per_source, frames):
    """{source: [(mu (C, T), x1 (C, T), spk, id), ...]}: up to `per_source` held-out clips per source (evenly spread over the sorted ids), at least `frames` long."""
    by = {}
    for i in cache.eval_idx:
        if cache.index[i][2] >= frames:
            by.setdefault(cache.source[i], []).append(i)
    out = {}
    for s, ix in sorted(by.items()):
        ix = sorted(ix, key=lambda i: cache.ids[i])
        pick = [ix[int(k * len(ix) / per_source)] for k in range(min(per_source, len(ix)))]
        out[s] = [(torch.from_numpy(m), torch.from_numpy(x), torch.from_numpy(np.asarray(sp, dtype=np.float32)), cid) for m, x, sp, cid in (cache.clip(i) for i in pick)]
    return out


def evaluate_by_source(teacher_full, student_full, affine, rows_by_source, frames, device, amp):
    res = {s: dm.evaluate(teacher_full, student_full, affine, rows, frames, device, amp) for s, rows in rows_by_source.items()}
    keys = next(iter(res.values())).keys() if res else []
    res["_mean"] = {k: round(float(np.mean([v[k] for s, v in res.items() if s != "_mean"])), 4) for k in keys}
    return res


def prefix_share(sources, p, prefix, share):
    """Source probabilities `p` (aligned with `sources`) with the sources whose name starts with `prefix` rescaled to a total of `share` and the others to 1 - share (the proportions inside each
    group stay). No change when `share` is None or when every / no source matches."""
    p = np.asarray(p, dtype=np.float64)
    hit = np.array([str(s).startswith(prefix) for s in sources])
    if share is None or hit.all() or not hit.any():
        return p
    q = p.copy()
    q[hit] = p[hit] / p[hit].sum() * share
    q[~hit] = p[~hit] / p[~hit].sum() * (1.0 - share)
    return q


def parse_weights(text):
    return {k: float(v) for k, v in (x.split("=") for x in text.split(","))} if text else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="S1 cache directory (parts + optional exclude_ids.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    ap.add_argument("--total-steps", type=int, required=True, help="optimizer steps in all (a multiple of --group-steps)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--group-steps", type=int, default=4, help="minibatches cut from one super-batch sorted by teacher step count (1 = off)")
    ap.add_argument("--native-steps", type=int, default=10)
    ap.add_argument("--source-temp", type=float, default=0.5)
    ap.add_argument("--source-weights", default=None, help="e.g. esl=2,argmax=1 (overrides --source-temp)")
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=0, help="0 = only at the start and the end of each invocation")
    ap.add_argument("--n-eval-per-source", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--init-student", default=None, help="student_estimator.pt of an earlier run: start from it instead of the teacher + identity mixer (a fine-tune; --resume wins when a checkpoint exists)")
    ap.add_argument("--prefix-share", default=None, help="e.g. pred_=0.5: the sources whose name starts with `pred_` get 50%% of the draws, the others the rest (proportions inside each group kept)")
    ap.add_argument("--hf-weight", type=float, default=0.0, help="extra weight alpha on the 4-8 kHz mel bins of the velocity loss (1 + alpha there; 0 = the plain loss)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--time-limit-s", type=float, default=0, help="stop cleanly (checkpoint, exit code 3) after this many seconds; 0 = no limit")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefetch", type=int, default=2, help="super-batches a reader thread prepares ahead of the training step (0 = in the loop); the data does not depend on it")
    a = ap.parse_args()
    if a.total_steps % a.group_steps:
        raise SystemExit("--total-steps must be a multiple of --group-steps")
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    a.amp = dev.type == "cuda" and not a.no_amp
    a.source_weights = parse_weights(a.source_weights)
    a.ckpt_path = os.path.join(a.out, "ckpt.pt")
    t_start = time.time()
    cache = pc.S1Cache(a.cache)
    print(f"cache: {cache.n_clips} clips, {cache.hours:.1f} h, {len(cache.train_idx)} train / {len(cache.eval_idx)} eval, {cache.excluded} excluded; sources {sorted(set(cache.source))}", flush=True)
    sampler = HierarchicalSampler(cache.ids, cache.source, cache.train_idx, a.source_temp, a.source_weights)
    if a.prefix_share:
        pre, share = a.prefix_share.split("=")
        sampler.p = prefix_share(sampler.sources, sampler.p, pre, float(share))
    print("source probabilities:", {s: round(float(p), 3) for s, p in zip(sampler.sources, sampler.p)}, flush=True)
    teacher_full, student_full, affine = dm.build_models(dev, a.pretrained)
    rows = eval_rows(cache, a.n_eval_per_source, a.frames)
    if a.init_student and not (a.resume and os.path.exists(a.ckpt_path)):
        print(f"init student from {a.init_student}: {load_init_student(student_full.estimator, a.init_student)} tensors", flush=True)

    def do_eval(tag):
        student_full.estimator.eval()
        ev = evaluate_by_source(teacher_full, student_full, affine, rows, a.frames, dev, a.amp)
        student_full.estimator.train()
        print(f"eval {tag}:", json.dumps(ev), flush=True)
        return ev

    if a.resume and os.path.exists(a.ckpt_path):
        student_full.estimator.load_state_dict(torch.load(a.ckpt_path, map_location="cpu")["student"])
    ev0 = do_eval("at start")
    stop = (lambda: (time.time() - t_start) > a.time_limit_s) if a.time_limit_s else None  # noqa: E731
    res = train_loop(teacher_full.estimator, student_full.estimator, affine, cache, sampler, a, dev, resume=a.resume, should_stop=stop, log=lambda m: print(m, flush=True), eval_cb=lambda st: do_eval(f"step {st}"))
    ev1 = do_eval("at end")
    torch.save(student_full.estimator.state_dict(), os.path.join(a.out, "student_estimator.pt"))
    n_run = len([f for f in os.listdir(a.out) if f.startswith("run_")])
    out = dict(res, args={k: v for k, v in vars(a).items()}, samples_per_s=round(res["steps_run"] * a.bs / max(res["wall_s"], 1e-9), 2), eval_start=ev0, eval_end=ev1,
               n_params_estimator=sum(p.numel() for p in student_full.estimator.parameters()))
    json.dump(out, open(os.path.join(a.out, f"run_{n_run:03d}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("args", "eval_start", "eval_end")}), flush=True)
    sys.exit(0 if res["finished"] else 3)


if __name__ == "__main__":
    main()
