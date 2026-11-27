"""Stage S3 of docs/intmeanflow-decoder-plan.md: IntMeanFlow distillation of the S2 model T2 (a 10-step decoder that follows the contour) into a 1-2 step student that follows it too: the deliverable.

Same recipe as stage S1 (`scripts/train_s1.py`, `scripts/distill_intmeanflow.py`): the student is the teacher's estimator plus the `r` time mixer (identity-initialised), trained on (t, r) pairs to predict the teacher's AVERAGE velocity over [t, r], whose
target is the teacher's own Euler steps on its native cosine grid (CFG 0.7 in the teacher only; masked MSE); data and exact resume as in S1. What S3 adds:

  * the teacher is T2 (`--teacher`: an S2 checkpoint, `ckpt.pt` or `s2_estimator.pt` + `contour_proj.pt`) and the STUDENT IS INITIALISED FROM T2 (not from the S1 student): both are `ContourEstimator`s, mu gets `proj(contour)` added
  * the teacher's velocity uses contour guidance, `v = (1 + cfg) [v_nc + w_c (v_cc - v_nc)] - cfg v_u` (`jyutvoice.flow.contour.guided_velocity_fn`, `--w-contour`, tuned on the S2 gate, expected 1-2); w_c = 1 costs two evaluations per
    teacher step like S1, any other value three
  * contour dropout (`--ctr-drop`, 0.25): the student and the teacher both get a zero contour for such a sample, so a zero contour reproduces the unconditioned behaviour
  * the x-vector of a clip is swapped for another clip's of the same speaker, as in S2
  * evaluation per source: student 1- and 2-step mel L1 to the teacher's 10-step sample (same noise, same contour), the teacher's own 5-step sample for scale, and how much the contour changes the output (mel L1 between the true and a zero
    contour) for the 1-step student against the teacher: a student that ignores the contour has a ratio near 0

    JV_ROOT=<code tree> python scripts/train_s3.py --cache <S1 cache> --ctr <contour dir> --teacher runs/s2_main/ckpt.pt --out runs/s3 --total-steps 25000 --bs 16 --resume --time-limit-s 30000
"""
import argparse
import concurrent.futures
import copy
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import distill_intmeanflow as dm  # noqa: E402
import train_s1 as t1  # noqa: E402
import train_s2 as t2  # noqa: E402
from jyutvoice.flow import contour as ct  # noqa: E402


def make_superbatch(cache, sampler, a, sb):
    """Everything the optimizer steps of super-batch `sb` need, a function of (seed, sb) only: crops with swapped x-vectors and contours, (t, r), noise, the contour-dropout draw, the step-count groups and their order."""
    G, bs = max(1, a.group_steps), a.bs
    rng_py, gen, rng_np = t1.superbatch_rng(a.seed, sb)
    idx = sampler.draw(bs * G, rng_np)
    mu, x1, spk, mask, ctr, _ = t2.collate(cache, idx, a.frames, rng_np, a.swap_prob, a.swap_min_cos, getattr(a, "swap_min_cos_other", 0.7))
    t, r = dm.sample_times(bs * G, generator=gen)
    z0 = torch.randn(x1.shape, generator=gen)
    keep = (torch.rand(bs * G, generator=gen) > a.ctr_drop).float()
    groups = t1.group_by_steps(t1.step_counts(t, r, a.native_steps), G)
    order = list(range(len(groups)))
    rng_py.shuffle(order)
    return mu, x1, spk, mask, ctr, t, r, z0, keep, groups, order


def distill_loss(teacher, student, affine, mu, x1, spk, mask, ctr, t, r, z0, keep, a, device):
    """One minibatch: (masked MSE of the student's average velocity against the teacher's integral target, teacher seconds). Tensors are on `device`; `ctr` is raw, `keep` (B,) zeroes the contour of dropped samples."""
    cond = torch.zeros_like(mu)
    c = affine(spk)
    ctr = ctr * keep.view(-1, 1, 1)
    z_t = (1 - (1 - dm.SIGMA_MIN) * t.view(-1, 1, 1)) * z0 + t.view(-1, 1, 1) * x1
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=a.amp):
        vfn = ct.guided_velocity_fn(teacher, mask, mu, c, cond, ctr, cfg=a.cfg, w_contour=a.w_contour)
        times, _ = dm.native_times(t, r, a.native_steps)
        target, _ = dm.integral_velocity_target(lambda z, tau: vfn(z, tau).float(), z_t, t, r, times=times)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=a.amp):
        pred = student(z_t, mask, mu, t, c, cond, contour=ctr, r=r)
    sq = (pred.float() - target) ** 2 * mask
    return sq.sum() / (mask.sum() * pred.shape[1])


def train_loop(teacher, student, affine, cache, sampler, a, device, resume=False, should_stop=None, log=print, eval_cb=None):
    """Returns dict(step, finished, loss_first, loss_last, wall_s, teacher_s, student_s, steps_run, peak_mem_gb)."""
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    step = 0
    if resume and os.path.exists(a.ckpt_path):
        ck = torch.load(a.ckpt_path, map_location="cpu")
        student.load_state_dict(ck["student"]); opt.load_state_dict(ck["opt"]); step = int(ck["step"])
        log(f"resumed from {a.ckpt_path} at step {step}")
    G, bs, total = max(1, a.group_steps), a.bs, a.total_steps
    save_every = max(1, a.ckpt_every // G) if a.ckpt_every else 0
    student.train()
    losses, t0 = [], time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)  # noqa: E731
    finished = True
    n_ahead = max(0, int(getattr(a, "prefetch", 0)))
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1) if n_ahead else None
    pending = {}

    def fetch(sb):
        if pool is None:
            return make_superbatch(cache, sampler, a, sb)
        for k in range(sb, min(sb + n_ahead + 1, (total + G - 1) // G)):
            if k not in pending:
                pending[k] = pool.submit(make_superbatch, cache, sampler, a, k)
        return pending.pop(sb).result()

    t_all = 0.0
    while step < total:
        if should_stop is not None and should_stop():
            t1.save_ckpt(a.ckpt_path, student, opt, step)
            finished = False
            break
        sb = step // G
        mu, x1, spk, mask, ctr, t, r, z0, keep, groups, order = fetch(sb)
        for gi in order:
            if step >= total:
                break
            sel = groups[gi]
            batch = [v[sel].to(device) for v in (mu, x1, spk, mask, ctr, t, r, z0, keep)]
            for g_ in opt.param_groups:
                g_["lr"] = t1.lr_at(step, total, a.lr, a.warmup, a.min_lr_frac)
            sync(); ts0 = time.time()
            loss = distill_loss(teacher, student, affine, *batch, a, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sync(); t_all += time.time() - ts0
            step += 1
            losses.append(loss.item())
            if a.log_every and step % a.log_every == 0:
                log(f"step {step}/{total} loss {losses[-1]:.4f} grad {float(gn):.2f} lr {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f} s")
        if save_every and (step // G) % save_every == 0 and step < total:
            t1.save_ckpt(a.ckpt_path, student, opt, step)
        ev_every = getattr(a, "eval_every", 0)
        if eval_cb is not None and ev_every and (step // G) % max(1, ev_every // G) == 0 and step < total:
            eval_cb(step)
            student.train()
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)
    if finished:
        t1.save_ckpt(a.ckpt_path, student, opt, step)
    k = max(1, len(losses) // 10)
    return dict(step=step, finished=finished, loss_first=float(np.mean(losses[:k])) if losses else None, loss_last=float(np.mean(losses[-k:])) if losses else None, wall_s=round(time.time() - t0, 1),
                step_s=round(t_all, 1), steps_run=len(losses), peak_mem_gb=(torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else None)


@torch.no_grad()
def student_sample(student, mu, mask, c, ctr, noise, k):
    """The student's k-step MeanFlow sample on a uniform grid (as `dm.evaluate`): z += (b - a) * u(z, a, b)."""
    z, grid = noise, torch.linspace(0, 1, k + 1, device=mu.device)
    for a_, b_ in zip(grid[:-1], grid[1:]):
        z = z + (b_ - a_) * student(z, mask, mu, a_.view(1).expand(z.shape[0]), c, torch.zeros_like(mu), contour=ctr, r=b_.view(1).expand(z.shape[0])).float()
    return z


@torch.no_grad()
def evaluate(teacher, student, affine, rows, a, device):
    """Per source dict of means over held-out clips (first `a.frames` frames, same noise for all): l1_s1 / l1_s2 / l1_t5 (the student's 1- and 2-step and the teacher's 5-step sample against the teacher's 10-step one, same contour),
    `ctr_effect_t` / `ctr_effect_s1` (mel L1 between the sample with the true and with a zero contour: teacher 10 steps, student 1 step) and their ratio."""
    teacher.eval(); student.eval()
    out = {}
    for s, idx in rows.items():
        res = {k: [] for k in ("l1_s1", "l1_s2", "l1_t5", "ctr_effect_t", "ctr_effect_s1")}
        for (mu, ctr, spk) in idx:
            mu = mu[:, : a.frames].unsqueeze(0).to(device); ctr = ctr[:, : a.frames].unsqueeze(0).to(device)
            T = mu.shape[-1]
            mask, c = torch.ones(1, 1, T, device=device), affine(spk.unsqueeze(0).to(device))
            noise = a.noise[:, :, :T].to(device)
            zero = torch.zeros_like(ctr)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=a.amp):
                t10 = ct.sample(teacher, mu, mask, c, ctr, noise, 10, a.cfg, a.w_contour).float()
                t5 = ct.sample(teacher, mu, mask, c, ctr, noise, 5, a.cfg, a.w_contour).float()
                t10z = ct.sample(teacher, mu, mask, c, zero, noise, 10, a.cfg, a.w_contour).float()
                s1, s2 = student_sample(student, mu, mask, c, ctr, noise, 1), student_sample(student, mu, mask, c, ctr, noise, 2)
                s1z = student_sample(student, mu, mask, c, zero, noise, 1)
            res["l1_s1"].append((s1 - t10).abs().mean().item()); res["l1_s2"].append((s2 - t10).abs().mean().item()); res["l1_t5"].append((t5 - t10).abs().mean().item())
            res["ctr_effect_t"].append((t10 - t10z).abs().mean().item()); res["ctr_effect_s1"].append((s1 - s1z).abs().mean().item())
        out[s] = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
        out[s]["ctr_effect_ratio"] = round(out[s]["ctr_effect_s1"] / max(out[s]["ctr_effect_t"], 1e-9), 3)
    keys = next(iter(out.values())).keys() if out else []
    out["_mean"] = {k: round(float(np.mean([v[k] for v in out.values()])), 4) for k in keys}
    return out


def rows_for(cache, by_source):
    """{source: [(mu (80, T), contour (3, T), spk (192,)), ...]} for {source: [clip index, ...]}."""
    return {s: [(torch.from_numpy(mu), torch.from_numpy(ctr), torch.from_numpy(np.asarray(spk, dtype=np.float32))) for mu, _, spk, ctr, _ in (cache.clip(i) for i in idx)] for s, idx in by_source.items()}


def eval_rows(cache, per_source, frames):
    """The held-out clips `train_s2.eval_rows` picks, as `rows_for` gives them."""
    return rows_for(cache, t2.eval_rows(cache, per_source, frames))


def load_teacher(device, pretrained, teacher_ckpt):
    """(T2: a ContourEstimator around the pretrained estimator with the S2 weights, frozen; speaker layer). `teacher_ckpt` is an S2 `ckpt.pt` (a dict with `model`) or a state dict of the ContourEstimator."""
    sd = torch.load(teacher_ckpt, map_location="cpu")
    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    teacher, affine = t2.build_model(device, pretrained, hidden=ct.hidden_from_state(sd))  # 1x1 projection or conv adapter
    teacher.load_state_dict(sd)
    return teacher.eval().requires_grad_(False), affine


def student_from_teacher(teacher):
    """The student: T2's weights (estimator AND contour projection) plus the `r` time mixer, identity-initialised, so at the start it is the teacher's plain (unguided) velocity and a contour changes it as it changes T2's."""
    student = copy.deepcopy(teacher).requires_grad_(True)
    student.freeze_backbone = False  # T2 may have a frozen backbone (S2 variant b); the student trains everything
    student.estimator.enable_meanflow().to(next(teacher.parameters()).device)
    dm.init_mixer_identity(student.estimator)
    return student


def init_student_estimator(student, path):
    """Start the student's ESTIMATOR (backbone + `r` mixer) from an S1 student (`student_estimator.pt`, or an S1 `ckpt.pt` with a `student` entry) instead of T2's weights. Valid when T2's backbone is the S1 teacher's (variant b: the
    frozen estimator): the S1 student already predicts that backbone's average velocity, and only the contour path (T2's adapter, which stays) is new. Strict: every key must match."""
    sd = torch.load(path, map_location="cpu")
    sd = sd["student"] if isinstance(sd, dict) and "student" in sd else sd
    student.estimator.load_state_dict(sd)
    return student


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ctr", required=True)
    ap.add_argument("--partners", default=None)
    ap.add_argument("--prefix", default="s1ds")
    ap.add_argument("--teacher", required=True, help="S2 checkpoint (ckpt.pt with a `model` entry, or a state dict of the ContourEstimator)")
    ap.add_argument("--init-estimator", default=None, help="S1 student (student_estimator.pt or an S1 ckpt.pt): start the student's estimator from it; T2's contour adapter is kept (only for a T2 with a frozen backbone)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    ap.add_argument("--total-steps", type=int, required=True, help="a multiple of --group-steps")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--group-steps", type=int, default=4)
    ap.add_argument("--native-steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=dm.CFG_RATE)
    ap.add_argument("--w-contour", type=float, default=1.0, help="contour guidance weight of the teacher (1 = plain conditioning)")
    ap.add_argument("--ctr-drop", type=float, default=0.25)
    ap.add_argument("--swap-prob", type=float, default=1.0)
    ap.add_argument("--swap-min-cos", type=float, default=0.6)
    ap.add_argument("--swap-min-cos-other", type=float, default=0.7)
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
    ap.add_argument("--prefetch", type=int, default=2)
    a = ap.parse_args()
    if a.total_steps % a.group_steps:
        raise SystemExit("--total-steps must be a multiple of --group-steps")
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    a.amp = dev.type == "cuda" and not a.no_amp
    a.source_weights = t1.parse_weights(a.source_weights)
    a.ckpt_path = os.path.join(a.out, "ckpt.pt")
    t_start = time.time()
    cache = t2.S2Cache(a.cache, a.ctr, prefix=a.prefix, partners_path=a.partners)
    print(f"cache: {cache.n_clips} clips, {cache.kept_hours:.1f} h drawable, {len(cache.train_idx)} train / {len(cache.eval_idx)} eval; sources {sorted(set(cache.source))}", flush=True)
    sampler = t1.HierarchicalSampler(cache.ids, cache.source, cache.train_idx, a.source_temp, a.source_weights)
    teacher, affine = load_teacher(dev, a.pretrained, a.teacher)
    student = student_from_teacher(teacher)
    if a.init_estimator:
        init_student_estimator(student, a.init_estimator)
        print(f"student estimator initialised from {a.init_estimator}", flush=True)
    a.noise = teacher.rand_noise
    rows = eval_rows(cache, a.n_eval_per_source, a.frames)

    def do_eval(tag):
        ev = evaluate(teacher, student, affine, rows, a, dev)
        print(f"eval {tag}:", json.dumps(ev), flush=True)
        return ev

    if a.resume and os.path.exists(a.ckpt_path):
        student.load_state_dict(torch.load(a.ckpt_path, map_location="cpu")["student"])
    ev0 = do_eval("at start")
    stop = (lambda: (time.time() - t_start) > a.time_limit_s) if a.time_limit_s else None  # noqa: E731
    res = train_loop(teacher, student, affine, cache, sampler, a, dev, resume=a.resume, should_stop=stop, log=lambda m: print(m, flush=True), eval_cb=lambda st: do_eval(f"step {st}"))
    ev1 = do_eval("at end")
    torch.save(student.estimator.state_dict(), os.path.join(a.out, "student_estimator.pt"))
    torch.save(student.proj.state_dict(), os.path.join(a.out, "contour_proj.pt"))
    n_run = len([f for f in os.listdir(a.out) if f.startswith("run_")])
    out = dict(res, args={k: v for k, v in vars(a).items() if k != "noise"}, samples_per_s=round(res["steps_run"] * a.bs / max(res["wall_s"], 1e-9), 2), eval_start=ev0, eval_end=ev1,
               n_params_estimator=sum(p.numel() for p in student.estimator.parameters()), n_params_added=student.n_added_parameters())
    json.dump(out, open(os.path.join(a.out, f"run_{n_run:03d}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("args", "eval_start", "eval_end")}), flush=True)
    sys.exit(0 if res["finished"] else 3)


if __name__ == "__main__":
    main()
