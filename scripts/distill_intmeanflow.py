"""IntMeanFlow distillation of CosyVoice2's flow decoder into a 1-2 step student (stage S1 of docs/intmeanflow-decoder-plan.md).

Method (Int-MeanFlow, arXiv 2510.07979, section 3): the student estimator is the teacher's plus a time mixer that fuses the start-time and the end-time embedding (`enable_meanflow()`,
initialised as [I 0] so the student starts as the teacher). For a random interval [t, r] the target is the average velocity of the TEACHER's ODE (with classifier-free guidance) over it:
Euler steps of the teacher from z_t on its own cosine grid (the sampler's exact 10 steps for [0, 1]), then (z_r - z_t) / (r - t); r = t gives the teacher's instantaneous velocity. The student gets no CFG and no JVP. Loss: masked MSE.
z_t is on the data path z_t = (1 - (1 - sigma) t) z_0 + t x_1 (x_1 = the real mel), the same path the teacher was trained on. Times are in the flow's own time tau (the cosine warp of the
sampler is only a choice of grid, the estimator takes tau).

    python scripts/distill_intmeanflow.py --shards 'data/zjg/shards/shard_*' --n 1000 --out runs/s1_smoke --device cuda

Smoke mode (the default numbers) = a 1,000-sample pass: measures step time, memory and the loss curve, and compares 1- and 2-step samples of the student with the teacher's 10-step output on
held-out clips (mel L1, and the energy above 4 kHz (`hf4_*`, mel bins 62-79; `hf_*` is an overall level, not a band), the defect plain MeanFlow showed on bright voices). Data: shard rows with `audio` (24 kHz), `decoder_h` (the flow encoder's output = mu, at
the mel rate) and `spk_emb` (CAMPPlus, 192-d).
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # JV_ROOT: a code tree elsewhere (configs/, pretrained_models/, jyutvoice/)
sys.path.insert(0, ROOT)

SIGMA_MIN = 1e-6
CFG_RATE = 0.7  # the teacher's inference_cfg_rate


def init_mixer_identity(estimator):
    """Int-MeanFlow initialisation (their eq. 10): the mixer W maps [e_t, e_r] to e_t, so the student behaves like the teacher until it is trained. Needs `enable_meanflow()`."""
    w = estimator.time_embed_mixer.weight
    d = w.shape[0]
    with torch.no_grad():
        w.zero_()
        w[:, :d] = torch.eye(d)
    return estimator


def sample_times(b, generator=None, p_instant=0.2, p_full=0.3, device="cpu"):
    """(t, r) in tau, shape (b,), t <= r. p_instant: r = t (the teacher's own velocity); p_full: t = 0, r = 1 (the one-step case); the rest: a sorted pair drawn with the cosine warp
    tau = 1 - cos(u pi / 2), which puts more of them at the noisy end where the sampler spends its steps."""
    u = torch.rand(b, 2, generator=generator, device=device)
    tau = 1 - torch.cos(u * 0.5 * math.pi)
    t, r = tau.min(1).values, tau.max(1).values
    k = torch.rand(b, generator=generator, device=device)
    inst = k < p_instant
    full = (k >= p_instant) & (k < p_instant + p_full)
    r = torch.where(inst, t, r)
    t = torch.where(full, torch.zeros_like(t), t)
    r = torch.where(full, torch.ones_like(r), r)
    return t, r


def _tau_to_u(tau):
    return torch.acos((1 - tau).clamp(-1.0, 1.0)) * 2 / math.pi


def native_step_counts(t, r, native_steps=10):
    """Number of teacher Euler steps each sample needs on its native grid (0 where r == t): what `native_times` pads to the batch maximum. Grouping samples by this count saves teacher work."""
    k_i = torch.clamp(torch.round((_tau_to_u(r) - _tau_to_u(t)) * native_steps), min=1).long()
    return torch.where(r > t, k_i, torch.zeros_like(k_i))


def native_times(t, r, native_steps=10):
    """Per-sample Euler step boundaries on the teacher's OWN grid: its sampler walks tau = 1 - cos(pi u / 2) with u uniform, so between t and r take equal steps in u, about `native_steps`
    per unit of u (at least one). Returns (times (b, K + 1), K) with K = the largest count in the batch; a sample with fewer steps repeats r at the end (step length 0). For t = 0, r = 1
    these are exactly the sampler's 10 steps; a uniform grid in tau is a different, much coarser solver (measured: a uniform 4-step sample is 0.79 mel L1 from the native 10-step one)."""
    ut, ur = _tau_to_u(t), _tau_to_u(r)
    k_i = native_step_counts(t, r, native_steps)
    kmax = max(int(k_i.max()), 1)
    j = torch.arange(kmax + 1, device=t.device).unsqueeze(0)  # (1, K + 1)
    frac = torch.minimum(j / k_i.clamp(min=1).unsqueeze(1), torch.ones_like(j, dtype=t.dtype))
    uk = ut.unsqueeze(1) + (ur - ut).unsqueeze(1) * frac
    times = 1 - torch.cos(uk * 0.5 * math.pi)
    times[:, 0], times[torch.arange(len(t)), k_i] = t, r  # exact end points
    return times, kmax


def integral_velocity_target(velocity, z_t, t, r, steps=None, times=None):
    """The average velocity of an ODE over [t, r] by Euler steps (Int-MeanFlow eq. 4-6): (z_r - z_t) / (r - t). `velocity(z, tau)` -> dz/dtau for a batch (tau shape (b,)); t, r shape (b,).
    Either `steps` equal steps in tau, or `times` (b, K + 1) boundaries per sample (`native_times`; repeated end points are zero-length steps). Where r == t the target is the instantaneous
    velocity at t. Returns (target, z_r)."""
    b = z_t.shape[0]
    shape = (b,) + (1,) * (z_t.dim() - 1)
    if times is None:
        times = t.unsqueeze(1) + (r - t).unsqueeze(1) * (torch.arange(steps + 1, device=t.device, dtype=t.dtype) / steps).unsqueeze(0)
    gap = (r - t).view(shape)
    inst = gap.abs() < 1e-8
    z = z_t
    for k in range(times.shape[1] - 1):
        dt = (times[:, k + 1] - times[:, k]).view(shape)
        if bool((dt == 0).all()):
            continue
        z = z + dt * velocity(z, times[:, k])
    safe = torch.where(inst, torch.ones_like(gap), gap)
    target = torch.where(inst, velocity(z_t, t), (z - z_t) / safe)
    return target, z


def teacher_velocity_fn(estimator, mask, mu, spks, cond, cfg=CFG_RATE):
    """The teacher's velocity with classifier-free guidance (as `ConditionalCFM.solve_euler`: the unconditional branch has mu, spks and cond zeroed), one batched call."""
    mask2, mu2, cond2 = torch.cat([mask, mask]), torch.cat([mu, torch.zeros_like(mu)]), torch.cat([cond, torch.zeros_like(cond)])
    spks2 = torch.cat([spks, torch.zeros_like(spks)])

    def v(z, tau):
        out = estimator(torch.cat([z, z]), mask2, mu2, torch.cat([tau, tau]), spks2, cond2)
        vc, vu = out.chunk(2)
        return (1.0 + cfg) * vc - cfg * vu

    return v


def load_rows(pattern, n, n_eval, frames, device="cpu"):
    """n + n_eval rows spread over the shards: (mu (80, T), x1 mel (80, T), spk (192,) L2-normalised), T >= frames. Decodes the audio and takes its mel here."""
    import datasets

    from jyutvoice.utils.audio import mel_spectrogram

    paths = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
    need = n + n_eval
    per = max(1, math.ceil(need / len(paths)))
    rows = []
    for p in paths:
        ds = datasets.load_from_disk(p)
        taken = 0
        for r in ds:
            if r.get("duration") is None or r["duration"] < frames / 50 + 0.2 or r.get("decoder_h") is None or r.get("spk_emb") is None:
                continue
            a = torch.tensor(r["audio"]["array"], dtype=torch.float32)
            mel = mel_spectrogram(a.unsqueeze(0))[0]  # (80, T)
            mu = torch.tensor(r["decoder_h"], dtype=torch.float32).T  # (80, T)
            t = min(mel.shape[1], mu.shape[1])
            if t < frames:
                continue
            rows.append((mu[:, :t].contiguous(), mel[:, :t].contiguous(), F.normalize(torch.tensor(r["spk_emb"], dtype=torch.float32), dim=0), r.get("id")))
            taken += 1
            if taken >= per or len(rows) >= need:
                break
        if len(rows) >= need:
            break
    random.Random(0).shuffle(rows)
    return rows[:n], rows[n:need]


def crop(rows, idx, frames, rng):
    mus, x1s, spk = [], [], []
    for i in idx:
        mu, x1, s, _ = rows[i]
        o = rng.randint(0, mu.shape[1] - frames)
        mus.append(mu[:, o : o + frames]); x1s.append(x1[:, o : o + frames]); spk.append(s)
    return torch.stack(mus), torch.stack(x1s), torch.stack(spk)


def build_models(device, pretrained):
    from hyperpyyaml import load_hyperpyyaml

    cfg = load_hyperpyyaml(open(os.path.join(ROOT, "configs/onnx_infer.yaml")))
    from jyutvoice.utils.onnx_infer import load_flow_decoder

    teacher, affine = load_flow_decoder(cfg, os.path.join(pretrained, "flow_decoder.pt"), device, unpadded_attention=False)
    cfg2 = load_hyperpyyaml(open(os.path.join(ROOT, "configs/onnx_infer.yaml")))
    student, _ = load_flow_decoder(cfg2, os.path.join(pretrained, "flow_decoder.pt"), device, unpadded_attention=False)
    student.estimator.enable_meanflow().to(device)
    init_mixer_identity(student.estimator)
    for m in (teacher, affine):
        m.eval().requires_grad_(False)
    return teacher, student, affine


@torch.no_grad()
def evaluate(teacher, student, affine, rows, frames, device, amp):
    """Held-out clips (the first `frames` frames of each), same noise as inference (the decoder's fixed buffer): mel L1 of the student's 1- and 2-step samples and of the teacher's own
    5-step sample to the teacher's 10-step sample, and the mean log-mel difference in dB (natural-log mel: 8.686 dB per unit): `hf4_*` = mel bins 62-79 of 80 = 4-8 kHz over all frames (the plan's
    brightness gate) and `hf_*` = ALL 80 bins over the frames from the 41st on, an overall level difference (the first S1 runs and the smoke pilot reported it as "high band above 4 kHz": it was
    never a band, `m[:, 40:]` sliced the time axis of a (bins, frames) array; bin 40 is at 1.7 kHz anyway)."""
    res = {k: [] for k in ("l1_s1", "l1_s2", "l1_t5", "l1_real_t10", "hf_s1_db", "hf_s2_db", "hf_t5_db", "hf4_s1_db", "hf4_s2_db", "hf4_t5_db")}
    for mu, x1, spk, _ in rows:
        mu = mu[:, :frames].unsqueeze(0).to(device)
        x1 = x1[:, :frames].unsqueeze(0).to(device)
        mask = torch.ones(1, 1, frames, device=device)
        c = affine(spk.unsqueeze(0).to(device))
        z0 = teacher.rand_noise[:, :, :frames].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            t10, _ = teacher(mu=mu, mask=mask, spks=c, cond=torch.zeros_like(mu), n_timesteps=10, temperature=1.0, streaming=False)
            t5, _ = teacher(mu=mu, mask=mask, spks=c, cond=torch.zeros_like(mu), n_timesteps=5, temperature=1.0, streaming=False)
            outs = {}
            for k in (1, 2):
                z, grid = z0, torch.linspace(0, 1, k + 1, device=device)
                for a, b in zip(grid[:-1], grid[1:]):
                    u = student.estimator(z, mask, mu, a.view(1), c, torch.zeros_like(mu), False, b.view(1))
                    z = z + (b - a) * u.float()
                outs[k] = z
        hf = lambda m: m[:, 40:].mean().item()  # noqa: E731
        hf4 = lambda m: m[62:].mean().item()  # noqa: E731  (m is (80 mel bins, frames); bin 62 is at 4.0 kHz)
        res["l1_s1"].append((outs[1] - t10).abs().mean().item()); res["l1_s2"].append((outs[2] - t10).abs().mean().item())
        res["l1_t5"].append((t5 - t10).abs().mean().item()); res["l1_real_t10"].append((x1 - t10).abs().mean().item())
        res["hf_s1_db"].append(8.686 * (hf(outs[1][0]) - hf(t10[0]))); res["hf_s2_db"].append(8.686 * (hf(outs[2][0]) - hf(t10[0])))
        res["hf_t5_db"].append(8.686 * (hf(t5[0]) - hf(t10[0])))
        res["hf4_s1_db"].append(8.686 * (hf4(outs[1][0]) - hf4(t10[0]))); res["hf4_s2_db"].append(8.686 * (hf4(outs[2][0]) - hf4(t10[0])))
        res["hf4_t5_db"].append(8.686 * (hf4(t5[0]) - hf4(t10[0])))
    return {k: round(sum(v) / len(v), 4) for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000, help="training samples (one pass = n / bs steps per epoch)")
    ap.add_argument("--n-eval", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--frames", type=int, default=250, help="crop length in mel frames (50 per second): 250 = 5 s, the basis of the plan's cost numbers")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--teacher-grid", choices=("native", "uniform"), default="native", help="native: the teacher's own cosine grid (10 steps per unit of u, so the sampler's exact 10 steps for [0, 1]); "
                    "uniform: --teacher-steps equal steps in tau (a different, coarser solver: the first smoke runs used 4 and distilled that instead of the 10-step teacher)")
    ap.add_argument("--native-steps", type=int, default=10)
    ap.add_argument("--teacher-steps", type=int, default=4, help="K for --teacher-grid uniform")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    amp = (dev.type == "cuda") and not a.no_amp
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    t0 = time.time()
    train_rows, eval_rows = load_rows(a.shards, a.n, a.n_eval, a.frames)
    print(f"loaded {len(train_rows)} train + {len(eval_rows)} eval rows in {time.time() - t0:.0f} s", flush=True)
    teacher, student, affine = build_models(dev, a.pretrained)
    n_params = sum(p.numel() for p in student.estimator.parameters())
    n_mixer = sum(p.numel() for p in student.estimator.time_embed_mixer.parameters())
    print(f"student estimator {n_params / 1e6:.2f}M parameters (time mixer {n_mixer / 1e6:.2f}M)", flush=True)
    ev0 = evaluate(teacher, student, affine, eval_rows, a.frames, dev, amp)
    print("eval at init (student = teacher + identity mixer):", ev0, flush=True)

    student.estimator.train()
    opt = torch.optim.AdamW(student.estimator.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    steps_per_epoch = len(train_rows) // a.bs
    total = steps_per_epoch * a.epochs
    log, tt_teacher, tt_student, t_start = [], 0.0, 0.0, time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    step = 0
    for ep in range(a.epochs):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        for s in range(steps_per_epoch):
            idx = order[s * a.bs : (s + 1) * a.bs]
            mu, x1, spk = (x.to(dev) for x in crop(train_rows, idx, a.frames, rng))
            b = mu.shape[0]
            mask = torch.ones(b, 1, a.frames, device=dev)
            cond = torch.zeros_like(mu)
            c = affine(spk)
            t, r = sample_times(b, device=dev)
            z0 = torch.randn_like(x1)
            tt = t.view(-1, 1, 1)
            z_t = (1 - (1 - SIGMA_MIN) * tt) * z0 + tt * x1
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                vfn = teacher_velocity_fn(teacher.estimator, mask, mu, c, cond)
                if a.teacher_grid == "native":
                    times, _ = native_times(t, r, a.native_steps)
                    target, _ = integral_velocity_target(lambda z, tau: vfn(z, tau).float(), z_t, t, r, times=times)
                else:
                    target, _ = integral_velocity_target(lambda z, tau: vfn(z, tau).float(), z_t, t, r, steps=a.teacher_steps)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            tt_teacher += time.time() - ts
            ts = time.time()
            lr = a.lr * min(1.0, (step + 1) / 10)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                pred = student.estimator(z_t, mask, mu, t, c, cond, False, r)
            loss = F.mse_loss(pred.float() * mask, target * mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(student.estimator.parameters(), 1.0)
            opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            tt_student += time.time() - ts
            step += 1
            log.append({"step": step, "loss": loss.item(), "grad_norm": float(gn), "frac_full": float(((t == 0) & (r == 1)).float().mean())})
            if step % 10 == 0 or step == total:
                print(f"step {step}/{total} loss {loss.item():.4f} grad {float(gn):.2f} {time.time() - t_start:.0f} s", flush=True)
    wall = time.time() - t_start
    student.estimator.eval()
    ev1 = evaluate(teacher, student, affine, eval_rows, a.frames, dev, amp)
    print("eval after training:", ev1, flush=True)
    mem = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else None
    torch.save(student.estimator.state_dict(), os.path.join(a.out, "student_estimator.pt"))
    first = [x["loss"] for x in log[: max(1, len(log) // 10)]]
    last = [x["loss"] for x in log[-max(1, len(log) // 10) :]]
    out = {
        "args": vars(a), "n_params_estimator": n_params, "n_params_mixer": n_mixer, "steps": step, "wall_s": round(wall, 1), "teacher_s": round(tt_teacher, 1), "student_s": round(tt_student, 1),
        "s_per_step": round(wall / step, 3), "samples_per_s": round(step * a.bs / wall, 2), "peak_mem_gb": mem, "loss_first_10pct": sum(first) / len(first), "loss_last_10pct": sum(last) / len(last),
        "eval_init": ev0, "eval_after": ev1, "log": log,
    }
    json.dump(out, open(os.path.join(a.out, "smoke.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("log", "args")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
