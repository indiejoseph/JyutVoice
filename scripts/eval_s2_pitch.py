"""S2 gate probe (docs/intmeanflow-decoder-plan.md section 3): does the decoder follow the contour it is given? Cross-resynthesis with an ORACLE contour: expressive held-out clips of the S1 cache supply the content
(`mu`, real flow-encoder states) and their own relative contour; the x-vector is a TARGET voice's (flat voices included). The output is vocoded (HiFT) and its pitch is measured with the tracker of the contours
(pyworld DIO, `scripts/build_s2_contours.py`), so the output and the conditioning are compared on the same scale.

Per render: sd_ratio = F0 sd (semitones, voiced frames) of the output / that of the source contour (the plan's gate: at least 0.80; the unconditioned frozen decoder gives about 0.52), corr / rmse = Pearson r and
rmse in semitones between the output's and the source's relative F0 on frames voiced in both. Register: `register_st` = 12 log2(median F0 of the output / median F0 of the TARGET voice's own speech) is
informational only (the content states `mu` of the source clip carry the source speaker's register, so even the unconditioned decoder lands several semitones off); the GATE is `register_shift_st` = the same
ratio against the unconditioned render of the same clip and voice, i.e. what the contour itself adds (within 1 st on every voice: a male contour must not drag a female voice). Level and tilt (4-8 kHz minus the
rest of the log-mel, in dB) are reported per condition: S2 is trained on real conversational mel, which sits lower than the teacher's guided output, and the API levels the audio anyway, so the level offset is
not a defect but the tilt must stay (it is what the brightness gate looks at after levelling). Conditions: `orig` (the pretrained decoder, no contour: "today"), `s2` (the S2 model with the true contour), `s2_zero` (zero contour: must
behave like the unconditioned model), `s2_w<k>` (contour guidance weight k, with --w). Zero-contour gate: LEVEL-MATCHED mel L1 (each mel minus its own mean) between `s2_zero` and `orig` within the same measure
between two noise draws of `orig`; the raw L1 and the level offset are printed too.

    JV_ROOT=<code tree> python scripts/eval_s2_pitch.py --cache <S1 cache> --ctr <contour dir> --voices voices_probe.npz --ckpt runs/s2_main/ckpt.pt --out tmp/s2_eval --n-clips 12
`voices_probe.npz` (made once, locally, from the voice wavs by tmp/s1_genkai/make_voices_probe.py): names, xvec (n, 192 unit CAMPPlus vectors), median_hz (n,), f0_sd_st (n,).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GATES = dict(sd_ratio=0.80, register_st=1.0)


# ---- metrics that need no model (tests/test_eval_s2_pitch.py) -----------------------------------------------------------------------------------------------------------------------------

def pitch_follow_metrics(out_rel, out_voiced, src_rel, src_voiced, min_frames=20):
    """sd of the voiced relative F0 (semitones) of output and source, their ratio, and Pearson r / rmse on the frames voiced in both. Arrays of equal length; NaN when fewer than `min_frames` frames qualify."""
    out_rel, src_rel = np.asarray(out_rel, np.float64), np.asarray(src_rel, np.float64)
    ov, sv = np.asarray(out_voiced) > 0, np.asarray(src_voiced) > 0
    nan = float("nan")
    res = dict(sd_src=nan, sd_out=nan, sd_ratio=nan, corr=nan, rmse=nan, voiced_out=float(ov.mean()) if len(ov) else nan)
    if sv.sum() >= min_frames:
        res["sd_src"] = float(np.std(src_rel[sv]))
    if ov.sum() >= min_frames:
        res["sd_out"] = float(np.std(out_rel[ov]))
    if np.isfinite(res["sd_src"]) and np.isfinite(res["sd_out"]) and res["sd_src"] > 0:
        res["sd_ratio"] = res["sd_out"] / res["sd_src"]
    both = ov & sv
    if both.sum() >= min_frames:
        a, b = out_rel[both], src_rel[both]
        res["rmse"] = float(np.sqrt(np.mean((a - b) ** 2)))
        res["corr"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else nan
    return res


def register_error_st(median_hz_out, median_hz_voice):
    """Semitones between the output's median F0 and the target voice's own median F0 (positive = the output sits higher)."""
    if not (np.isfinite(median_hz_out) and np.isfinite(median_hz_voice)) or median_hz_out <= 0 or median_hz_voice <= 0:
        return float("nan")
    return float(12.0 * math.log2(median_hz_out / median_hz_voice))


def tilt_db(mel, first_bin=62):
    """4-8 kHz mean log-mel minus the mean of the lower bins, in dB (natural-log mel: 8.686 dB per unit); mel is (bins, frames)."""
    mel = np.asarray(mel, np.float64)
    return float(8.686 * (mel[first_bin:].mean() - mel[:first_bin].mean()))


def matched_l1(a, b):
    """Mean absolute difference of two mels after removing each one's own mean (a level offset is not a difference in content)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs((a - a.mean()) - (b - b.mean())).mean())


def add_register_shift(rows, base="orig"):
    """Adds `register_shift_st` to every row: the semitone ratio of its median F0 to that of the `base` render of the same clip and voice (None / NaN without one)."""
    ref = {(r["voice"], r["clip"]): r.get("median_hz") for r in rows if r["cond"] == base}
    for r in rows:
        m0, m1 = ref.get((r["voice"], r["clip"])), r.get("median_hz")
        r["register_shift_st"] = register_error_st(m1, m0) if m0 is not None and m1 is not None else float("nan")
    return rows


def gate_pitch(rows, cond, gates=GATES):
    """Per voice: (mean sd_ratio, mean register shift vs the unconditioned render, passed) for condition `cond`; passed = ratio >= gates['sd_ratio'] and |mean register shift| <= gates['register_st']."""
    out = {}
    for v in sorted({r["voice"] for r in rows if r["cond"] == cond}):
        rs = [r for r in rows if r["cond"] == cond and r["voice"] == v]
        ratio = float(np.nanmean([r["sd_ratio"] for r in rs])) if rs else float("nan")
        reg = float(np.nanmean([r["register_shift_st"] for r in rs])) if rs else float("nan")
        out[v] = (ratio, reg, bool(np.isfinite(ratio) and ratio >= gates["sd_ratio"] and np.isfinite(reg) and abs(reg) <= gates["register_st"]))
    return out


# ---- rendering -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def pick_clips(cache, n, min_frames, min_sd):
    """Held-out drawable clips that are long enough and expressive (F0 sd >= min_sd semitones), `n` of them spread evenly over the sorted ids."""
    ix = sorted((i for i in cache.eval_idx if cache.index[i][2] >= min_frames and cache.f0_sd[i] >= min_sd), key=lambda i: cache.ids[i])
    return [ix[int(k * len(ix) / n)] for k in range(min(n, len(ix)))]


def load_s2(model, ckpt):
    import torch

    sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(sd["model"] if isinstance(sd, dict) and "model" in sd else sd)
    return model.eval()


def main():
    import soundfile as sf
    import torch
    from hyperpyyaml import load_hyperpyyaml

    import build_s2_contours as bc
    import train_s2 as t2
    from jyutvoice.flow import contour as ct

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ctr", required=True)
    ap.add_argument("--prefix", default="s1ds")
    ap.add_argument("--voices", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    ap.add_argument("--n-clips", type=int, default=12)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--min-sd", type=float, default=4.5, help="source clips must have at least this F0 sd (semitones): expressive")
    ap.add_argument("--w", default="", help="extra contour-guidance weights, e.g. 1.5,2")
    ap.add_argument("--f0-gains", default="", help="extra conditions `s2_g<k>`: the oracle contour's f0_rel channel multiplied by k (clamped to +-12 st like the training data), e.g. 1.5,2: does a wider contour widen the output of a flat voice?")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save-wavs", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    cache = t2.S2Cache(a.cache, a.ctr, prefix=a.prefix)
    clips = pick_clips(cache, a.n_clips, a.frames, a.min_sd)
    print(f"{len(clips)} source clips (F0 sd >= {a.min_sd} st): sd {[round(cache.f0_sd[i], 1) for i in clips]}", flush=True)
    vz = np.load(a.voices, allow_pickle=True)
    voices = {str(n): (torch.from_numpy(vz["xvec"][k]).float()[None], float(vz["median_hz"][k])) for k, n in enumerate(vz["names"])}
    model, affine = t2.build_model(dev, a.pretrained)
    orig = model  # zero projection: exactly the pretrained decoder
    s2, _ = t2.build_model(dev, a.pretrained, hidden=ct.hidden_from_checkpoint(a.ckpt))  # the 1x1 projection or the conv adapter, whichever the checkpoint holds
    load_s2(s2, a.ckpt)
    cfg = load_hyperpyyaml(open(os.path.join(ROOT, "configs/onnx_infer.yaml")))
    hift = cfg["hift"].eval().to(dev)
    hift.load_state_dict(torch.load(os.path.join(a.pretrained, "hift.pt"), map_location="cpu"))
    T = a.frames
    noise_a = model.rand_noise[:, :, :T].to(dev)
    noise_b = torch.randn(1, 80, T, generator=torch.Generator().manual_seed(1)).to(dev)
    weights = [float(x) for x in a.w.split(",") if x]
    gains = [float(x) for x in a.f0_gains.split(",") if x]
    rows, spread, zero_l1, raw_spread, raw_zero, lvl_zero = [], [], [], [], [], []
    t0 = time.time()
    for ci in clips:
        mu, _, _, ctr, cid = cache.clip(ci)
        mu_t, ctr_t = torch.from_numpy(mu[:, :T])[None].to(dev), torch.from_numpy(ctr[:, :T])[None].to(dev)
        mask = torch.ones(1, 1, T, device=dev)
        src_rel, src_voiced = ctr[0, :T], ctr[1, :T]
        for vname, (xv, voice_hz) in voices.items():
            c = affine(xv.to(dev))
            conds = {"orig": (orig, None, 1.0, noise_a), "s2": (s2, ctr_t, 1.0, noise_a), "s2_zero": (s2, torch.zeros_like(ctr_t), 1.0, noise_a)}
            for w in weights:
                conds[f"s2_w{w:g}"] = (s2, ctr_t, w, noise_a)
            for g in gains:
                wide = ctr_t.clone()
                wide[:, 0] = (wide[:, 0] * g).clamp(-12.0, 12.0)
                conds[f"s2_g{g:g}"] = (s2, wide, 1.0, noise_a)
            mels = {}
            for cn, (m, cc, w, nz) in conds.items():
                mel = ct.sample(m, mu_t, mask, c, cc, nz, n_steps=a.steps, w_contour=w)
                mels[cn] = mel
                with torch.no_grad():
                    wav, _ = hift.inference(mel)
                y = wav[0].float().cpu().numpy()
                oc, st = bc.contour_channels(y, T)
                met = pitch_follow_metrics(oc[:, 0], oc[:, 1], src_rel, src_voiced)
                m_np = mel[0].float().cpu().numpy()
                rows.append(dict(cond=cn, voice=vname, clip=cid, register_st=register_error_st(st["f0_median_hz"], voice_hz), median_hz=st["f0_median_hz"], level=float(m_np.mean()), tilt_db=tilt_db(m_np), **met))
                if a.save_wavs:
                    p = os.path.join(a.out, "wavs", cn, vname, f"{cid}.wav")
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    sf.write(p, y, 24000)
            mel_b = ct.sample(orig, mu_t, mask, c, None, noise_b, n_steps=a.steps)
            mo, mz, mb = (mels["orig"][0].float().cpu().numpy(), mels["s2_zero"][0].float().cpu().numpy(), mel_b[0].float().cpu().numpy())
            spread.append(matched_l1(mo, mb)); zero_l1.append(matched_l1(mz, mo))
            raw_spread.append(float(np.abs(mo - mb).mean())); raw_zero.append(float(np.abs(mz - mo).mean())); lvl_zero.append(float(mz.mean() - mo.mean()))
        print(f"clip {cid} done, {len(rows)} renders, {time.time() - t0:.0f} s", flush=True)
    add_register_shift(rows)
    json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"))
    conds = sorted({r["cond"] for r in rows})
    print("\ncondition  voice        sd_ratio  corr   rmse(st)  register(st)  shift vs orig(st)  level   tilt(dB)")
    for cn in conds:
        for v in sorted({r["voice"] for r in rows}):
            rs = [r for r in rows if r["cond"] == cn and r["voice"] == v]
            f = lambda k: float(np.nanmean([r[k] for r in rs]))  # noqa: E731
            print(f"{cn:10s} {v:12s} {f('sd_ratio'):7.2f}  {f('corr'):5.2f}  {f('rmse'):6.2f}  {f('register_st'):+6.2f}        {f('register_shift_st'):+6.2f}        {f('level'):6.2f}  {f('tilt_db'):6.2f}")
    verdict = {}
    for cn in conds:
        if cn.startswith("s2") and cn != "s2_zero":
            g = gate_pitch(rows, cn)
            verdict[cn] = {v: dict(sd_ratio=round(x[0], 3), register_shift_st=round(x[1], 3), passed=x[2]) for v, x in g.items()}
            print(f"\n{cn}: pitch gate (sd ratio >= {GATES['sd_ratio']}, |register shift vs orig| <= {GATES['register_st']} st) per voice:", {v: x[2] for v, x in g.items()})
    base = gate_pitch(rows, "orig")
    print("orig (today) mean sd ratio:", round(float(np.mean([x[0] for x in base.values()])), 3))
    zl, sp = float(np.mean(zero_l1)), float(np.mean(spread))
    print(f"zero contour vs unconditioned decoder: level-matched mel L1 {zl:.4f}; seed-to-seed spread of the unconditioned decoder {sp:.4f} -> {'PASS' if zl <= sp else 'FAIL'}"
          f"   (raw L1 {np.mean(raw_zero):.4f} against raw spread {np.mean(raw_spread):.4f}; mean level offset {np.mean(lvl_zero):+.3f} log-mel units = {8.686 * np.mean(lvl_zero):+.1f} dB)")
    json.dump(dict(verdict=verdict, orig_sd_ratio=float(np.mean([x[0] for x in base.values()])), zero_contour_l1_matched=zl, seed_spread_l1_matched=sp, zero_contour_pass=bool(zl <= sp),
                   zero_contour_l1_raw=float(np.mean(raw_zero)), seed_spread_l1_raw=float(np.mean(raw_spread)), level_offset_db=float(8.686 * np.mean(lvl_zero))), open(os.path.join(a.out, "gates.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
