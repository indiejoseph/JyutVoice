"""S2 reconstruction probe (docs/intmeanflow-decoder-plan.md, S2 gates): the same-voice test that the cross-resynthesis probe (`eval_s2_pitch.py`) cannot be. Held-out REAL clips, each rendered with its OWN `mu`,
x-vector and (for the contour models) own contour, so nothing is foreign: how close is the render to the real audio?

  conditions  real_hift (the real mel through HiFT: the reference and the ceiling), teacher (the pretrained decoder, no contour), and per S2 checkpoint `<tag>` (contour on) and `<tag>_zero` (contour zeroed)
  per render  speaker similarity (CAMPPlus cosine to the clip's own x-vector), mel L1 to the real mel after level matching, mean log-mel and 4-8 kHz tilt differences to the real mel (dB), and, against the F0 of real_hift:
              correlation / rmse of the relative F0, sd ratio, register error (st)

    python scripts/eval_s2_recon.py --cache $ZR/s1/cache --ctr $ZR/s1/ctr --ckpt full=<ckpt.pt> --ckpt adapter=<ckpt.pt> --out <dir> --per-source 4"""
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
import eval_s2_pitch as ep  # noqa: E402


def reduce_rows(rows, keys):
    """{cond: {key: mean over rows (NaN-aware)}} and the number of rows per cond."""
    out = {}
    for cond in sorted({r["cond"] for r in rows}):
        rs = [r for r in rows if r["cond"] == cond]
        out[cond] = {k: float(np.nanmean([r[k] for r in rs])) if rs else float("nan") for k in keys}
        out[cond]["n"] = len(rs)
    return out


KEYS = ("sim", "mel_l1", "level_db", "tilt_db", "f0_corr", "f0_rmse", "f0_sd_ratio", "register_st")


def main():
    import soundfile as sf
    import torch
    from hyperpyyaml import load_hyperpyyaml

    import build_s2_contours as bc
    import train_s2 as t2
    from jyutvoice.flow import contour as ct
    from jyutvoice.utils.onnx_infer import extract_spk_embedding, to_16k_mono
    from jyutvoice.utils.onnx_synth import load_session

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ctr", required=True)
    ap.add_argument("--prefix", default="s1ds")
    ap.add_argument("--ckpt", action="append", required=True, help="TAG=PATH of an S2 checkpoint (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    ap.add_argument("--per-source", type=int, default=4)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--save-wavs", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    os.makedirs(a.out, exist_ok=True)
    cache = t2.S2Cache(a.cache, a.ctr, prefix=a.prefix)
    picks = t2.eval_rows(cache, a.per_source, a.frames)
    clips = [(s, i) for s, ix in picks.items() for i in ix]
    print(f"{len(clips)} held-out clips over {len(picks)} sources", flush=True)
    teacher, affine = t2.build_model(dev, a.pretrained)
    models = {"teacher": (teacher, False)}
    for spec in a.ckpt:
        tag, path = spec.split("=", 1)
        m, _ = t2.build_model(dev, a.pretrained, hidden=ct.hidden_from_checkpoint(path))
        ep.load_s2(m, path)
        models[tag] = (m, True)
    cfg = load_hyperpyyaml(open(os.path.join(ROOT, "configs/onnx_infer.yaml")))
    hift = cfg["hift"].eval().to(dev)
    hift.load_state_dict(torch.load(os.path.join(a.pretrained, "hift.pt"), map_location="cpu"))
    spk_model = load_session(os.path.join(a.pretrained, "campplus.onnx"), threads=a.threads)
    T = a.frames
    noise = teacher.rand_noise[:, :, :T]

    def vocode(mel):
        with torch.no_grad():
            wav, _ = hift.inference(mel)
        return wav[0].float().cpu().numpy()

    rows, t0 = [], time.time()
    for src, ci in clips:
        mu, mel, spk, ctr, cid = cache.clip(ci)
        mu_t, ctr_t = torch.from_numpy(mu[:, :T])[None], torch.from_numpy(ctr[:, :T])[None]
        real = torch.from_numpy(mel[:, :T])[None]
        spk_t = torch.from_numpy(np.asarray(spk, dtype=np.float32))
        xv = torch.nn.functional.normalize(spk_t[None], dim=1)[0]
        c = affine(spk_t[None])
        mask = torch.ones(1, 1, T)
        mels = {"real_hift": real}
        for name, (m, has_ctr) in models.items():
            mels[name] = ct.sample(m, mu_t, mask, c, ctr_t if has_ctr else None, noise, n_steps=a.steps)
            if has_ctr:
                mels[name + "_zero"] = ct.sample(m, mu_t, mask, c, torch.zeros_like(ctr_t), noise, n_steps=a.steps)
        ys = {n: vocode(m) for n, m in mels.items()}
        ref_oc, ref_st = bc.contour_channels(ys["real_hift"], T)
        real_np = real[0].numpy().astype(np.float64)
        for n, m in mels.items():
            y = ys[n]
            m_np = m[0].float().numpy().astype(np.float64)
            e = torch.nn.functional.normalize(extract_spk_embedding(spk_model, to_16k_mono(torch.from_numpy(y)[None], 24000)), dim=1)[0]
            oc, st = bc.contour_channels(y, T)
            met = ep.pitch_follow_metrics(oc[:, 0], oc[:, 1], ref_oc[:, 0], ref_oc[:, 1])
            rows.append(dict(cond=n, source=src, clip=cid, sim=float(e @ xv), mel_l1=ep.matched_l1(m_np, real_np), level_db=8.686 * float(m_np.mean() - real_np.mean()),
                             tilt_db=ep.tilt_db(m_np) - ep.tilt_db(real_np), f0_corr=met["corr"], f0_rmse=met["rmse"], f0_sd_ratio=met["sd_ratio"],
                             register_st=ep.register_error_st(st["f0_median_hz"], ref_st["f0_median_hz"])))
            if a.save_wavs:
                p = os.path.join(a.out, "wavs", n, f"{cid}.wav")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                sf.write(p, y, 24000)
        print(f"{src} {cid} done, {len(rows)} renders, {time.time() - t0:.0f} s", flush=True)
    json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"))
    red = reduce_rows(rows, KEYS)
    print("\ncond            n    sim  mel_l1  level_dB  tilt_dB  f0_corr  f0_rmse  sd_ratio  register_st")
    for cond, r in red.items():
        print(f"{cond:14s} {r['n']:3d}  {r['sim']:.3f}  {r['mel_l1']:.3f}  {r['level_db']:+7.2f}  {r['tilt_db']:+7.2f}  {r['f0_corr']:7.3f}  {r['f0_rmse']:7.2f}  {r['f0_sd_ratio']:8.2f}  {r['register_st']:+9.2f}")
    print("\nper source (sim, mel_l1, f0_corr):")
    for src in sorted({r["source"] for r in rows}):
        print(f"{src:22s}" + "  ".join(f"{cond}:{np.mean([r['sim'] for r in rows if r['cond'] == cond and r['source'] == src]):.3f}/{np.mean([r['mel_l1'] for r in rows if r['cond'] == cond and r['source'] == src]):.3f}"
                                    for cond in red))
    json.dump(red, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
