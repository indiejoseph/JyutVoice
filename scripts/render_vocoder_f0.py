"""Pitch control in the vocoder instead of the decoder (docs/intmeanflow-decoder-plan.md section 9.2): HiFT predicts its own F0 from the mel and builds its harmonic source from it, so the pitch the listener
hears can be edited after the flow decoder, which compresses the range of flat voices (section 9.1).

Takes the plans of `scripts/render_contour_e2e.py plan` (production `mu`, x-vector, durations) and renders the production teacher mel (10 steps, CFG 0.7: the `cfm10` condition) for each, then vocodes it with an edited F0:

  base       HiFT as it is (same seed for the source noise in every condition)
  vg<g>      the predicted F0's excursion around the voiced median multiplied by g:  f0' = median * (f0 / median) ** g
  vc<expr>   the excursion replaced by the contour head's sampled F0 (`ctr/<expr>/<voice>/<sid>.npy` of the plan's render directory; frames the contour calls unvoiced keep the predicted F0)
  vc<expr>m<mix>   the same, halfway (mix 0.5): st' = st_pred + mix * (st_contour - st_pred)

    python scripts/render_vocoder_f0.py --plan tmp/e2e/run2 --out tmp/e2e/vf0 --voices yue-low-2,yue-high-2 --gains 1.5,2 --contours 6 --mixes 1,0.5
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VOICED_HZ = 10.0  # HiFT's source module treats f0 above this as voiced (nsf_voiced_threshold)


def scale_excursion(f0, gain, thr=VOICED_HZ):
    """(1, T) F0 in Hz -> the excursion of the voiced frames around their median multiplied by `gain` (unvoiced frames untouched)."""
    voiced = f0 > thr
    if not bool(voiced.any()) or gain == 1.0:
        return f0.clone()
    med = f0[voiced].median()
    out = f0.clone()
    out[voiced] = med * (f0[voiced] / med) ** gain
    return out


def follow_contour(f0, ctr_f0, ctr_voiced, mix=1.0, thr=VOICED_HZ):
    """(1, T) F0 in Hz and a contour (T,) in semitones relative to the clip median plus its voiced flag -> F0 whose voiced frames follow the contour: st' = st_pred + mix * (st_contour - st_pred) where the contour
    is voiced, st_pred (the predicted F0 in semitones around its own median) elsewhere. The contour is cut or zero-padded (unvoiced) to the length of `f0`."""
    import torch

    T = f0.shape[-1]
    c = torch.zeros(T, dtype=f0.dtype)
    v = torch.zeros(T, dtype=torch.bool)
    n = min(T, len(ctr_f0))
    c[:n] = torch.as_tensor(np.asarray(ctr_f0[:n]), dtype=f0.dtype)
    v[:n] = torch.as_tensor(np.asarray(ctr_voiced[:n]) > 0.5)
    voiced = f0[0] > thr
    if not bool(voiced.any()):
        return f0.clone()
    med = f0[0][voiced].median()
    st_pred = 12.0 * torch.log2(f0[0].clamp_min(thr) / med)
    st = torch.where(v, st_pred + mix * (c - st_pred), st_pred)
    out = f0.clone()
    out[0] = torch.where(voiced, med * 2.0 ** (st / 12.0), f0[0])
    return out


def vocode_with_f0(hift, mel, f0, seed):
    """HiFT's `inference` with `f0` (1, T) given instead of predicted; the source noise is seeded so conditions differ only by F0."""
    import torch

    torch.manual_seed(seed)
    s = hift.f0_upsamp(f0[:, None]).transpose(1, 2)
    s, _, _ = hift.m_source(s)
    s = s.transpose(1, 2)
    return hift.decode(x=mel, s=s), s  # (waveform, source), the same pair as `hift.inference`


def cond_names(gains, contours, mixes):
    names = ["base"] + [f"vg{g:g}" for g in gains]
    for e in contours:
        for m in mixes:
            names.append(f"vc{e}" if m == 1.0 else f"vc{e}m{m:g}")
    return names


def main():
    import soundfile as sf
    import torch
    from hyperpyyaml import load_hyperpyyaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voices", default="yue-low-2,yue-high-2")
    ap.add_argument("--gains", default="1.5,2")
    ap.add_argument("--contours", default="6", help="expr names under <plan>/ctr/ (e.g. 6, 6xg1.5)")
    ap.add_argument("--mixes", default="1,0.5")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    from jyutvoice.utils.edge_trim import trim_pad_edges
    from jyutvoice.utils.onnx_infer import load_flow_decoder
    from jyutvoice.utils.onnx_synth import punctuation_ids

    cfg = load_hyperpyyaml(open("configs/onnx_infer.yaml"))
    teacher, affine = load_flow_decoder(cfg, "pretrained_models/flow_decoder.pt", dev)
    hift = cfg["hift"].eval().to(dev)
    hift.load_state_dict(torch.load("pretrained_models/hift.pt", map_location="cpu"))
    gains = [float(x) for x in a.gains.split(",") if x]
    contours = [x for x in a.contours.split(",") if x]
    mixes = [float(x) for x in a.mixes.split(",") if x]
    punct = punctuation_ids()
    t0, n = time.time(), 0
    log = open(os.path.join(a.out, "results.jsonl"), "a") if os.path.isdir(a.out) else None
    os.makedirs(a.out, exist_ok=True)
    log = log or open(os.path.join(a.out, "results.jsonl"), "a")
    for v in a.voices.split(","):
        for fn in sorted(f for f in os.listdir(os.path.join(a.plan, "plan")) if f.startswith(v + "_")):
            si = int(fn[len(v) + 1 : -4])
            d = np.load(os.path.join(a.plan, "plan", fn), allow_pickle=False)
            mu = torch.from_numpy(d["mu_y"]).to(dev)
            T = mu.shape[-1]
            mask = torch.ones(1, 1, T, device=dev)
            with torch.no_grad():
                c = affine(torch.from_numpy(d["spk"]).to(dev))
                mel, _ = teacher(mu=mu, mask=mask, spks=c, cond=torch.zeros_like(mu), n_timesteps=10, temperature=1.0, streaming=False)
                f0 = hift.f0_predictor(mel).float()
            seed = int(d["seed"])
            edits = {"base": f0}
            for g in gains:
                edits[f"vg{g:g}"] = scale_excursion(f0, g)
            for e in contours:
                ctr = np.load(os.path.join(a.plan, "ctr", e, v, f"{si:02d}.npy"))
                for m in mixes:
                    edits[f"vc{e}" if m == 1.0 else f"vc{e}m{m:g}"] = follow_contour(f0.cpu(), ctr[0], ctr[1], m).to(dev)
            for cn, f0e in edits.items():
                path = os.path.join(a.out, "wavs", cn, v, f"{si:02d}.wav")
                if os.path.exists(path):
                    continue
                with torch.no_grad():
                    wav, _ = vocode_with_f0(hift, mel, f0e, seed)
                wav, _ = trim_pad_edges(wav.float(), d["counts"], d["x"][0], punct)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                y = wav[0].cpu().numpy()
                sf.write(path, y, 24000)
                np.save(path[:-4] + ".f0.npy", f0e[0].cpu().numpy())
                log.write(json.dumps(dict(cond=cn, voice=v, sid=si, frames=int(T), dur=len(y) / 24000, peak=float(np.abs(y).max()))) + "\n")
                log.flush()
                n += 1
        print(f"voice {v} done, {n} renders, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
