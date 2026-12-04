"""Probe for the compression of the contour in the decoder (docs/intmeanflow-decoder-plan.md section 9): does the S2 / T2 decoder follow a contour less well when `mu` comes from the acoustic
model than when it comes from real speech tokens?

Rows of a ProsodyCFM contour cache (`cache_zjgc*.pt`: real `mu` = `h` from the clip's own speech tokens, the clip's real contour `ctr`, text-side features) are decoded by T2 for the six evaluation voices
(`voices_probe.npz`, flat voices included), with the clip's REAL contour in every contour condition and the same noise, so only `mu` changes:

  real_ctr   mu = the clip's real decoder_h (what S2 was trained on; it carries the clip's own pitch)      <- what the S2 gates measured
  pred_ctr   mu = decoder_h sampled by ProsodyCFM for the clip's text and durations, speaker vector = the target voice's (the production situation)
  own_ctr    mu = the same, with the speaker vector of the clip itself (the dramatic narrator)
  real_none / pred_none   the same two `mu`, no contour: how much pitch movement `mu` alone gives

Per condition and voice (mean over rows): `f0_sd` (st, of the output), `sd_ratio` (output / real contour, the S2 gate wants 0.80-1.15), `corr` (output vs real contour on frames voiced in both), `reg` (median F0 against
`real_none` of the same clip and voice, st). If `pred_ctr` has a clearly lower sd_ratio than `real_ctr`, the compression comes from `mu` (the decoder was trained where `mu` already had the pitch).

    JV_ROOT=<code tree> python scripts/probe_s2_mu.py --cache cache_zjgc0.pt --head prosody_cfm_best.pt --t2 ckpt.pt --voices voices_probe.npz --out out_dir --rows 24 --device cuda
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.environ.get("JV_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_s2_contours as bc  # noqa: E402
import train_prosody_cfm as tp  # noqa: E402
from eval_s2_pitch import pitch_follow_metrics, register_error_st  # noqa: E402
from render_contour_e2e import load_t2  # noqa: E402

CONDS = ("real_ctr", "pred_ctr", "own_ctr", "real_none", "pred_none")


def pick_rows(rows, n, min_sd, min_frames, max_frames):
    """Rows with a contour, expressive (F0 sd >= min_sd) and of a usable length, `n` of them spread evenly (the cache order is already by split, not by length)."""
    ok = [r for r in rows if r.get("ctr") is not None and float(r.get("ctr_sd", float("nan"))) >= min_sd and min_frames <= r["h"].shape[0] <= max_frames]
    return [ok[int(k * len(ok) / n)] for k in range(min(n, len(ok)))]


@torch.no_grad()
def predicted_mu(head, b, g, temperature, seed):
    """decoder_h sampled by ProsodyCFM for the batch `b` (one row) with speaker vector `g` ((1, 192), unit); the contour half of the sample is discarded."""
    torch.manual_seed(seed)
    mu, _ = head.sample(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=g, n_steps=10, temperature=temperature, mark_y=b.get("mark_y"), dist_y=b.get("dist_y"), pause_y=b["pause_y"],
                        clause_y=b["clause_y"], expr=None, ctr_temperature=1.0)  # fmt: skip
    return mu


def summarise(rows):
    keys = ("f0_sd", "sd_ratio", "corr", "reg")
    out = {}
    for cond in CONDS:
        for v in sorted({r["voice"] for r in rows}) + ["ALL"]:
            rs = [r for r in rows if r["cond"] == cond and (v == "ALL" or r["voice"] == v)]
            if rs:
                out[f"{v}/{cond}"] = dict(n=len(rs), **{k: float(np.nanmean([r[k] for r in rs])) if any(np.isfinite(r[k]) for r in rs) else float("nan") for k in keys})
    return out


def main():
    import soundfile as sf
    from hyperpyyaml import load_hyperpyyaml

    from jyutvoice.flow import contour as ct
    from jyutvoice.models.prosody_cfm import ProsodyCFM
    from jyutvoice.utils.onnx_infer import load_flow_decoder

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--head", required=True, help="ProsodyCFM checkpoint (its decoder_h branch is the deployed one)")
    ap.add_argument("--t2", required=True)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pretrained", default=os.path.join(ROOT, "pretrained_models"))
    ap.add_argument("--split", default="valid")
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--min-sd", type=float, default=4.5)
    ap.add_argument("--min-frames", type=int, default=150)
    ap.add_argument("--max-frames", type=int, default=450)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--save-wavs", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    os.chdir(ROOT)

    ck = torch.load(a.head, map_location="cpu", weights_only=False)
    head = ProsodyCFM(**ck["model_config"])
    head.load_state_dict(ck["ema"])
    head = head.eval().to(dev)
    table = tp.class_table() if getattr(head, "use_mark", False) else None
    cache = torch.load(a.cache, map_location="cpu", weights_only=False)
    rows = pick_rows(cache[a.split], a.rows, a.min_sd, a.min_frames, a.max_frames)
    print(f"{len(rows)} rows, contour F0 sd {[round(float(r['ctr_sd']), 1) for r in rows]}", flush=True)

    vz = np.load(a.voices, allow_pickle=True)
    voices = {str(n): (torch.from_numpy(vz["xvec"][k]).float()[None].to(dev), float(vz["median_hz"][k])) for k, n in enumerate(vz["names"])}
    cfg = load_hyperpyyaml(open(os.path.join(ROOT, "configs/onnx_infer.yaml")))
    decoder, affine = load_flow_decoder(cfg, os.path.join(a.pretrained, "flow_decoder.pt"), dev, unpadded_attention=False)
    t2 = load_t2(a.t2, dev, a.pretrained)
    hift = cfg["hift"].eval().to(dev)
    hift.load_state_dict(torch.load(os.path.join(a.pretrained, "hift.pt"), map_location="cpu"))

    out_rows, t0 = [], time.time()
    for ri, row in enumerate(rows):
        b = tp.make_batch([row], dev, table, contour=True)
        T = int(b["y_lengths"][0])
        mask = torch.ones(1, 1, T, device=dev)
        noise = decoder.rand_noise[:, :, :T].to(dev)
        real_ctr = b["ctr"][:, :, :T].float()  # (1, 3, T) raw units
        src_rel, src_voiced = real_ctr[0, 0].cpu().numpy(), real_ctr[0, 1].cpu().numpy()
        mu_real = b["h"][:, :, :T].float()
        own = b["spk"]  # unit vector of the clip itself
        mu_own = predicted_mu(head, b, own, a.temperature, a.seed + ri)
        base = {}
        for vname, (xv, voice_hz) in voices.items():
            c = affine(xv)
            mu_pred = predicted_mu(head, b, torch.nn.functional.normalize(xv, dim=1), a.temperature, a.seed + ri)
            plan = dict(real_ctr=(mu_real, real_ctr), pred_ctr=(mu_pred, real_ctr), own_ctr=(mu_own, real_ctr), real_none=(mu_real, None), pred_none=(mu_pred, None))
            for cond in CONDS:
                mu, cc = plan[cond]
                with torch.no_grad():
                    mel = ct.sample(t2, mu.to(dev), mask, c, cc, noise, n_steps=10, cfg=0.7, w_contour=1.0)
                    wav, _ = hift.inference(mel)
                y = wav[0].float().cpu().numpy()
                oc, st = bc.contour_channels(y.astype(np.float64), T)
                met = pitch_follow_metrics(oc[:, 0], oc[:, 1], src_rel, src_voiced)
                if cond == "real_none":
                    base[vname] = st["f0_median_hz"]
                out_rows.append(dict(cond=cond, voice=vname, row=ri, frames=T, f0_sd=st["f0_sd_st"], median_hz=st["f0_median_hz"], sd_ratio=met["sd_ratio"], corr=met["corr"], rmse=met["rmse"]))
                if a.save_wavs:
                    p = os.path.join(a.out, "wavs", cond, vname, f"{ri:02d}.wav")
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    sf.write(p, y, 24000)
        for r in out_rows:
            if r["row"] == ri:
                r["reg"] = register_error_st(r["median_hz"], base.get(r["voice"], float("nan")))
        print(f"row {ri + 1}/{len(rows)} done, {time.time() - t0:.0f} s", flush=True)

    summary = summarise(out_rows)
    fmt = lambda x: "   n/a" if not np.isfinite(x) else f"{x:6.2f}"  # noqa: E731
    for v in sorted({r["voice"] for r in out_rows}) + ["ALL"]:
        print(f"\n== {v}")
        print(f"{'cond':10s} {'n':>3s} {'f0_sd':>6s} {'ratio':>6s} {'corr':>6s} {'reg':>6s}")
        for cond in CONDS:
            m = summary.get(f"{v}/{cond}")
            if m:
                print(f"{cond:10s} {m['n']:3d} {fmt(m['f0_sd'])} {fmt(m['sd_ratio'])} {fmt(m['corr'])} {fmt(m['reg'])}")
    json.dump(dict(summary=summary, rows=out_rows, args=vars(a)), open(os.path.join(a.out, "probe.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
