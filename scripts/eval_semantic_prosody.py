"""Check a ProsodyCFM checkpoint trained with `--semantic` on held-out cache rows.

    python scripts/eval_semantic_prosody.py --ckpt checkpoints_semantic/prosody_cfm_best.pt --cache ~/data_local/semantic/cache.pt --device cpu [--max-rows 300]

Prints one JSON object:
    val          flow-matching loss on the validation rows (fixed noise) with the row's own text (`real`), another row's semantics (`shuffle`), no semantics (`none`) and, with
                 control channels, the measured control (`oracle`). The model reads the text only if real < none and shuffle > real.
    heads        per head, the correlation (`r`) between its prediction and the measured prosody / LLM label over the labelled held-out units (`n` of them). A head that does not
                 beat the correlation of a context-free guess is not reading context: compare with a unit-mean baseline before believing a small r.
    calibration  (control channels only) for `--calib-rows` rows, the energy and then the pitch control of the longest speech unit is set to -d, 0 and +d (standardised units,
                 `--shift`) with the same noise and the frames of that unit are generated; `slope` is the mean change of the mean |decoder_h| over those frames per unit of shift,
                 `increasing` the share of rows where it rises with the shift, `effect` the mean |h(+d) - h(-d)| (does the output move at all). mean |decoder_h| is a crude loudness
                 proxy: a positive slope for energy and a clearly smaller effect for pitch is the pattern to expect; listen before trusting either.
These are held-out losses and correlations on 50 Hz features. They say nothing about naturalness; render paired sentences and listen.
"""
import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_prosody_cfm as tp  # noqa: E402
from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402
from jyutvoice.prosody import semantic_eval as se  # noqa: E402
from jyutvoice.prosody import semantic_rows as sr  # noqa: E402
from jyutvoice.prosody.semantic_train import SemanticStream  # noqa: E402


@torch.no_grad()
def head_scores(stream, rows, device, batch_size=16):
    preds, targets, masks = [], [], []
    for g in tp.length_batches(rows, batch_size, False, random.Random(0)):
        sb = sr.make_semantic_batch([rows[i] for i in g], stream.vocab, device)
        heads = stream.enc(sb["unit_ids"], sb["unit_mask"])["heads"]
        keep = sb["target_mask"] & sb["unit_mask"].unsqueeze(-1)
        preds.append(heads[keep.any(-1)].cpu())
        targets.append(sb["target"][keep.any(-1)].cpu())
        masks.append(keep[keep.any(-1)].cpu())
    return se.head_correlations(torch.cat(preds)[None], torch.cat(targets)[None], torch.cat(masks)[None])


def longest_speech_unit(row, min_frames):
    """(unit index, first frame, last frame + 1) of the speech unit with the most frames (pads, separators and marks excluded), or None when it has fewer than `min_frames`."""
    frames = {}
    start = 0
    for t in range(len(row["uop"])):
        u = int(row["uop"][t])
        d = int(row["dur"][t])
        lo, n = frames.get(u, (start, 0))
        frames[u] = (lo, n + d)
        start += d
    best = None
    for u, (lo, n) in frames.items():
        if sr.is_pause_unit(row["units"][u]) or n < min_frames:
            continue
        if best is None or n > best[2] - best[1]:
            best = (u, lo, lo + n)
    return best


@torch.no_grad()
def calibration_scores(model, stream, rows, device, shift, steps, seed, min_frames=6):
    shifts = [-shift, 0.0, shift]
    out = {}
    for name, channel in (("energy", 0), ("pitch", 1)):
        proxy, effect = [], []
        for row in rows:
            unit = longest_speech_unit(row, min_frames)
            if unit is None:
                continue
            u, lo, hi = unit
            b = tp.make_batch([row], device)
            gen = []
            for d in shifts:
                ctrl_shift = torch.zeros(1, len(row["units"]), 2, device=device)
                ctrl_shift[0, u, channel] = d
                sem_y, _ = stream.condition([row], b, device, mode="real", ctrl_shift=ctrl_shift)
                torch.manual_seed(seed)
                h = model(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=b["spk"], n_steps=steps, temperature=1.0, sem_y=sem_y)
                gen.append(h[0, :, lo:hi])
            proxy.append([float(h.abs().mean()) for h in gen])
            effect.append(float((gen[-1] - gen[0]).abs().mean()))
        c = se.calibration(torch.tensor(proxy).reshape(-1, len(shifts)), shifts)
        c["effect"] = float(sum(effect) / len(effect)) if effect else float("nan")
        out[name] = c
    return out


def evaluate(ckpt, cache, device="cpu", max_rows=300, calib_rows=0, steps=10, shift=1.0, seed=0):
    dev = torch.device(device)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "semantic" not in ck:
        raise SystemExit(f"{ckpt} has no semantic stream (trained without --semantic)")
    model = ProsodyCFM(**ck["model_config"]).to(dev).eval()
    model.load_state_dict(ck["ema"])
    stream = SemanticStream.from_state(ck["semantic"], dev)
    stream.enc.eval()
    rows = torch.load(cache, map_location="cpu", weights_only=False)["valid"][:max_rows]
    sr.attach_targets(rows, stream.fitted)
    modes = ["real", "shuffle", "none"] + (["oracle"] if stream.use_ctrl else [])
    res = {"n_rows": len(rows), "val": {m: tp.val_loss(model, rows, dev, sem=stream, sem_mode=m) for m in modes}, "heads": head_scores(stream, rows, dev), "calibration": None}
    if stream.use_ctrl:
        res["calibration"] = calibration_scores(model, stream, rows[:calib_rows] if calib_rows else rows[:50], dev, shift, steps, seed)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", required=True, help="a cache from scripts/build_semantic_cache.py; its validation rows are used")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-rows", type=int, default=300)
    ap.add_argument("--calib-rows", type=int, default=50)
    ap.add_argument("--steps", type=int, default=10, help="Euler steps of the calibration sampling")
    ap.add_argument("--shift", type=float, default=1.0, help="control shift in standardised units (+-)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(evaluate(a.ckpt, a.cache, a.device, a.max_rows, a.calib_rows, a.steps, a.shift, a.seed), indent=2))


if __name__ == "__main__":
    main()
