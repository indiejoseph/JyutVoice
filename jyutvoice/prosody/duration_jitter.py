"""Training-time duration perturbation for the frame-level prosody model (ProsodyCFM).

ProsodyCFM is trained on the alignment (MAS) of the real clip, so the durations it conditions on are always exactly consistent with its target. At inference it gets the
duration sampler's durations, which are never exactly that, and in a few contexts the rendered phone flips on a one-frame difference of its neighbours (docs/duration-prosody-review.md,
section 7.1). `jitter_row` gives the model durations that are not the ground truth: every token's duration is multiplied by a log-normal factor and rounded (at least 1 frame), and the
target features are re-sampled to the new frame grid segment by segment (token i's frames are stretched or compressed to its new length, linear interpolation in time), so the target
stays a plausible realisation of the new durations: a vowel that gets one frame less keeps its colour, it is just shorter.

A row is a cache row of scripts/build_prosody_cache.py: `x` (T_text, 192), `mu` (T_text, 80), `dur` (T_text,) frames per token, `h` (T_mel, 80) with sum(dur) == T_mel.
"""
import math
import random

import torch


def jitter_durations(dur: torch.Tensor, rng: random.Random, sigma: float = 0.3, sigma_long: float = 0.1, long_from: int = 8) -> torch.Tensor:
    """(T_text,) integer frames -> new integer frames: dur * exp(N(0, sigma)) rounded, at least 1 where dur >= 1 (a token with no frames stays without). Tokens of `long_from`
    frames or more (pauses) get the smaller `sigma_long`, a one-frame change of a pause is not the thing to learn."""
    out = dur.clone().long()
    for i, d in enumerate(dur.tolist()):
        if d <= 0:
            continue
        s = sigma if d < long_from else sigma_long
        out[i] = max(1, int(round(d * math.exp(rng.gauss(0.0, s)))))
    return out


def warp_features(h: torch.Tensor, dur: torch.Tensor, new_dur: torch.Tensor) -> torch.Tensor:
    """`h` (T_mel, C) aligned with `dur` (sum(dur) == T_mel) -> (sum(new_dur), C) aligned with `new_dur`: new frame k of token i reads the original time
    start_i + (k + 0.5) * dur_i / new_dur_i - 0.5 (linear interpolation over the whole of `h`, so a token boundary stays smooth)."""
    T = h.shape[0]
    dur, new_dur = dur.long(), new_dur.long()
    assert int(dur.sum()) == T, (int(dur.sum()), T)
    start = torch.cumsum(dur, 0) - dur
    new_start = torch.cumsum(new_dur, 0) - new_dur
    tok = torch.repeat_interleave(torch.arange(len(dur)), new_dur)
    k = torch.arange(int(new_dur.sum())) - new_start[tok]
    pos = (start[tok].float() + (k.float() + 0.5) * dur[tok].float() / new_dur[tok].float() - 0.5).clamp(0, T - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=T - 1)
    w = (pos - lo.float()).unsqueeze(1)
    hf = h.float()
    return (hf[lo] * (1 - w) + hf[hi] * w).to(h.dtype)


def jitter_row(row: dict, rng: random.Random, sigma: float = 0.3, sigma_long: float = 0.1, long_from: int = 8) -> dict:
    """A copy of the cache row with jittered `dur` and the warped `h` (the same row object when no token changed)."""
    new = jitter_durations(row["dur"], rng, sigma, sigma_long, long_from)
    if torch.equal(new, row["dur"].long()):
        return row
    out = dict(row)
    out["dur"] = new.to(row["dur"].dtype)
    out["h"] = warp_features(row["h"], row["dur"], new)
    return out
