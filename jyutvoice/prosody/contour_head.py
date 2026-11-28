"""Helpers of the ProsodyCFM contour head (docs/intmeanflow-decoder-plan.md section 2, "ProsodyCFM extra output channels"; `ProsodyCFM(contour=True)`).

The head samples the three relative contour channels the S2 / S3 decoder takes (`jyutvoice/flow/contour.py`: f0_rel in semitones, voiced 0 / 1, energy_rel in dB) from text-side features only. This module has what
is around it and does not need the model:

  * frame features from the tokens: `pause_tokens`, `frame_pause_features` (is the frame inside a pause token, and how far through its clause is it);
  * units: `scaled_from_raw` / `raw_from_scaled` (the head works in the decoder's scaled units, `CONTOUR_SCALES`) and `contour_for_decoder`, which turns a sample into the exact input the decoder was
    trained on (flag 0 / 1, f0 zero where unvoiced, clipped to +-12 st and +-20 dB, padded frames zero; `strength` 0 = all zeros = "no contour");
  * the cache builder's row fields (`row_fields`) and `expressiveness` (the utterance's voiced F0 sd in semitones, the head's optional target);
  * the statistics the gate compares between real and sampled contours (`contour_stats`, `compare_stats`).
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from jyutvoice.flow.contour import CONTOUR_SCALES, N_CONTOUR
from jyutvoice.models.flow_duration_predictor import clause_position

MIN_VOICED = 20  # voiced frames (0.4 s) below which a clip has no usable pitch (scripts/build_s2_contours.py)
F0_CLIP_ST = 12.0
E_CLIP_DB = 20.0


# ---- features from the tokens ---------------------------------------------------------------------------------------------------------------------------------------------


def pause_tokens(ids: torch.Tensor, punct: torch.Tensor, edge: int = 3) -> torch.Tensor:
    """(T,) bool: the tokens that may take silent frames, as the datamodule's `get_pause_mask`: the punctuation ids (`punct`: (n_symbols,) bool, true for a punctuation symbol id) and the `edge` tokens at
    both ends (3 with blanks: pad, blank, ...; 1 without)."""
    ids = torch.as_tensor(ids, dtype=torch.long).view(-1)
    mask = punct.to(ids.device)[ids].clone()
    mask[:edge] = True
    mask[-edge:] = True
    return mask


def frame_pause_features(attn: torch.Tensor, pause_tok: torch.Tensor, tok_valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """attn (B, T_text, T_mel) 0/1 alignment, pause_tok (B, T_text) bool, tok_valid (B, T_text) bool (false = padding token) -> (pause_y, clause_y), both (B, 1, T_mel) float: 1 on the frames of pause tokens and
    0 elsewhere; the position inside the clause (0 at its first token, 1 at its last, `clause_position`) of the frame's token, 0 on pause frames and padding."""
    x_mask = tok_valid.float().unsqueeze(1)
    pause = (pause_tok.bool() & tok_valid.bool()).float()
    clause = clause_position(pause_tok.bool(), x_mask)
    a = attn.float()
    pause_y = torch.matmul(pause.unsqueeze(1), a)
    clause_y = torch.matmul(clause.unsqueeze(1), a)
    return pause_y.clamp(0, 1), clause_y


# ---- units --------------------------------------------------------------------------------------------------------------------------------------------------------------------


def _scales(x: torch.Tensor) -> torch.Tensor:
    return torch.tensor(CONTOUR_SCALES, dtype=x.dtype, device=x.device).view(1, N_CONTOUR, 1)


def scaled_from_raw(raw: torch.Tensor) -> torch.Tensor:
    """(B, 3, T) raw channels (st, flag, dB) -> the head's units (about [-2, 2]); the decoder's `scale_contour`."""
    return raw / _scales(raw)


def raw_from_scaled(scaled: torch.Tensor) -> torch.Tensor:
    return scaled * _scales(scaled)


def _drop_short_runs(flag: np.ndarray, min_run: int) -> np.ndarray:
    """flag (T,) bool with every run of true shorter than `min_run` set to false."""
    if min_run <= 1 or not flag.any():
        return flag
    out = flag.copy()
    d = np.diff(np.concatenate([[0], flag.astype(np.int8), [0]]))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if e - s < min_run:
            out[s:e] = False
    return out


@torch.no_grad()
def contour_for_decoder(sampled: torch.Tensor, y_mask: torch.Tensor, strength: float = 1.0, voiced_threshold: float = 0.5, min_voiced_run: int = 3) -> torch.Tensor:
    """The head's sample (B, 3, T) in scaled units -> the decoder's contour input (B, 3, T) float32 in raw units: the voiced channel thresholded at `voiced_threshold` (and runs of voiced shorter than
    `min_voiced_run` frames removed, the pitch tracker never produces them), f0 zero where unvoiced and clipped to +-12 st, energy clipped to +-20 dB, padded frames zero. `strength` scales the f0 and
    energy channels (0.5 = half the movement); 0 returns exactly zeros: the decoder's "no contour", which a model trained with contour dropout reads as its unconditioned behaviour."""
    if strength <= 0.0:
        return torch.zeros_like(sampled, dtype=torch.float32)
    raw = raw_from_scaled(sampled.float())
    m = y_mask.float()
    flags = []
    for b in range(raw.shape[0]):
        f = ((raw[b, 1] > voiced_threshold) & (m[b, 0] > 0)).cpu().numpy()
        flags.append(torch.from_numpy(_drop_short_runs(f, min_voiced_run)))
    flag = torch.stack(flags).to(raw.device).float()
    out = torch.zeros_like(raw)
    out[:, 0] = raw[:, 0].clamp(-F0_CLIP_ST, F0_CLIP_ST) * flag * strength
    out[:, 1] = flag
    out[:, 2] = raw[:, 2].clamp(-E_CLIP_DB, E_CLIP_DB) * strength
    return out * m


# ---- cache rows ---------------------------------------------------------------------------------------------------------------------------------------------------------------


def row_fields(contour_and_stats: Optional[Tuple[np.ndarray, Dict]], n_frames: int) -> Dict:
    """The fields a prosody-cache row gets with `--contours`: `ctr` (T_mel, 3) float16 in raw units [f0_rel st, voiced, energy_rel dB] on the row's own 50 Hz grid and `ctr_sd`, the voiced F0 sd in
    semitones (nan: the clip has no usable pitch). Input: `scripts/build_s2_contours.py`'s `contour_channels(audio, n_frames)` result, or None for a row without audio (`ctr` None, `ctr_sd` nan).
    Raises ValueError when the contour is not on the row's frame grid."""
    if contour_and_stats is None:
        return {"ctr": None, "ctr_sd": float("nan")}
    arr, stats = contour_and_stats
    arr = np.asarray(arr)
    if arr.shape != (n_frames, N_CONTOUR):
        raise ValueError(f"contour has shape {arr.shape}, the row has {n_frames} frames (expected ({n_frames}, {N_CONTOUR}))")
    sd = stats.get("f0_sd_st", float("nan")) if stats else float("nan")
    return {"ctr": torch.from_numpy(arr.astype(np.float16)), "ctr_sd": float(sd)}


def expressiveness(raw) -> float:
    """The utterance's voiced F0 standard deviation in semitones from a raw contour (3, T): the head's optional target. nan with fewer than `MIN_VOICED` voiced frames."""
    raw = np.asarray(raw, dtype=np.float64)
    v = raw[1] > 0.5
    if int(v.sum()) < MIN_VOICED:
        return float("nan")
    return float(raw[0][v].std())


# ---- the gate's statistics ---------------------------------------------------------------------------------------------------------------------------------------------


def contour_stats(raw, mask=None) -> Dict[str, float]:
    """Statistics of one contour (3, T) in raw units: `voiced_frac`, `f0_sd_st` (sd of f0 over the voiced frames), `f0_jitter_st` (mean |f0[t+1] - f0[t]| over consecutive voiced frames: the frame-to-frame
    roughness a pointwise sampler adds), `energy_sd_db`, `energy_range_db` (95th - 5th percentile). Pitch statistics are nan below `MIN_VOICED` voiced frames. `mask` (T,) selects the valid frames."""
    raw = np.asarray(raw, dtype=np.float64)
    if mask is not None:
        raw = raw[:, np.asarray(mask).astype(bool)]
    v = raw[1] > 0.5
    n_v = int(v.sum())
    both = v[1:] & v[:-1]
    e = raw[2]
    return {
        "voiced_frac": float(v.mean()) if v.size else float("nan"),
        "f0_sd_st": float(raw[0][v].std()) if n_v >= MIN_VOICED else float("nan"),
        "f0_jitter_st": float(np.abs(np.diff(raw[0]))[both].mean()) if n_v >= MIN_VOICED and both.any() else float("nan"),
        "energy_sd_db": float(e.std()) if e.size else float("nan"),
        "energy_range_db": float(np.percentile(e, 95) - np.percentile(e, 5)) if e.size else float("nan"),
    }


GATE = {  # key: (kind, limit): ratio = sampled / real must lie in [lo, hi]; diff = |sampled - real| <= limit; max_ratio = ratio <= limit
    "f0_sd_st": ("ratio", (0.7, 1.3)),
    "voiced_frac": ("diff", 0.10),
    "f0_jitter_st": ("max_ratio", 1.5),
    "energy_sd_db": ("ratio", (0.7, 1.3)),
    "energy_range_db": ("ratio", (0.7, 1.3)),
}


def _nanmean(xs) -> float:
    xs = np.asarray(list(xs), dtype=np.float64)
    return float(xs[np.isfinite(xs)].mean()) if np.isfinite(xs).any() else float("nan")


def compare_stats(real: Sequence[Dict[str, float]], sampled: Sequence[Dict[str, float]]) -> Dict:
    """Means (over the clips where the statistic exists) of `contour_stats` of the real and the sampled contours, their ratio and difference, and whether each statistic is inside `GATE`;
    `pass` is true when all are. Real and sampled lists need not have the same length."""
    out: Dict = {}
    ok = True
    for k, (kind, lim) in GATE.items():
        r = _nanmean(s[k] for s in real)
        s_ = _nanmean(s[k] for s in sampled)
        ratio = s_ / r if r and not math.isnan(r) and r != 0 else float("nan")
        diff = s_ - r
        if kind == "ratio":
            good = lim[0] <= ratio <= lim[1]
        elif kind == "diff":
            good = abs(diff) <= lim
        else:
            good = ratio <= lim
        good = bool(good) and not math.isnan(s_)
        ok &= good
        out[k] = {"real": r, "sampled": s_, "ratio": ratio, "diff": diff, "pass": good}
    out["pass"] = bool(ok)
    return out
