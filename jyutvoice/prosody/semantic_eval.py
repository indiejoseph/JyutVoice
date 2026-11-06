"""Metrics for a trained semantic stream (the model and the loop that feed them are in scripts/eval_semantic_prosody.py).

`head_correlations`: do the heads predict the measured prosody and the LLM labels of held-out units? `calibration`: when a unit's control channel is turned from -d to
+d, does what is generated for that unit move, and in the right direction on average?
"""
from typing import Dict, Sequence

import numpy as np
import torch

from jyutvoice.models.semantic import HEADS


def pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    """Pearson correlation of two vectors; NaN with fewer than two points or no variance in either."""
    x, y = x.double().flatten(), y.double().flatten()
    if len(x) < 2:
        return float("nan")
    x, y = x - x.mean(), y - y.mean()
    den = float(x.norm() * y.norm())
    return float((x * y).sum() / den) if den > 0 else float("nan")


def head_correlations(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> Dict[str, Dict[str, float]]:
    """{head: {"r": correlation of prediction and target over the labelled entries, "n": how many}} from (B, U, C) tensors and the (B, U, C) bool mask."""
    out = {}
    for k, name in enumerate(HEADS):
        m = mask[..., k]
        out[name] = {"r": pearson(pred[..., k][m], target[..., k][m]) if int(m.sum()) else float("nan"), "n": int(m.sum())}
    return out


def calibration(proxy: torch.Tensor, shifts: Sequence[float]) -> Dict[str, float]:
    """`proxy` (rows, len(shifts)): a measure of the generated frames of the controlled unit at every shift. Returns the mean least-squares slope per unit of shift, the
    fraction of rows whose proxy rises strictly with the shift, and the number of rows."""
    s = torch.as_tensor(list(shifts), dtype=torch.float64)
    p = proxy.double()
    sc = s - s.mean()
    slopes = ((p - p.mean(1, keepdim=True)) * sc).sum(1) / (sc**2).sum()
    rising = (p[:, 1:] > p[:, :-1]).all(1)
    return {"slope": float(slopes.mean()) if len(p) else float("nan"), "increasing": float(rising.double().mean()) if len(p) else float("nan"), "n": int(len(p))}
