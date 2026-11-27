"""scripts/eval_s2_recon.py: the per-condition reduction."""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import eval_s2_recon as er  # noqa: E402


def test_reduce_rows_averages_per_condition_and_ignores_nan():
    rows = [dict(cond="a", sim=0.5, mel_l1=1.0), dict(cond="a", sim=0.7, mel_l1=float("nan")), dict(cond="b", sim=0.9, mel_l1=2.0)]
    r = er.reduce_rows(rows, ("sim", "mel_l1"))
    assert r["a"]["n"] == 2 and r["b"]["n"] == 1
    assert np.isclose(r["a"]["sim"], 0.6) and np.isclose(r["a"]["mel_l1"], 1.0) and np.isclose(r["b"]["sim"], 0.9)
