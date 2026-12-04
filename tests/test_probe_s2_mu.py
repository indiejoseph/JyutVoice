import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import probe_s2_mu as pm  # noqa: E402


def _row(t, sd):
    return dict(h=torch.zeros(t, 80), ctr=torch.zeros(t, 3), ctr_sd=sd)


def test_pick_rows_filters_and_spreads():
    rows = [_row(200, 5.0), _row(100, 6.0), _row(300, 3.0), dict(h=torch.zeros(200, 80), ctr=None, ctr_sd=9.0), _row(400, float("nan"))] + [_row(250, 5.0 + i) for i in range(10)]
    got = pm.pick_rows(rows, 4, min_sd=4.5, min_frames=150, max_frames=450)
    assert len(got) == 4
    assert all(r["ctr"] is not None and r["ctr_sd"] >= 4.5 and 150 <= r["h"].shape[0] <= 450 for r in got)
    assert [r["ctr_sd"] for r in got] == sorted(r["ctr_sd"] for r in got)  # evenly spread over the kept rows, in order
    assert len(pm.pick_rows(rows, 99, 4.5, 150, 450)) == 11  # fewer rows than asked: all of them


def test_summarise_means_per_voice_and_all():
    mk = lambda cond, v, sd, ratio: dict(cond=cond, voice=v, f0_sd=sd, sd_ratio=ratio, corr=0.8, reg=0.0)  # noqa: E731
    rows = [mk("real_ctr", "a", 4.0, 1.0), mk("real_ctr", "a", 6.0, 0.8), mk("real_ctr", "b", 2.0, 0.5), mk("pred_ctr", "a", 1.0, float("nan"))]
    s = pm.summarise(rows)
    assert s["a/real_ctr"]["n"] == 2 and np.isclose(s["a/real_ctr"]["f0_sd"], 5.0) and np.isclose(s["a/real_ctr"]["sd_ratio"], 0.9)
    assert s["ALL/real_ctr"]["n"] == 3
    assert np.isnan(s["a/pred_ctr"]["sd_ratio"])  # nothing finite -> nan, not an exception
    assert "b/pred_ctr" not in s
