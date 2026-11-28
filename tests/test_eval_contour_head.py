"""The contour head's gate (scripts/eval_contour_head.py): sample contours on cached rows and compare their statistics with the real ones, without listening.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_eval_contour_head.py
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import eval_contour_head as ev  # noqa: E402
from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402
from test_prosody_contour_head import CTR, SMALL, randomise_zero_inits, toy_rows  # noqa: E402


def small_model(seed=0):
    torch.manual_seed(seed)
    m = ProsodyCFM(**SMALL, **CTR).eval()
    randomise_zero_inits(m)
    return m


def test_real_contours_are_raw_arrays_or_none():
    rows = toy_rows(4, absent=(1,))
    real = ev.real_contours(rows)
    assert real[1] is None and real[0].shape == (3, rows[0]["h"].shape[0])
    assert np.allclose(real[0].T, rows[0]["ctr"].float().numpy())


def test_sampled_contours_are_in_the_decoders_format_and_follow_the_seed():
    m = small_model()
    rows = toy_rows(5)
    a = ev.sampled_contours(m, rows, "cpu", steps=3, seed=1)
    b = ev.sampled_contours(m, rows, "cpu", steps=3, seed=1)
    c = ev.sampled_contours(m, rows, "cpu", steps=3, seed=2)
    assert len(a) == 5
    for x, y, r in zip(a, b, rows):
        assert x.shape == (3, r["h"].shape[0]) and np.array_equal(x, y)
        assert set(np.unique(x[1])) <= {0.0, 1.0} and np.abs(x[0]).max() <= 12 and np.abs(x[2]).max() <= 20 and (x[0][x[1] == 0] == 0).all()
    assert any(not np.array_equal(x, z) for x, z in zip(a, c))


def test_expressiveness_modes():
    m = small_model()
    rows = toy_rows(3)
    own = ev.sampled_contours(m, rows, "cpu", steps=3, seed=1, expr="own")
    none = ev.sampled_contours(m, rows, "cpu", steps=3, seed=1, expr="none")
    fixed = ev.sampled_contours(m, rows, "cpu", steps=3, seed=1, expr=4.0)
    assert any(not np.array_equal(x, y) for x, y in zip(own, none))
    assert any(not np.array_equal(x, y) for x, y in zip(none, fixed))
    with pytest.raises(ValueError):
        ev.sampled_contours(m, rows, "cpu", steps=3, expr="loud")


def test_a_model_without_the_head_cannot_be_evaluated():
    m = ProsodyCFM(**SMALL).eval()
    with pytest.raises(ValueError):
        ev.sampled_contours(m, toy_rows(2), "cpu", steps=2)


def test_evaluate_reports_the_gate_statistics_for_rows_with_a_contour():
    m = small_model()
    rows = toy_rows(6, absent=(2,))
    res = ev.evaluate(m, rows, "cpu", steps=3, seeds=2)
    assert res["n_rows"] == 5 and res["n_seeds"] == 2
    for k in ("f0_sd_st", "voiced_frac", "f0_jitter_st", "energy_sd_db", "energy_range_db"):
        assert k in res["compare"] and set(res["compare"][k]) >= {"real", "sampled", "ratio", "pass"}
    assert isinstance(res["compare"]["pass"], bool)
    assert "seed_spread_st" in res and "expr_corr" in res


def test_evaluate_ranks_a_flat_model_below_the_real_contours():
    """A sampler that returns the all-voiced flat contour fails the gate; the real contours pass against themselves."""
    rows = toy_rows(8, seed=3)
    real = ev.real_contours(rows)
    same = ev.compare_contours(real, real)
    assert same["pass"]
    flat = [np.stack([np.zeros(r.shape[1]), np.ones(r.shape[1]), np.zeros(r.shape[1])]).astype(np.float32) for r in real]
    assert not ev.compare_contours(real, flat)["pass"]


def test_seed_spread_is_zero_for_identical_samples_and_positive_otherwise():
    f0 = np.zeros((3, 40), np.float32)
    f0[1] = 1
    a = f0.copy()
    b = f0.copy()
    b[0] = 3.0
    assert ev.seed_spread([[a, a]]) == 0
    assert ev.seed_spread([[a, b]]) > 1.0


def test_expr_correlation_needs_enough_rows_and_is_one_for_a_perfect_follower():
    assert math.isnan(ev.expr_corr([1.0, 2.0], [1.0, 2.0]))
    assert ev.expr_corr([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(1.0)
    assert math.isnan(ev.expr_corr([1.0, 2.0, 3.0, float("nan")], [1.0, 2.0, 3.0, 4.0])) is False
