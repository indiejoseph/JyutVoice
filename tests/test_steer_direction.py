import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import steer_direction as sdir  # noqa: E402


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    sd = rng.uniform(1.0, 7.0, n)
    axis = rng.normal(size=16)
    axis /= np.linalg.norm(axis)
    spk = rng.normal(size=(n, 16)) * 0.3 + 0.5 * (sd[:, None] - 4.0) / 3.0 * axis
    return spk / np.linalg.norm(spk, axis=1, keepdims=True), sd, axis


def test_group_means_direction_points_along_the_planted_axis():
    spk, sd, axis = _data()
    top, bot, lim = sdir.group_means(spk, sd, 0.2)
    d = top - bot
    assert d @ axis / np.linalg.norm(d) > 0.8
    assert lim[0] > lim[1]


def test_nan_sd_rows_are_dropped():
    spk, sd, _ = _data()
    sd[:50] = np.nan
    top, bot, _ = sdir.group_means(spk, sd, 0.2)
    assert np.isfinite(top).all() and np.isfinite(bot).all()


def test_heldout_correlation_positive_when_the_direction_carries_delivery():
    spk, sd, _ = _data(2000)
    assert sdir.heldout_corr(spk, sd, None, 0.2) > 0.5
    rng = np.random.default_rng(1)
    assert abs(sdir.heldout_corr(spk, rng.permutation(sd), None, 0.2)) < 0.2  # shuffled labels: nothing
