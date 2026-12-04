import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import render_vocoder_f0 as rv  # noqa: E402


def _st(f0, med):
    return 12 * torch.log2(f0 / med)


def test_scale_excursion_widens_around_median_and_keeps_unvoiced():
    f0 = torch.tensor([[0.0, 100.0, 120.0, 150.0, 0.0, 100.0, 90.0]])
    out = rv.scale_excursion(f0, 2.0)
    v = f0 > 10
    assert torch.equal(out[~v], f0[~v])  # unvoiced untouched
    med = f0[v].median()
    assert torch.allclose(out[v].median(), med)  # the median stays where it was
    assert torch.allclose(_st(out[v], med), 2.0 * _st(f0[v], med), atol=1e-4)  # semitone excursions doubled
    assert torch.equal(rv.scale_excursion(f0, 1.0), f0)
    assert torch.equal(rv.scale_excursion(torch.zeros(1, 5), 2.0), torch.zeros(1, 5))  # no voiced frame: no crash


def test_follow_contour_replace_and_mix():
    f0 = torch.tensor([[0.0, 100.0, 100.0, 100.0, 100.0, 0.0]])
    ctr = np.array([0.0, 4.0, -4.0, 2.0, 0.0, 5.0])
    voiced = np.array([0, 1, 1, 1, 0, 1])  # frame 4: contour unvoiced -> keep the predicted value; frame 5: f0 unvoiced -> untouched
    full = rv.follow_contour(f0, ctr, voiced, mix=1.0)
    assert full[0, 0] == 0 and full[0, 5] == 0
    med = 100.0
    assert torch.allclose(_st(full[0, 1:4], med), torch.tensor([4.0, -4.0, 2.0]), atol=1e-4)
    assert torch.isclose(full[0, 4], torch.tensor(100.0))
    half = rv.follow_contour(f0, ctr, voiced, mix=0.5)
    assert torch.allclose(_st(half[0, 1:4], med), torch.tensor([2.0, -2.0, 1.0]), atol=1e-4)
    short = rv.follow_contour(f0, ctr[:3], voiced[:3], mix=1.0)  # a shorter contour is padded with unvoiced
    assert short.shape == f0.shape and torch.isclose(short[0, 3], torch.tensor(100.0))


def test_cond_names():
    assert rv.cond_names([1.5, 2], ["6"], [1.0, 0.5]) == ["base", "vg1.5", "vg2", "vc6", "vc6m0.5"]
