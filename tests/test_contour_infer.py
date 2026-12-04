import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from jyutvoice.flow.contour import ContourEstimator  # noqa: E402
from jyutvoice.utils.contour_infer import ContourStudentDecoder  # noqa: E402


class _Est(nn.Module):
    """A stand-in estimator: velocity = a fixed linear mix of the state, mu, the time and the interval end."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(0.3))

    def forward(self, x, mask, mu, t, spks=None, cond=None, r=None, **kw):
        return (x * self.w + mu - 0.1 * t.view(-1, 1, 1) + 0.05 * r.view(-1, 1, 1)) * mask


def _student(hidden=8):
    return ContourEstimator(_Est(), mu_channels=80, hidden=hidden, freeze_backbone=False).eval()


def test_student_decoder_matches_the_uniform_grid_sampler_of_the_render_script():
    import render_contour_e2e as rc

    torch.manual_seed(0)
    st = _student()
    for p in st.proj.parameters():
        nn.init.normal_(p, std=0.05)
    noise = torch.randn(1, 80, 300)
    mu, c = torch.randn(1, 80, 40), torch.randn(1, 80)
    mask = torch.ones(1, 1, 40)
    ctr = torch.randn(1, 3, 40)
    dec = ContourStudentDecoder(st, noise)
    for k in (1, 2):
        mel, extra = dec(mu=mu, mask=mask, spks=c, cond=torch.zeros_like(mu), n_timesteps=k, temperature=1.0, streaming=False, contour=ctr)
        want = rc.student_sample(st, mu, mask, c, ctr, noise[:, :, :40], k)
        assert extra is None and torch.allclose(mel, want, atol=1e-6)


def test_no_contour_equals_a_zero_contour_and_a_contour_changes_the_mel():
    torch.manual_seed(1)
    st = _student()
    for p in st.proj.parameters():
        nn.init.normal_(p, std=0.05)
    noise = torch.randn(1, 80, 300)
    mu, c = torch.randn(1, 80, 30), torch.randn(1, 80)
    mask = torch.ones(1, 1, 30)
    dec = ContourStudentDecoder(st, noise)
    a, _ = dec(mu=mu, mask=mask, spks=c, cond=None, n_timesteps=2)
    b, _ = dec(mu=mu, mask=mask, spks=c, cond=None, n_timesteps=2, contour=torch.zeros(1, 3, 30))
    d, _ = dec(mu=mu, mask=mask, spks=c, cond=None, n_timesteps=2, contour=torch.ones(1, 3, 30) * 2)
    assert torch.allclose(a, b, atol=1e-6)  # zero contour = no contour (the adapter has no bias)
    assert not torch.allclose(a, d, atol=1e-3)
