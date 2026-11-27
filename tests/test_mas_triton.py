"""The Triton alignment search (jyutvoice/utils/monotonic_align/mas_triton.py) must give exactly the Cython path (core.pyx), padded rows and ties included."""
import numpy as np
import pytest
import torch

triton = pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

from jyutvoice.utils.monotonic_align import maximum_path  # noqa: E402
from jyutvoice.utils.monotonic_align.mas_triton import maximum_path_gpu  # noqa: E402


def cython_path(value, mask, monkeypatch):
    monkeypatch.setenv("JYUTVOICE_MAS", "cpu")
    return maximum_path(value.cpu(), mask.cpu())


def batch(seed, B, max_x, max_y, ties=False, square=False):
    g = torch.Generator().manual_seed(seed)
    t_x = torch.randint(1, max_x + 1, (B,), generator=g)
    t_y = t_x.clone() if square else torch.maximum(t_x, (t_x.float() * (1 + 2 * torch.rand(B, generator=g))).long().clamp(max=max_y))
    T_x, T_y = int(t_x.max()), int(t_y.max())
    value = torch.randint(-3, 3, (B, T_x, T_y), generator=g).float() if ties else torch.randn(B, T_x, T_y, generator=g) * 10
    mask = ((torch.arange(T_x)[None, :, None] < t_x[:, None, None]) & (torch.arange(T_y)[None, None, :] < t_y[:, None, None])).float()
    return value, mask


@pytest.mark.parametrize("seed,B,max_x,max_y,ties,square", [(0, 16, 40, 120, False, False), (1, 64, 330, 850, False, False), (2, 32, 60, 150, True, False),
                                                            (3, 8, 50, 50, False, True), (4, 5, 1, 30, False, False), (5, 128, 200, 600, True, False)])
def test_gpu_path_equals_cython(seed, B, max_x, max_y, ties, square, monkeypatch):
    value, mask = batch(seed, B, max_x, max_y, ties, square)
    ref = cython_path(value, mask, monkeypatch)
    got = maximum_path_gpu(value.cuda(), mask.cuda()).cpu()
    assert torch.equal(ref, got)
    assert torch.equal(got.sum(1)[:, : mask.shape[2]] * mask[:, 0], mask[:, 0])  # one token per valid frame


def test_dispatch_uses_the_gpu_for_cuda_tensors(monkeypatch):
    value, mask = batch(7, 4, 20, 60)
    monkeypatch.delenv("JYUTVOICE_MAS", raising=False)
    out = maximum_path(value.cuda(), mask.cuda())
    assert out.is_cuda and out.dtype == value.dtype
    assert torch.equal(out.cpu(), cython_path(value, mask, monkeypatch))
