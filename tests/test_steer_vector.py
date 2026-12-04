import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import render_contour_e2e as rc  # noqa: E402


def test_steer_vector_alpha_zero_is_identity_and_otherwise_unit_norm():
    rng = np.random.default_rng(0)
    spk = rng.normal(size=(1, 192)).astype(np.float32)
    spk /= np.linalg.norm(spk)
    d = rng.normal(size=192).astype(np.float32) * 0.2
    assert rc.steer_vector(spk, d, 0.0) is spk
    out = rc.steer_vector(spk, d, 1.5)
    assert out.shape == spk.shape and out.dtype == np.float32
    assert np.isclose(np.linalg.norm(out), 1.0, atol=1e-5)
    assert float(out[0] @ d) > float(spk[0] @ d)  # it moved along d
