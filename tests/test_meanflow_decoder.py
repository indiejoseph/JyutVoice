"""The MeanFlow (few-step) path of the flow decoder: `CausalConditionalDecoder.enable_meanflow()` / `forward(..., r=...)` and `CausalConditionalCFM.forward(meanflow=True)`.

The default path must not change: without `r` the estimator is the instantaneous-velocity one it was, and `meanflow=False` samples exactly as before.
Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_meanflow_decoder.py`.
"""
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

pytest.importorskip("diffusers")
pytest.importorskip("conformer")
from omegaconf import DictConfig

from jyutvoice.flow.decoder import CausalConditionalDecoder
from jyutvoice.flow.flow_matching import CausalConditionalCFM


def tiny_estimator():
    torch.manual_seed(0)
    est = CausalConditionalDecoder(
        in_channels=320, out_channels=80, channels=[32], dropout=0.0, attention_head_dim=16, n_blocks=1, num_mid_blocks=2, num_heads=2, act_fn="gelu",
        static_chunk_size=50, num_decoding_left_chunks=-1,
    ).eval()  # fmt: skip
    g = torch.Generator().manual_seed(7)
    for p in est.parameters():
        if p.abs().max() == 0:
            p.data = torch.randn(p.shape, generator=g) * 0.1
    return est


def cfm(est):
    params = DictConfig({"sigma_min": 1e-6, "solver": "euler", "t_scheduler": "cosine", "training_cfg_rate": 0.2, "inference_cfg_rate": 0.7, "reg_loss_type": "l1"})
    return CausalConditionalCFM(240, params, estimator=est).eval()


def inputs(T=24):
    g = torch.Generator().manual_seed(1)
    return torch.randn(1, 80, T, generator=g), torch.ones(1, 1, T), torch.randn(1, 80, generator=g), torch.zeros(1, 80, T)


def test_r_without_mixer_is_refused():
    est = tiny_estimator()
    x, mask, spks, cond = inputs()
    with pytest.raises(ValueError, match="enable_meanflow"):
        est(x, mask, x, torch.tensor([0.0]), spks, cond, r=torch.tensor([1.0]))


def test_default_forward_ignores_the_mixer():
    est = tiny_estimator()
    x, mask, spks, cond = inputs()
    with torch.no_grad():
        before = est(x, mask, x, torch.tensor([0.3]), spks, cond)
        est.enable_meanflow()
        after = est(x, mask, x, torch.tensor([0.3]), spks, cond)  # r=None: the instantaneous-velocity estimator, the mixer is unused
    assert torch.equal(before, after)


def test_r_changes_the_output_and_depends_on_the_interval():
    est = tiny_estimator().enable_meanflow()
    torch.nn.init.normal_(est.time_embed_mixer.weight, std=0.02)
    x, mask, spks, cond = inputs()
    with torch.no_grad():
        plain = est(x, mask, x, torch.tensor([0.0]), spks, cond)
        r1 = est(x, mask, x, torch.tensor([0.0]), spks, cond, r=torch.tensor([1.0]))
        r05 = est(x, mask, x, torch.tensor([0.0]), spks, cond, r=torch.tensor([0.5]))
    assert not torch.allclose(plain, r1) and not torch.allclose(r1, r05)


def test_meanflow_sampling_shapes_and_steps():
    est = tiny_estimator().enable_meanflow()
    torch.nn.init.normal_(est.time_embed_mixer.weight, std=0.02)
    flow = cfm(est)
    x, mask, spks, cond = inputs()
    calls = []
    inner = est.forward
    est.forward = lambda *a, **k: (calls.append(1), inner(*a, **k))[1]  # count estimator calls
    for n in (1, 2, 4):
        calls.clear()
        mel, _ = flow(mu=x, mask=mask, n_timesteps=n, spks=spks, cond=cond, meanflow=True)
        assert mel.shape == x.shape and torch.isfinite(mel).all()
        assert len(calls) == n  # one call per step: no classifier-free-guidance batch of two


def test_cfm_path_unchanged_by_the_flag_default():
    est = tiny_estimator()
    flow = cfm(est)
    x, mask, spks, cond = inputs()
    a, _ = flow(mu=x, mask=mask, n_timesteps=3, spks=spks, cond=cond)
    b, _ = flow(mu=x, mask=mask, n_timesteps=3, spks=spks, cond=cond, meanflow=False)
    assert torch.equal(a, b)


def test_load_student_decoder_gives_a_meanflow_copy_and_leaves_the_teacher_alone(tmp_path):
    """The API's fast decoder: a copy of the loaded teacher decoder whose estimator holds the S1 student weights and is called with `meanflow=True`."""
    from jyutvoice.utils.onnx_infer import MeanFlowDecoder, load_student_decoder

    teacher = cfm(tiny_estimator())
    x, mask, spks, cond = inputs()
    kw = dict(mu=x, mask=mask, spks=spks, cond=cond, n_timesteps=2, temperature=1.0)
    before, _ = teacher(**kw)
    donor = tiny_estimator().enable_meanflow()
    g = torch.Generator().manual_seed(3)
    donor.time_embed_mixer.weight.data = torch.randn(donor.time_embed_mixer.weight.shape, generator=g) * 0.1
    path = tmp_path / "student_estimator.pt"
    torch.save(donor.state_dict(), path)

    student = load_student_decoder(teacher, str(path))
    assert isinstance(student, MeanFlowDecoder) and student.decoder is not teacher
    assert teacher.estimator.time_embed_mixer is None  # the teacher was not touched ...
    after, _ = teacher(**kw)
    assert torch.equal(before, after)
    want, _ = cfm(donor)(**kw, meanflow=True)  # ... and the student samples as the MeanFlow solver does with those weights
    got, _ = student(**kw)
    assert torch.allclose(got, want, atol=1e-6) and not torch.allclose(got, before, atol=1e-3)
    assert not student.decoder.training

    torch.save({"student": donor.state_dict(), "step": 5}, tmp_path / "ckpt.pt")  # a training checkpoint works too
    assert torch.allclose(load_student_decoder(teacher, str(tmp_path / "ckpt.pt"))(**kw)[0], want, atol=1e-6)
    torch.save(tiny_estimator().state_dict(), tmp_path / "no_mixer.pt")  # weights without the `r` mixer are not a student
    with pytest.raises(RuntimeError):
        load_student_decoder(teacher, str(tmp_path / "no_mixer.pt"))
