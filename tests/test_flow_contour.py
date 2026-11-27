"""jyutvoice/flow/contour.py: the zero-initialised contour projection (stage S2) leaves the estimator exactly as it was, a zero contour adds nothing even after the projection is trained, and the guided
velocity reduces to the original CFG velocity when there is no contour."""
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import distill_intmeanflow as dm  # noqa: E402
from jyutvoice.flow import contour as ct  # noqa: E402
from jyutvoice.flow.decoder import CausalConditionalDecoder  # noqa: E402

N, B, T = 8, 2, 20


def tiny_estimator():
    torch.manual_seed(0)
    return CausalConditionalDecoder(in_channels=4 * N, out_channels=N, channels=[16], dropout=0.0, attention_head_dim=8, n_blocks=1, num_mid_blocks=1, num_heads=2, act_fn="gelu").eval()


def inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    x, mu, spk, cond = (torch.randn(B, N, T, generator=g), torch.randn(B, N, T, generator=g), torch.randn(B, N, generator=g), torch.zeros(B, N, T))
    contour = torch.randn(B, 3, T, generator=g)
    contour[:, 1] = (contour[:, 1] > 0).float()
    return x, torch.ones(B, 1, T), mu, torch.rand(B, generator=g), spk, cond, contour


def test_at_initialisation_the_wrapped_estimator_is_exactly_the_original_with_or_without_a_contour():
    est = tiny_estimator()
    w = ct.ContourEstimator(est, mu_channels=N)
    x, mask, mu, t, spk, cond, contour = inputs()
    with torch.no_grad():
        ref = est(x, mask, mu, t, spk, cond)
        assert torch.equal(w(x, mask, mu, t, spk, cond), ref)
        assert torch.equal(w(x, mask, mu, t, spk, cond, contour=contour), ref)
    assert w.n_added_parameters() == 3 * N and w.proj.bias is None


def test_a_trained_projection_changes_the_output_for_a_real_contour_but_a_zero_contour_adds_exactly_nothing():
    est = tiny_estimator()
    w = ct.ContourEstimator(est, mu_channels=N)
    torch.nn.init.normal_(w.proj.weight, std=0.5)  # as if trained
    x, mask, mu, t, spk, cond, contour = inputs()
    with torch.no_grad():
        ref = est(x, mask, mu, t, spk, cond)
        assert not torch.allclose(w(x, mask, mu, t, spk, cond, contour=contour), ref, atol=1e-5)
        assert torch.equal(w(x, mask, mu, t, spk, cond, contour=torch.zeros_like(contour)), ref)


def test_the_contour_only_enters_through_mu_and_padding_frames_stay_untouched():
    est = tiny_estimator()
    w = ct.ContourEstimator(est, mu_channels=N)
    torch.nn.init.normal_(w.proj.weight, std=0.5)
    x, mask, mu, t, spk, cond, contour = inputs()
    mask[:, :, 12:] = 0.0  # padding
    with torch.no_grad():
        out = w(x, mask, mu, t, spk, cond, contour=contour)
        ref = est(x, mask, mu + w.proj(ct.scale_contour(contour)) * mask, t, spk, cond)
        assert torch.equal(out, ref)
        # a contour change inside the padding changes nothing
        c2 = contour.clone(); c2[:, :, 12:] += 5.0
        assert torch.equal(w(x, mask, mu, t, spk, cond, contour=c2), out)


def test_the_gradient_reaches_the_projection_from_the_first_step_although_it_starts_at_zero():
    est = tiny_estimator()
    w = ct.ContourEstimator(est, mu_channels=N).train()
    x, mask, mu, t, spk, cond, contour = inputs()
    loss = (w(x, mask, mu, t, spk, cond, contour=contour) ** 2).mean()
    loss.backward()
    assert w.proj.weight.grad is not None and w.proj.weight.grad.abs().sum() > 0


def test_contour_scaling_puts_the_three_channels_on_comparable_ranges():
    c = torch.tensor([[[12.0], [1.0], [20.0]]])  # +12 st, voiced, +20 dB (the clip limits)
    s = ct.scale_contour(c)
    assert torch.allclose(s.flatten(), torch.tensor([2.0, 1.0, 2.0]))


def test_guided_velocity_without_a_contour_is_the_original_cfg_velocity():
    est = tiny_estimator()
    w = ct.ContourEstimator(est, mu_channels=N)
    x, mask, mu, t, spk, cond, contour = inputs()
    tau = t[:1].expand(B)
    with torch.no_grad():
        ours = ct.guided_velocity_fn(w, mask, mu, spk, cond, None)(x, tau)
        ref = dm.teacher_velocity_fn(est, mask, mu, spk, cond)(x, tau)
    assert torch.allclose(ours, ref, atol=1e-6)


def test_contour_guidance_weights_one_zero_and_two_behave_as_documented():
    est = tiny_estimator()
    w = ct.ContourEstimator(est, mu_channels=N)
    torch.nn.init.normal_(w.proj.weight, std=0.5)
    x, mask, mu, t, spk, cond, contour = inputs()
    tau = t[:1].expand(B)
    with torch.no_grad():
        v1 = ct.guided_velocity_fn(w, mask, mu, spk, cond, contour, w_contour=1.0)(x, tau)
        v0 = ct.guided_velocity_fn(w, mask, mu, spk, cond, contour, w_contour=0.0)(x, tau)
        v2 = ct.guided_velocity_fn(w, mask, mu, spk, cond, contour, w_contour=2.0)(x, tau)
        none = ct.guided_velocity_fn(w, mask, mu, spk, cond, None)(x, tau)
        zero = ct.guided_velocity_fn(w, mask, mu, spk, cond, torch.zeros_like(contour))(x, tau)
        assert torch.allclose(v0, none, atol=1e-5)  # weight 0: the contour is ignored
        assert torch.allclose(zero, none, atol=1e-5)  # a zero contour is no contour
        assert not torch.allclose(v1, v0, atol=1e-4)
        # linear in the weight inside the conditional branch: v2 - v0 == 2 (v1 - v0)
        assert torch.allclose(v2 - v0, 2 * (v1 - v0), atol=1e-4)


def test_the_sampler_is_the_cosine_grid_euler_solver_of_the_guided_velocity_and_a_zero_projection_changes_nothing():
    import math

    est = tiny_estimator()
    w = ct.ContourEstimator(est, mu_channels=N)
    x, mask, mu, t, spk, cond, contour = inputs()
    noise = torch.randn_like(x)
    out = ct.sample(w, mu, mask, spk, None, noise, n_steps=4)
    t_span = 1 - torch.cos(torch.linspace(0, 1, 5) * 0.5 * math.pi)
    v = dm.teacher_velocity_fn(est, mask, mu, spk, torch.zeros_like(mu))
    z = noise
    with torch.no_grad():
        for k in range(4):
            z = z + (t_span[k + 1] - t_span[k]) * v(z, t_span[k].expand(B))
    assert torch.allclose(out, z, atol=1e-5)
    with_zero_proj = ct.sample(w, mu, mask, spk, contour, noise, n_steps=4)  # the projection is still zero: a contour changes nothing yet
    assert torch.allclose(with_zero_proj, out, atol=1e-5)
    torch.nn.init.normal_(w.proj.weight, std=0.5)
    assert not torch.allclose(ct.sample(w, mu, mask, spk, contour, noise, n_steps=4), out, atol=1e-4)


def test_the_conv_adapter_is_zero_at_initialisation_stays_zero_for_a_zero_contour_and_learns_through_its_hidden_layers():
    est = tiny_estimator()
    w = ct.ContourEstimator(est, mu_channels=N, hidden=6)
    x, mask, mu, t, spk, cond, contour = inputs()
    with torch.no_grad():
        ref = est(x, mask, mu, t, spk, cond)
        assert torch.equal(w(x, mask, mu, t, spk, cond, contour=contour), ref)  # the last layer starts at zero
    assert all(m.bias is None for m in w.proj.net if isinstance(m, torch.nn.Conv1d)) and w.n_added_parameters() == 3 * 6 * 5 + 6 * 6 * 5 + 6 * N
    out = w(x, mask, mu, t, spk, cond, contour=contour)
    out.sum().backward()
    assert w.proj.weight.grad is not None and w.proj.weight.grad.abs().sum() > 0  # the zero layer learns first
    torch.nn.init.normal_(w.proj.weight, std=0.5)  # as if trained
    with torch.no_grad():
        assert (w(x, mask, mu, t, spk, cond, contour=contour) - ref).abs().max() > 1e-3
        assert torch.equal(w(x, mask, mu, t, spk, cond, contour=torch.zeros_like(contour)), ref)  # no bias anywhere: a zero contour still adds exactly nothing


def test_a_frozen_backbone_keeps_its_weights_out_of_training_and_stays_in_eval_mode():
    est = CausalConditionalDecoder(in_channels=4 * N, out_channels=N, channels=[16], dropout=0.3, attention_head_dim=8, n_blocks=1, num_mid_blocks=1, num_heads=2, act_fn="gelu")
    w = ct.ContourEstimator(est, mu_channels=N, hidden=4, freeze_backbone=True)
    w.train()
    assert w.training and not w.estimator.training and not any(p.requires_grad for p in w.estimator.parameters()) and all(p.requires_grad for p in w.proj.parameters())
    x, mask, mu, t, spk, cond, contour = inputs()
    torch.nn.init.normal_(w.proj.weight, std=0.5)
    a, b = w(x, mask, mu, t, spk, cond, contour=contour), w(x, mask, mu, t, spk, cond, contour=contour)
    assert torch.equal(a, b)  # no dropout noise in the frozen backbone
    a.sum().backward()
    assert all(p.grad is None for p in w.estimator.parameters()) and w.proj.weight.grad.abs().sum() > 0
    unfrozen = ct.ContourEstimator(est, mu_channels=N)
    unfrozen.estimator.requires_grad_(True)
    unfrozen.train()
    assert unfrozen.estimator.training


def test_the_adapter_width_is_read_back_from_a_state_dict_and_a_checkpoint(tmp_path):
    assert ct.hidden_from_state(ct.ContourEstimator(tiny_estimator(), mu_channels=N).state_dict()) == 0
    m = ct.ContourEstimator(tiny_estimator(), mu_channels=N, hidden=7)
    assert ct.hidden_from_state(m.state_dict()) == 7
    torch.save(dict(model=m.state_dict(), step=3), tmp_path / "c.pt")
    torch.save(m.state_dict(), tmp_path / "d.pt")
    assert ct.hidden_from_checkpoint(str(tmp_path / "c.pt")) == 7 and ct.hidden_from_checkpoint(str(tmp_path / "d.pt")) == 7
