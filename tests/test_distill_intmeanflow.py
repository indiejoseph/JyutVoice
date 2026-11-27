"""IntMeanFlow distillation helpers (scripts/distill_intmeanflow.py): the identity-initialised time mixer keeps the teacher's behaviour, the integral-velocity target is the average velocity of the
teacher's ODE (Int-MeanFlow eq. 4-6), r == t gives the instantaneous velocity, the sampled intervals are valid, and the guidance is the teacher's (1 + w) cond - w uncond."""
import copy
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import distill_intmeanflow as dm  # noqa: E402
from jyutvoice.flow.decoder import CausalConditionalDecoder  # noqa: E402


def tiny(n=8):
    torch.manual_seed(0)
    return CausalConditionalDecoder(in_channels=4 * n, out_channels=n, channels=[16], dropout=0.0, attention_head_dim=8, n_blocks=1, num_mid_blocks=1, num_heads=2, act_fn="gelu").eval()


def test_identity_mixer_makes_the_student_equal_to_the_teacher_for_any_r():
    n, T = 8, 12
    teacher = tiny(n)
    student = copy.deepcopy(teacher).enable_meanflow()
    dm.init_mixer_identity(student)
    x, mu, c, cond = torch.randn(2, n, T), torch.randn(2, n, T), torch.randn(2, n), torch.zeros(2, n, T)
    mask, t = torch.ones(2, 1, T), torch.tensor([0.1, 0.7])
    with torch.no_grad():
        ref = teacher(x, mask, mu, t, c, cond)
        for r in (torch.tensor([0.2, 0.9]), torch.tensor([1.0, 1.0]), t):
            assert torch.allclose(student(x, mask, mu, t, c, cond, r=r), ref, atol=1e-5)


def test_mixer_is_identity_on_the_start_time_and_zero_on_the_end_time():
    st = tiny().enable_meanflow()
    dm.init_mixer_identity(st)
    w = st.time_embed_mixer.weight
    d = w.shape[0]
    assert torch.equal(w[:, :d], torch.eye(d)) and not w[:, d:].any()


def test_constant_velocity_has_that_average_velocity():
    a = torch.randn(3, 5, 4)
    z = torch.randn(3, 5, 4)
    t, r = torch.tensor([0.0, 0.2, 0.5]), torch.tensor([1.0, 0.9, 0.6])
    target, z_r = dm.integral_velocity_target(lambda zz, tau: a, z, t, r, steps=4)
    assert torch.allclose(target, a, atol=1e-6)
    assert torch.allclose(z_r, z + (r - t).view(3, 1, 1) * a, atol=1e-6)


def test_target_approximates_the_analytic_average_velocity_of_a_linear_ode():
    lam = 2.0
    z = torch.randn(4, 3, 2)
    t, r = torch.zeros(4), torch.ones(4)
    exact = z * (torch.exp(torch.tensor(-lam)) - 1.0)  # dz/dtau = -lam z over [0, 1]
    fine, _ = dm.integral_velocity_target(lambda zz, tau: -lam * zz, z, t, r, steps=256)
    coarse, _ = dm.integral_velocity_target(lambda zz, tau: -lam * zz, z, t, r, steps=4)
    one, _ = dm.integral_velocity_target(lambda zz, tau: -lam * zz, z, t, r, steps=1)
    assert (fine - exact).abs().max() < 5e-3
    assert (coarse - exact).abs().max() < (one - exact).abs().max()  # more steps, closer
    assert torch.allclose(one, -lam * z)  # one Euler step is the instantaneous velocity at t


def test_r_equal_t_gives_the_instantaneous_velocity():
    z = torch.randn(2, 3, 5)
    t = torch.tensor([0.3, 0.8])
    target, _ = dm.integral_velocity_target(lambda zz, tau: tau.view(-1, 1, 1) * zz, z, t, t.clone(), steps=4)
    assert torch.allclose(target, t.view(-1, 1, 1) * z)


def test_sampled_intervals_are_valid_and_include_the_one_step_and_instantaneous_cases():
    g = torch.Generator().manual_seed(0)
    t, r = dm.sample_times(40000, generator=g)
    assert (t >= 0).all() and (r <= 1).all() and (t <= r).all()
    assert abs(((t == 0) & (r == 1)).float().mean() - 0.3) < 0.03
    assert abs((t == r).float().mean() - 0.2) < 0.03


def test_teacher_guidance_is_one_plus_w_cond_minus_w_uncond():
    calls = []

    def fake(x, mask, mu, tau, spks, cond):  # the conditional half has mu != 0, the unconditional half has mu = 0
        calls.append(mu.abs().sum().item())
        return mu.mean(dim=1, keepdim=True).expand_as(x)

    mu = torch.ones(2, 3, 4) * 2.0
    v = dm.teacher_velocity_fn(fake, torch.ones(2, 1, 4), mu, torch.ones(2, 3), torch.zeros(2, 3, 4), cfg=0.7)
    out = v(torch.zeros(2, 3, 4), torch.zeros(2))
    assert len(calls) == 1  # one batched call
    assert torch.allclose(out, torch.full_like(out, 1.7 * 2.0))  # (1 + 0.7) * cond - 0.7 * 0


def test_native_times_for_the_full_interval_are_the_samplers_ten_cosine_steps():
    times, k = dm.native_times(torch.zeros(1), torch.ones(1), 10)
    expect = 1 - torch.cos(torch.linspace(0, 1, 11) * 0.5 * torch.pi)
    assert k == 10 and torch.allclose(times[0], expect, atol=1e-6)


def test_native_times_are_increasing_end_at_r_and_pad_with_zero_length_steps():
    g = torch.Generator().manual_seed(1)
    t, r = dm.sample_times(64, generator=g)
    times, k = dm.native_times(t, r, 10)
    assert torch.allclose(times[:, 0], t) and torch.allclose(times[:, -1], r, atol=1e-6)
    assert (times[:, 1:] >= times[:, :-1] - 1e-7).all()
    inst = r == t
    assert (times[inst] == t[inst].unsqueeze(1)).all()  # r == t: no step at all


def test_integral_target_with_native_times_equals_the_samplers_euler_solution():
    lam = 1.5
    z = torch.randn(2, 3, 4)
    t, r = torch.zeros(2), torch.ones(2)
    times, _ = dm.native_times(t, r, 10)
    _, z_r = dm.integral_velocity_target(lambda zz, tau: -lam * zz, z, t, r, times=times)
    grid = 1 - torch.cos(torch.linspace(0, 1, 11) * 0.5 * torch.pi)
    ref = z.clone()
    for a, b in zip(grid[:-1], grid[1:]):
        ref = ref + (b - a) * (-lam * ref)
    assert torch.allclose(z_r, ref, atol=1e-5)


def test_integral_target_default_still_takes_equal_steps_in_tau():
    z = torch.randn(2, 3, 4)
    t, r = torch.tensor([0.1, 0.3]), torch.tensor([0.9, 0.7])
    a, _ = dm.integral_velocity_target(lambda zz, tau: -zz, z, t, r, steps=4)
    times = t.unsqueeze(1) + (r - t).unsqueeze(1) * (torch.arange(5) / 4).unsqueeze(0)
    b, _ = dm.integral_velocity_target(lambda zz, tau: -zz, z, t, r, times=times)
    assert torch.allclose(a, b, atol=1e-6)


def test_evaluate_reports_the_4_khz_band_difference_from_mel_bin_62_and_an_overall_level_difference():
    """`hf4_*` = mel bins 62-79 (4-8 kHz, the plan's brightness gate) and `hf_*` = all bins from frame 40 on (an overall level: the first S1 runs reported it as "high band" although it sliced the
    time axis): a student that is 0.1 louder in log-mel above 4 kHz only is +0.8686 dB in hf4 and 0.8686 * 18 / 80 dB in the overall level."""
    import types

    frames = 50

    class Teacher:
        rand_noise = torch.zeros(1, 80, 60)

        def __call__(self, mu, mask, spks, cond, n_timesteps, temperature, streaming):
            return torch.zeros_like(mu), None

    def estimator(z, mask, mu, t, c, cond, streaming, r):
        u = torch.zeros_like(z)
        u[:, 62:] = 0.1
        return u

    student = types.SimpleNamespace(estimator=estimator)
    rows = [(torch.zeros(80, frames), torch.zeros(80, frames), torch.zeros(192), "id")]
    res = dm.evaluate(Teacher(), student, lambda spk: torch.zeros(1, 80), rows, frames, torch.device("cpu"), amp=False)
    for k in ("s1", "s2"):
        assert res[f"hf4_{k}_db"] == pytest.approx(0.8686, abs=1e-3)
        assert res[f"hf_{k}_db"] == pytest.approx(0.8686 * 18 / 80, abs=1e-3)
    assert res["hf4_t5_db"] == 0 and res["hf_t5_db"] == 0
