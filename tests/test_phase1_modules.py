"""Phase 1 module options (docs/phase1-coupled-delivery.md): channel LayerNorm in the ConvNeXt blocks, coupled velocity nets in FlowDurationPredictor and
ProsodyCFM. Every option is off by default, and the default modules must stay exactly what set C / set D checkpoints were trained with.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_phase1_modules.py
"""
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from jyutvoice.models.flow_duration_predictor import ConvNeXt1DBlock, FlowDurationPredictor, clause_position  # noqa: E402

# parameter names of a set C / set D duration sampler (bert_dim 0, spk_embed_dim 192): the defaults must keep exactly these
DEFAULT_DP_KEYS = {"x_proj.weight", "x_proj.bias", "spk_proj.weight", "spk_proj.bias", "time_emb.1.weight", "time_emb.1.bias", "time_emb.3.weight",
                   "time_emb.3.bias", "dur_in_proj.weight", "dur_in_proj.bias", "time_proj.weight", "time_proj.bias", "out_proj.0.weight",
                   "out_proj.0.bias", "out_proj.2.weight", "out_proj.2.bias"} | {
    f"blocks.{i}.{p}" for i in range(4) for p in ("dwconv.weight", "dwconv.bias", "norm.weight", "norm.bias", "pwconv1.weight", "pwconv1.bias",
                                                  "pwconv2.weight", "pwconv2.bias")}  # fmt: skip

PHASE1 = dict(spk_embed_dim=0, norm="channel", velocity="coupled", pause_embed=True, clause_pos=True, latent_dim=4, aux_total_weight=0.1, kl_weight=0.01)


def dp(**kw):
    torch.manual_seed(0)
    return FlowDurationPredictor(in_channels=32, filter_channels=64, bert_dim=0, cfg_dropout=0.0, infer_cfg_scale=0.0, p_dropout=0.0, **kw).eval()


def tokens(B=2, T=17, lengths=(17, 11)):
    torch.manual_seed(1)
    x = torch.randn(B, 32, T)
    x_mask = torch.zeros(B, 1, T)
    pause = torch.zeros(B, T, dtype=torch.bool)
    for b, n in enumerate(lengths):
        x_mask[b, :, :n] = 1
        pause[b, [0, 1, n // 2, n - 2, n - 1]] = True
    dur = torch.randint(1, 12, (B, 1, T)).float() * x_mask
    return x * x_mask, x_mask, pause, dur


def test_default_dp_keeps_set_d_parameters():
    m = FlowDurationPredictor(bert_dim=0)
    assert set(dict(m.named_parameters())) == DEFAULT_DP_KEYS
    assert isinstance(m.out_proj[0], torch.nn.GroupNorm)


def test_new_options_do_not_change_an_old_model_until_trained():
    """Zero-initialised additions: a default checkpoint loaded into a model with the pause / clause / latent inputs samples the same durations."""
    old, new = dp(spk_embed_dim=0), dp(spk_embed_dim=0, pause_embed=True, clause_pos=True, latent_dim=4)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and all(k.split(".")[0] in ("pause_emb", "clause_proj", "latent_proj", "post_net", "post_out", "prior_net") for k in missing)
    x, m, pause, _ = tokens()
    torch.manual_seed(5)
    a = old(x, m)
    torch.manual_seed(5)
    b = new(x, m, pause_mask=pause, clause_pos=clause_position(pause, m))
    assert torch.allclose(a, b, atol=1e-6)


def velocity_jacobian_offdiag(model):
    """|d v_i / d w_j| summed over i != j for one valid sequence: 0 for a pointwise velocity net."""
    x, m, pause, _ = tokens(B=1, T=9, lengths=(9,))
    cond = model.extract_cond(x, m, pause_mask=pause, clause_pos=clause_position(pause, m))
    w = torch.randn(1, 1, 9, requires_grad=True)
    J = torch.autograd.functional.jacobian(lambda w_: model.forward_velocity(w_, torch.tensor([0.3]), cond, m)[0, 0], w)[:, 0, 0, :]
    return float((J - torch.diag(torch.diag(J))).abs().sum())


def test_pointwise_velocity_is_independent_across_tokens():
    assert velocity_jacobian_offdiag(dp()) == 0.0


def test_coupled_velocity_mixes_tokens():
    m = dp(velocity="coupled", norm="channel")
    for p in m.out_proj[-1].parameters():  # the zero-initialised output layer would hide the coupling
        torch.nn.init.normal_(p, std=0.1)
    assert velocity_jacobian_offdiag(m) > 1e-3


def test_coupled_sampler_output_does_not_depend_on_padding():
    m = dp(**{k: v for k, v in PHASE1.items() if k not in ("aux_total_weight", "kl_weight")})
    for p in m.parameters():  # a trained-looking model, not the zero-initialised one
        if p.dim() > 0:
            torch.nn.init.normal_(p, std=0.05)
    x, mask, pause, _ = tokens(B=1, T=11, lengths=(11,))
    xp, mp = torch.cat([x, torch.zeros(1, 32, 6)], 2), torch.cat([mask, torch.zeros(1, 1, 6)], 2)
    pp = torch.cat([pause, torch.zeros(1, 6, dtype=torch.bool)], 1)
    z = torch.randn(1, 4)
    noise = torch.randn(1, 1, 17)
    with torch.no_grad():
        a = m.sample(x, mask, noise=noise[:, :, :11], pause_mask=pause, clause_pos=clause_position(pause, mask), z=z)
        b = m.sample(xp, mp, noise=noise * mp, pause_mask=pp, clause_pos=clause_position(pp, mp), z=z)
    assert torch.allclose(a, b[:, :, :11], atol=1e-4)
    assert b[:, :, 11:].abs().max() == 0


def test_clause_position():
    pause = torch.tensor([[1, 0, 0, 0, 1, 0, 0, 1, 0]], dtype=torch.bool)
    m = torch.tensor([[[1, 1, 1, 1, 1, 1, 1, 1, 0]]], dtype=torch.float)
    c = clause_position(pause, m)
    # tokens 1..3 are clause 1 (between pauses at 0 and 4), 5..6 clause 2; pause tokens and padding are 0
    assert torch.allclose(c[0], torch.tensor([0, 0, 0.5, 1, 0, 0, 1, 0, 0]), atol=1e-6)


def test_phase1_loss_has_all_terms_and_trains():
    m = dp(**PHASE1).train()
    x, mask, pause, dur = tokens()
    loss = m.compute_loss(x, mask, dur, mask.sum((1, 2)), pause_mask=pause, clause_pos=clause_position(pause, mask))
    assert torch.isfinite(loss)
    assert set(m.last_losses) == {"flow", "aux_total", "kl"}
    assert abs(float(loss) - (m.last_losses["flow"] + 0.1 * m.last_losses["aux_total"] + 0.01 * m.last_losses["kl"])) < 1e-4
    loss.backward()
    assert m.post_net[0].weight.grad is not None  # the posterior is trained through the flow loss


def test_latent_is_a_control():
    """With a trained-looking latent projection, a different z gives different durations for the same noise."""
    m = dp(spk_embed_dim=0, latent_dim=4)
    torch.nn.init.normal_(m.latent_proj.weight, std=0.5)
    torch.nn.init.normal_(m.out_proj[-1].weight, std=0.1)
    x, mask, _, _ = tokens()
    noise = torch.randn(2, 1, 17)
    a = m.sample(x, mask, noise=noise, z=torch.zeros(2, 4))
    b = m.sample(x, mask, noise=noise, z=torch.full((2, 4), 2.0))
    assert not torch.allclose(a, b)


def test_default_sample_matches_forward():
    m = dp()
    x, mask, _, _ = tokens()
    torch.manual_seed(3)
    a = m(x, mask, temperature=0.7)
    torch.manual_seed(3)
    noise = torch.randn(2, 1, 17) * 0.7 * mask
    assert torch.allclose(a, m.sample(x, mask, noise=noise), atol=1e-6)


def padded(x, extra):
    """x (B, C, T) with `extra` zero frames appended, and the matching masks."""
    B, C, T = x.shape
    xp = torch.cat([x, torch.zeros(B, C, extra)], dim=2)
    return xp, torch.ones(B, 1, T), torch.cat([torch.ones(B, 1, T), torch.zeros(B, 1, extra)], dim=2)


def test_default_block_keeps_groupnorm():
    b = ConvNeXt1DBlock(16)
    assert isinstance(b.norm, torch.nn.GroupNorm)
    assert set(dict(b.named_parameters())) == {"dwconv.weight", "dwconv.bias", "norm.weight", "norm.bias", "pwconv1.weight", "pwconv1.bias",
                                               "pwconv2.weight", "pwconv2.bias"}  # fmt: skip


def test_channel_norm_block_has_the_same_parameter_names():
    a, b = ConvNeXt1DBlock(16), ConvNeXt1DBlock(16, norm="channel")
    assert set(dict(a.named_parameters())) == set(dict(b.named_parameters()))
    b.load_state_dict(a.state_dict())  # strict


def test_channel_norm_output_does_not_depend_on_padding():
    torch.manual_seed(0)
    blk = ConvNeXt1DBlock(16, kernel_size=5, norm="channel", p_dropout=0.0).eval()
    x = torch.randn(1, 16, 20)
    xp, m, mp = padded(x, 13)
    with torch.no_grad():
        y, yp = blk(x, m), blk(xp, mp)
    assert torch.allclose(y, yp[:, :, :20], atol=1e-5)
    assert yp[:, :, 20:].abs().max() == 0


def test_groupnorm_output_does_depend_on_padding():
    """The hazard the channel norm removes (docs/duration-prosody-review.md F3)."""
    torch.manual_seed(0)
    blk = ConvNeXt1DBlock(16, kernel_size=5, p_dropout=0.0).eval()
    x = torch.randn(1, 16, 20) + 0.5
    xp, m, mp = padded(x, 13)
    with torch.no_grad():
        assert not torch.allclose(blk(x, m), blk(xp, mp)[:, :, :20], atol=1e-4)


def test_unknown_norm_is_an_error():
    with pytest.raises(ValueError):
        ConvNeXt1DBlock(16, norm="batch")


def test_phase1_sampler_exports_to_onnx(tmp_path):
    """The coupled sampler with every Phase 1 input goes through the existing wrapper and runs in ONNX Runtime at a length it was not traced at."""
    import onnxruntime as ort

    from jyutvoice.models.onnx_wrappers import FlowDurationSamplerWrapper

    m = dp(**{k: v for k, v in PHASE1.items() if k not in ("aux_total_weight", "kl_weight")})
    for p in m.parameters():
        if p.dim() > 0:
            torch.nn.init.normal_(p, std=0.05)
    wrap = FlowDurationSamplerWrapper(m, n_steps=4, max_tokens=64).eval()
    names = wrap.input_names()
    assert names == ["encoder_output", "x_mask", "spk_embed", "noise", "pause_mask", "clause_pos", "z_noise"]

    def inputs(T):
        x, mask, pause, _ = tokens(B=1, T=T, lengths=(T,))
        return (x, mask, torch.zeros(1, 192), torch.randn(1, 1, T) * 0.3, pause.float(), clause_position(pause, mask), torch.randn(1, 4))

    path = str(tmp_path / "dp.onnx")
    seq = {0: "B", 2: "T"}
    axes = {"encoder_output": seq, "x_mask": seq, "noise": seq, "pause_mask": {0: "B", 1: "T"}, "clause_pos": {0: "B", 1: "T"}, "logw": seq}
    torch.onnx.export(wrap, inputs(17), path, input_names=names, output_names=["logw"], dynamic_axes=axes, opset_version=17, dynamo=False)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    graph_inputs = {i.name for i in sess.get_inputs()}
    for T in (17, 29):
        a = inputs(T)
        with torch.no_grad():
            ref = wrap(*a)
        got = sess.run(["logw"], {k: v.numpy() for k, v in zip(names, a) if k in graph_inputs})[0]
        assert abs(got - ref.numpy()).max() < 1e-4


# ---- ProsodyCFM: light coupling (2c without attention / f0_ref / z_deliv, per the 2026-11-26 Option B scope) ----

from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402


def pcfm(**kw):
    torch.manual_seed(0)
    return ProsodyCFM(in_channels=8, text_channels=16, hidden_channels=32, n_blocks=2, spk_embed_dim=0, p_dropout=0.0, **kw).eval()


def test_default_prosody_cfm_keeps_its_parameters():
    a, b = pcfm(), pcfm(norm="group", velocity="pointwise")
    assert set(dict(a.named_parameters())) == set(dict(b.named_parameters()))
    assert not any(k.startswith("vel_") for k in dict(a.named_parameters()))
    assert isinstance(a.out_proj[0], torch.nn.GroupNorm)


def pcfm_velocity_offdiag(model, T=12):
    torch.manual_seed(2)
    mask = torch.ones(1, 1, T)
    cond = model.extract_cond(torch.randn(1, 8, T), torch.randn(1, 16, T), torch.rand(1, 1, T), torch.full((1, 1, T), 4.0), mask)
    h = torch.randn(1, 8, T)
    J = torch.autograd.functional.jacobian(lambda h_: model.forward_velocity(h_, torch.tensor([0.4]), cond, mask)[0, 0], h)[:, 0, 0, :]
    return float((J - torch.diag(torch.diag(J))).abs().sum())


def test_prosody_cfm_coupling():
    assert pcfm_velocity_offdiag(pcfm()) == 0.0
    m = pcfm(norm="channel", velocity="coupled")
    torch.nn.init.normal_(m.out_proj[-1].weight, std=0.1)
    assert pcfm_velocity_offdiag(m) > 1e-3


def test_coupled_prosody_cfm_velocity_does_not_depend_on_padding():
    m = pcfm(norm="channel", velocity="coupled")
    for p in m.parameters():
        if p.dim() > 0:
            torch.nn.init.normal_(p, std=0.05)
    torch.manual_seed(4)
    T, P = 15, 7
    args = [torch.randn(1, 8, T), torch.randn(1, 16, T), torch.rand(1, 1, T), torch.full((1, 1, T), 4.0)]
    pad = lambda v: torch.cat([v, torch.zeros(*v.shape[:2], P)], 2)  # noqa: E731
    m1, m2 = torch.ones(1, 1, T), pad(torch.ones(1, 1, T))
    h = torch.randn(1, 8, T)
    with torch.no_grad():
        a = m.forward_velocity(h, torch.tensor([0.4]), m.extract_cond(*args, m1), m1)
        b = m.forward_velocity(pad(h), torch.tensor([0.4]), m.extract_cond(*[pad(v) for v in args], m2), m2)
    assert torch.allclose(a, b[:, :, :T], atol=1e-5)


# ---- review fixes 2026-11-26 ----


def test_channel_norm_pointwise_uses_channel_norm_in_out_proj():
    from jyutvoice.models.flow_duration_predictor import ChannelNorm

    assert isinstance(dp(norm="channel").out_proj[0], ChannelNorm)
    assert isinstance(pcfm(norm="channel").out_proj[0], ChannelNorm)
    assert isinstance(dp().out_proj[0], torch.nn.GroupNorm) and isinstance(pcfm().out_proj[0], torch.nn.GroupNorm)


def test_posterior_does_not_depend_on_padding():
    m = dp(spk_embed_dim=0, latent_dim=4)
    for p in m.parameters():
        if p.dim() > 0:
            torch.nn.init.normal_(p, std=0.3)
    torch.manual_seed(7)
    logw = torch.randn(1, 1, 10)
    pause = torch.zeros(1, 10, dtype=torch.bool)
    pause[0, [0, 4, 9]] = True
    a = m.posterior(logw, pause, torch.ones(1, 1, 10))
    b = m.posterior(torch.cat([logw, torch.zeros(1, 1, 5)], 2), torch.cat([pause, torch.zeros(1, 5, dtype=torch.bool)], 1),
                    torch.cat([torch.ones(1, 1, 10), torch.zeros(1, 1, 5)], 2))  # fmt: skip
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-5)


def test_log_variances_are_clamped():
    m = dp(spk_embed_dim=0, latent_dim=4)
    torch.nn.init.constant_(m.post_out.bias, 100.0)
    torch.nn.init.constant_(m.prior_net.bias, -100.0)
    x, mask, pause, dur = tokens()
    _, q_lv = m.posterior(torch.log(dur.clamp_min(1)) * mask, pause, mask)
    _, p_lv = m.prior(x, mask)
    assert q_lv.max() <= 4.0 and p_lv.min() >= -8.0
    loss = m.train().compute_loss(x, mask, dur, mask.sum((1, 2)), pause_mask=pause)
    assert torch.isfinite(loss)


def test_aux_total_skips_rows_with_the_condition_dropped():
    """A row whose condition was dropped (CFG) cannot know the text's length: it must not take the total-length loss."""
    m = dp(spk_embed_dim=0, aux_total_weight=1.0).train()
    m.cfg_dropout = 1.0  # every row dropped
    x, mask, pause, dur = tokens()
    m.compute_loss(x, mask, dur, mask.sum((1, 2)))
    assert m.last_losses["aux_total"] == 0.0


def test_prior_latent_loss():
    m = dp(spk_embed_dim=0, latent_dim=4, kl_weight=0.01).eval()
    x, mask, pause, dur = tokens()
    torch.manual_seed(0)
    a = m.compute_loss(x, mask, dur, mask.sum((1, 2)), pause_mask=pause, latent="prior")
    assert torch.isfinite(a) and "kl" in m.last_losses
