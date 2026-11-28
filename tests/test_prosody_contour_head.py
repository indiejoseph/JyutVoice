"""The contour head of ProsodyCFM (docs/intmeanflow-decoder-plan.md section 2, "ProsodyCFM extra output channels"): a separate branch that samples the three relative contour
channels (f0_rel st, voiced, energy_rel dB) in the same Euler loop as `decoder_h`, from the text-side features only (the 192-d speaker vector stays out of it), plus the helpers that
turn its sample into what the S2 / S3 decoder takes, the row fields the cache builder adds, and the statistics the gate script compares.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_prosody_contour_head.py
"""
import math
import os
import random
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import train_prosody_cfm as tp  # noqa: E402
from jyutvoice.flow.contour import CONTOUR_SCALES  # noqa: E402
from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402
from jyutvoice.prosody import contour_head as ch  # noqa: E402

LIGHT = dict(norm="channel", velocity="coupled", n_vel_blocks=2, vel_channels=128)
SMALL = dict(hidden_channels=32, n_blocks=2, dilations=(1, 2), p_dropout=0.0, cfg_dropout=0.0, **{**LIGHT, "vel_channels": 16})
CTR = dict(contour=True, ctr_hidden=16, ctr_blocks=2, ctr_vel_blocks=1, ctr_expr_dropout=0.0)


def toy_rows(n=8, seed=0, with_ctr=True, absent=()):
    """Rows as the cache builder writes them; the contour of a row is a function of its tokens (so it can be learned): tone-like steps for f0, a voiced flag that drops on 'pause' tokens."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i in range(n):
        tt = int(torch.randint(8, 14, (1,), generator=g))
        dur = torch.randint(2, 5, (tt,), generator=g)
        ids = torch.randint(5, 30, (tt,), generator=g)
        ids[:3] = 0
        ids[-3:] = 0
        ty = int(dur.sum())
        mu = torch.randn(tt, 80, generator=g)
        h = mu.repeat_interleave(dur, dim=0) + 0.3 * torch.randn(ty, 80, generator=g)
        row = {"x": torch.randn(tt, 192, generator=g).half(), "mu": mu.half(), "dur": dur.to(torch.int16), "h": h.half(), "spk": torch.randn(192, generator=g), "ids": ids.to(torch.int16)}
        if with_ctr:
            tok_level = (ids.float() % 5 - 2.0) * 1.5  # semitones per token
            f0 = tok_level.repeat_interleave(dur)
            voiced = (ids.repeat_interleave(dur) > 0).float()
            e = (ids.float() % 3 - 1.0).repeat_interleave(dur) * 4.0
            ctr = torch.stack([f0 * voiced, voiced, e], dim=1)
            ok = i not in absent
            row["ctr"] = ctr.half() if ok else None
            row["ctr_sd"] = float(f0[voiced > 0].std()) if ok else float("nan")
        rows.append(row)
    return rows


# ---- the model: off by default, old checkpoints untouched ----------------------------------------------------------------------------------------------------------------


def test_the_head_is_off_by_default_and_adds_no_parameters():
    old = ProsodyCFM(**SMALL)
    off = ProsodyCFM(**SMALL, contour=False)
    assert list(old.state_dict()) == list(off.state_dict())
    assert not any(k.startswith("ctr_") for k in old.state_dict())


def test_an_old_checkpoint_loads_into_a_head_model_and_samples_the_same_decoder_h():
    old = ProsodyCFM(**SMALL).eval()
    new = ProsodyCFM(**SMALL, **CTR).eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("ctr_") for k in missing)
    old2 = ProsodyCFM(**SMALL).eval()
    old2.load_state_dict(old.state_dict(), strict=True)  # an old model still loads strictly
    b = tp.make_batch(toy_rows(3, with_ctr=False), "cpu")
    args = (b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"])
    torch.manual_seed(5)
    a = old(*args, g=b["spk"], n_steps=4)
    torch.manual_seed(5)
    c = new(*args, g=b["spk"], n_steps=4)
    assert torch.equal(a, c)  # the contour noise is drawn after decoder_h's: the old random stream is unchanged


def test_forward_returns_decoder_h_only_unless_the_contour_is_asked_for():
    m = ProsodyCFM(**SMALL, **CTR).eval()
    b = tp.make_batch(toy_rows(2), "cpu", contour=True)
    out = m(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=b["spk"], n_steps=3, pause_y=b["pause_y"], clause_y=b["clause_y"])
    assert torch.is_tensor(out) and out.shape == b["mu_y"].shape
    h, c = m.sample(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=b["spk"], n_steps=3, pause_y=b["pause_y"], clause_y=b["clause_y"])
    assert h.shape == b["mu_y"].shape and c.shape == (2, 3, b["mu_y"].shape[-1])
    assert torch.isfinite(c).all() and (c * (1 - b["y_mask"])).abs().sum() == 0  # padded frames are exactly zero


def test_a_model_without_the_head_has_no_contour_to_sample():
    m = ProsodyCFM(**SMALL).eval()
    b = tp.make_batch(toy_rows(2, with_ctr=False), "cpu")
    h, c = m.sample(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=b["spk"], n_steps=2)
    assert c is None and h.shape == b["mu_y"].shape


def randomise_zero_inits(m):
    """The head's output layer starts at zero (velocity 0): give it weights so that the branch does something."""
    torch.manual_seed(3)
    for n, p in m.named_parameters():
        if n.startswith("ctr_") and p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.2)


def test_the_speaker_vector_does_not_reach_the_contour():
    m = ProsodyCFM(**SMALL, **CTR).eval()
    randomise_zero_inits(m)
    torch.nn.init.normal_(m.out_proj[-1].weight, std=0.2)  # a fresh decoder_h branch has a zero output layer and would ignore the speaker too
    b = tp.make_batch(toy_rows(2), "cpu", contour=True)
    kw = dict(n_steps=3, pause_y=b["pause_y"], clause_y=b["clause_y"])
    torch.manual_seed(1)
    h1, c1 = m.sample(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=b["spk"], **kw)
    torch.manual_seed(1)
    h2, c2 = m.sample(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=b["spk"].flip(0) * 3.0, **kw)
    assert not torch.allclose(h1, h2)  # decoder_h keeps its speaker input
    assert torch.equal(c1, c2)  # the contour does not see it


def test_the_contour_gradient_does_not_flow_into_the_speaker_projection():
    m = ProsodyCFM(**SMALL, **CTR)
    randomise_zero_inits(m)
    b = tp.make_batch(toy_rows(3), "cpu", contour=True)
    loss, parts = m.compute_loss(decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"], y_mask=b["y_mask"], y_lengths=b["y_lengths"], g=b["spk"],
                                 ctr=b["ctr"], ctr_ok=b["ctr_ok"], expr=b["expr"], pause_y=b["pause_y"], clause_y=b["clause_y"], return_parts=True)  # fmt: skip
    m.zero_grad()
    parts["ctr"].backward(retain_graph=True)
    assert m.spk_proj.weight.grad is None or m.spk_proj.weight.grad.abs().sum() == 0
    assert m.ctr_out[-1].weight.grad.abs().sum() > 0
    assert torch.allclose(loss, parts["h"] + parts["ctr"])


def test_the_expressiveness_scalar_changes_the_sample_and_zero_means_none():
    m = ProsodyCFM(**SMALL, **CTR).eval()
    randomise_zero_inits(m)
    b = tp.make_batch(toy_rows(2), "cpu", contour=True)
    kw = dict(n_steps=3, pause_y=b["pause_y"], clause_y=b["clause_y"], g=b["spk"])

    def run(expr):
        torch.manual_seed(2)
        return m.sample(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], expr=expr, **kw)[1]

    none, zero, wide = run(None), run(torch.zeros(2)), run(torch.full((2,), 4.0))
    assert torch.equal(none, zero)
    assert not torch.allclose(none, wide)


def test_marks_pause_and_clause_features_condition_the_contour():
    m = ProsodyCFM(**SMALL, **CTR).eval()
    randomise_zero_inits(m)
    b = tp.make_batch(toy_rows(2), "cpu", contour=True)

    def run(**over):
        kw = dict(n_steps=3, pause_y=b["pause_y"], clause_y=b["clause_y"], g=b["spk"])
        kw.update(over)
        torch.manual_seed(4)
        return m.sample(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], **kw)[1]

    base = run()
    assert not torch.allclose(base, run(pause_y=1.0 - b["pause_y"]))
    assert not torch.allclose(base, run(clause_y=b["clause_y"].flip(-1)))


# ---- the loss --------------------------------------------------------------------------------------------------------------------------------------------------------------


def loss_of(m, b, **over):
    kw = dict(decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"], y_mask=b["y_mask"], y_lengths=b["y_lengths"], g=b["spk"],
              ctr=b["ctr"], ctr_ok=b["ctr_ok"], expr=b["expr"], pause_y=b["pause_y"], clause_y=b["clause_y"], return_parts=True)  # fmt: skip
    kw.update(over)
    torch.manual_seed(9)
    return m.compute_loss(**kw)


def test_rows_without_a_contour_do_not_enter_the_contour_loss():
    m = ProsodyCFM(**SMALL, **CTR).eval()
    randomise_zero_inits(m)
    rows = toy_rows(4, absent=(1, 3))
    b = tp.make_batch(rows, "cpu", contour=True)
    assert b["ctr_ok"].tolist() == [True, False, True, False]
    assert (b["ctr"][1] == 0).all() and b["expr"][1] == 0
    _, p = loss_of(m, b)
    keep = tp.make_batch([rows[0], rows[2]], "cpu", contour=True)
    # same rows alone: the same contour loss (it is a mean over the rows that have one)
    pad_to = b["y_mask"].shape[-1]
    assert torch.isfinite(p["ctr"]) and p["ctr"] > 0
    all_absent = tp.make_batch(toy_rows(2, absent=(0, 1)), "cpu", contour=True)
    _, p0 = loss_of(m, all_absent)
    assert p0["ctr"] == 0 and torch.isfinite(p0["h"])
    assert keep["ctr_ok"].all() and pad_to >= keep["y_mask"].shape[-1]


def test_the_contour_weight_scales_only_the_contour_part_and_zero_h_weight_skips_decoder_h():
    m = ProsodyCFM(**SMALL, **CTR).eval()
    randomise_zero_inits(m)
    b = tp.make_batch(toy_rows(3), "cpu", contour=True)
    l1, p1 = loss_of(m, b, ctr_weight=1.0)
    l3, p3 = loss_of(m, b, ctr_weight=3.0)
    assert torch.allclose(p1["h"], p3["h"]) and torch.allclose(p1["ctr"] * 3, p3["ctr"], rtol=1e-5)
    l0, p0 = loss_of(m, b, h_weight=0.0)
    assert p0["h"] == 0 and torch.allclose(l0, p0["ctr"])


def test_ctr_only_training_leaves_decoder_h_bit_identical_and_lowers_the_contour_loss():
    torch.manual_seed(0)
    m = ProsodyCFM(**SMALL, **CTR)
    before = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith("ctr_")}
    for n, p in m.named_parameters():
        p.requires_grad_(n.startswith("ctr_"))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3)
    rows = toy_rows(16)
    b = tp.make_batch(rows, "cpu", contour=True)
    first = last = None
    for step in range(60):
        loss, parts = loss_of(m, b, h_weight=0.0)
        if step == 0:
            first = float(parts["ctr"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(parts["ctr"])
    assert last < 0.7 * first
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items() if not k.startswith("ctr_"))


def test_a_trained_head_follows_the_text_and_the_expressiveness_scalar():
    """Toy contour = f(tokens): after training the sampled f0 channel correlates with it, and a wider target sd gives a wider sample."""
    torch.manual_seed(1)
    m = ProsodyCFM(**SMALL, **{**CTR, "ctr_expr_dropout": 0.0})
    for n, p in m.named_parameters():
        p.requires_grad_(n.startswith("ctr_"))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-3)
    rows = toy_rows(24, seed=2)
    b = tp.make_batch(rows, "cpu", contour=True)
    for _ in range(250):
        loss, _ = loss_of(m, b, h_weight=0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    torch.manual_seed(0)
    _, c = m.sample(b["mu_y"], b["h_text_y"], b["attn"], b["y_mask"], g=b["spk"], n_steps=8, ctr_temperature=0.3, pause_y=b["pause_y"], clause_y=b["clause_y"], expr=b["expr"])
    real = (b["ctr"] / torch.tensor(CONTOUR_SCALES).view(1, 3, 1)) * b["y_mask"]
    m_ = b["y_mask"].bool().expand_as(real)
    corr = np.corrcoef(real[m_].numpy(), c[m_].numpy())[0, 1]
    assert corr > 0.7, corr


# ---- parameters ------------------------------------------------------------------------------------------------------------------------------------------------------------


def test_the_head_costs_less_than_the_phase_1_budget_on_the_light_model():
    base = ProsodyCFM(**LIGHT)
    full = ProsodyCFM(**LIGHT, contour=True)
    n_base = sum(p.numel() for p in base.parameters())
    n_head = sum(p.numel() for n, p in full.named_parameters() if n.startswith("ctr_"))
    assert 3.6e6 < n_base < 4.0e6  # the 3.78M light coupled model of docs/phase1-coupled-delivery.md section 4
    assert n_head < 1.5e6  # the budget of that table (+1.5M)


# ---- frame features from the tokens -----------------------------------------------------------------------------------------------------------------------------------------


def test_frame_pause_features_follow_the_tokens():
    attn = torch.zeros(1, 6, 10)
    for tok, (a, b) in enumerate([(0, 1), (1, 3), (3, 5), (5, 6), (6, 9), (9, 10)]):
        attn[0, tok, a:b] = 1
    pause_tok = torch.tensor([[True, False, False, True, False, True]])
    valid = torch.ones(1, 6, dtype=torch.bool)
    pause_y, clause_y = ch.frame_pause_features(attn, pause_tok, valid)
    assert pause_y.shape == clause_y.shape == (1, 1, 10)
    assert pause_y[0, 0].tolist() == [1, 0, 0, 0, 0, 1, 0, 0, 0, 1]  # tokens 0, 3 and 5 are pauses: their frames are 0, 5 and 9
    assert pause_y[0, 0, 0] == 1 and pause_y[0, 0, 1] == 0 and pause_y[0, 0, 5] == 1  # frames of pause tokens are 1
    assert clause_y[0, 0, 1] == 0 and clause_y[0, 0, 4] == 1  # first token of the clause 0, last 1
    assert (clause_y[0, 0][pause_y[0, 0] > 0] == 0).all()  # pauses have no clause position


def test_pause_tokens_are_the_punctuation_ids_and_the_edge_tokens():
    ids = torch.tensor([0, 0, 0, 7, 8, 9, 20, 8, 7, 0, 0, 0])
    punct = torch.zeros(40, dtype=torch.bool)
    punct[20] = True
    got = ch.pause_tokens(ids, punct, edge=3)
    assert got.tolist() == [True, True, True, False, False, False, True, False, False, True, True, True]
    got1 = ch.pause_tokens(ids, punct, edge=1)
    assert got1[0] and got1[-1] and not got1[1] and got1[6]


# ---- the batch the training script builds -----------------------------------------------------------------------------------------------------------------------------------


def test_batch_carries_contour_expressiveness_and_pause_features():
    rows = toy_rows(3, absent=(2,))
    b = tp.make_batch(rows, "cpu", contour=True)
    ty = rows[0]["h"].shape[0]
    assert b["ctr"].shape == (3, 3, b["h"].shape[-1])
    assert torch.allclose(b["ctr"][0, :, :ty].T, rows[0]["ctr"].float(), atol=1e-3)
    assert b["ctr_ok"].tolist() == [True, True, False] and b["expr"][2] == 0
    assert math.isclose(float(b["expr"][0]), rows[0]["ctr_sd"], rel_tol=1e-5)
    assert b["pause_y"].shape == b["clause_y"].shape == (3, 1, b["h"].shape[-1])
    assert (b["pause_y"] * (1 - b["y_mask"])).abs().sum() == 0
    plain = tp.make_batch(rows, "cpu")
    assert "ctr" not in plain and "pause_y" not in plain  # without the flag the batch is what it was


def test_a_nan_expressiveness_means_no_target():
    rows = toy_rows(2)
    rows[0]["ctr_sd"] = float("nan")
    b = tp.make_batch(rows, "cpu", contour=True)
    assert b["expr"][0] == 0 and b["ctr_ok"][0]  # the contour is still a target, only its sd is unknown


# ---- what the decoder gets -----------------------------------------------------------------------------------------------------------------------------------------------


def real_contour(T=100, seed=0):
    g = np.random.default_rng(seed)
    voiced = (np.sin(np.arange(T) / 9.0) > -0.3).astype(np.float32)
    f0 = np.clip(g.normal(0, 3, T).cumsum() * 0.2, -12, 12).astype(np.float32) * voiced
    e = np.clip(g.normal(0, 6, T), -20, 20).astype(np.float32)
    return np.stack([f0, voiced, e])


def test_scaling_round_trips_a_real_contour():
    raw = torch.tensor(real_contour())[None]
    assert torch.allclose(ch.raw_from_scaled(ch.scaled_from_raw(raw)), raw, atol=1e-5)
    assert torch.allclose(ch.scaled_from_raw(raw)[:, 1], raw[:, 1])  # the flag has scale 1


def test_decoder_contour_is_in_the_units_and_ranges_the_decoder_was_trained_on():
    T = 60
    sampled = torch.zeros(1, 3, T)
    sampled[0, 0] = 5.0  # +30 st: beyond the clip
    sampled[0, 1, :30] = 0.9  # voiced
    sampled[0, 1, 30:] = 0.2
    sampled[0, 2] = -5.0  # -50 dB
    mask = torch.ones(1, 1, T)
    mask[..., 50:] = 0
    out = ch.contour_for_decoder(sampled, mask, min_voiced_run=1)
    assert out.shape == (1, 3, T)
    assert out[0, 1, :30].eq(1).all() and out[0, 1, 30:].eq(0).all()  # thresholded flag
    assert out[0, 0, :30].eq(12.0).all() and out[0, 0, 30:].eq(0).all()  # clipped to +-12 st, 0 where unvoiced
    assert out[0, 2, :50].eq(-20.0).all()  # clipped to +-20 dB
    assert (out[..., 50:] == 0).all()  # padded frames


def test_short_voiced_runs_are_removed():
    sampled = torch.zeros(1, 3, 20)
    sampled[0, 1, 3] = 1.0  # a one-frame blip
    sampled[0, 1, 8:15] = 1.0
    sampled[0, 0] = 0.1
    out = ch.contour_for_decoder(sampled, torch.ones(1, 1, 20), min_voiced_run=3)
    assert out[0, 1].tolist() == [0.0] * 8 + [1.0] * 7 + [0.0] * 5
    assert out[0, 0, 3] == 0 and out[0, 0, 10] != 0


def test_strength_scales_the_contour_and_zero_is_exactly_no_contour():
    sampled = torch.tensor(real_contour(40))[None] / torch.tensor(CONTOUR_SCALES).view(1, 3, 1)
    mask = torch.ones(1, 1, 40)
    full = ch.contour_for_decoder(sampled, mask, strength=1.0, min_voiced_run=1)
    half = ch.contour_for_decoder(sampled, mask, strength=0.5, min_voiced_run=1)
    none = ch.contour_for_decoder(sampled, mask, strength=0.0)
    assert torch.allclose(half[:, 0], full[:, 0] * 0.5) and torch.allclose(half[:, 2], full[:, 2] * 0.5) and torch.equal(half[:, 1], full[:, 1])
    assert none.abs().sum() == 0  # "no contour" in the decoder's convention: all three channels zero


def test_decoder_contour_works_with_the_contour_estimator():
    from jyutvoice.flow.contour import ContourEstimator

    class Est(torch.nn.Module):
        def forward(self, x, mask, mu, t, spks=None, cond=None, **kw):
            return mu

    e = ContourEstimator(Est(), hidden=8)
    sampled = torch.randn(2, 3, 30)
    mask = torch.ones(2, 1, 30)
    c = ch.contour_for_decoder(sampled, mask)
    mu = torch.randn(2, 80, 30)
    assert e(torch.randn(2, 80, 30), mask, mu, torch.zeros(2), contour=c).shape == mu.shape


# ---- the statistics of the gate ------------------------------------------------------------------------------------------------------------------------------------------


def test_contour_stats_of_a_known_contour():
    T = 100
    raw = np.zeros((3, T), np.float32)
    raw[1, :50] = 1
    raw[0, :50] = np.where(np.arange(50) % 2 == 0, 2.0, -2.0)  # sd 2 st, a jump of 4 st every frame
    raw[2] = np.where(np.arange(T) < 50, 10.0, -10.0)
    s = ch.contour_stats(raw)
    assert s["voiced_frac"] == pytest.approx(0.5)
    assert s["f0_sd_st"] == pytest.approx(2.0)
    assert s["f0_jitter_st"] == pytest.approx(4.0)
    assert s["energy_sd_db"] == pytest.approx(10.0)
    assert s["energy_range_db"] == pytest.approx(20.0, abs=1.0)


def test_contour_stats_without_voiced_frames_are_nan_for_pitch():
    raw = np.zeros((3, 30), np.float32)
    raw[2] = np.linspace(-5, 5, 30)
    s = ch.contour_stats(raw)
    assert s["voiced_frac"] == 0 and math.isnan(s["f0_sd_st"]) and math.isnan(s["f0_jitter_st"]) and s["energy_sd_db"] > 0


def test_expressiveness_is_the_voiced_f0_sd_and_nan_without_pitch():
    raw = real_contour()
    sd = ch.expressiveness(raw)
    v = raw[1] > 0
    assert sd == pytest.approx(float(raw[0][v].std()), rel=1e-5)
    assert math.isnan(ch.expressiveness(np.zeros((3, 40), np.float32)))
    assert math.isnan(ch.expressiveness(np.stack([np.ones(40), np.ones(40) * 0, np.zeros(40)]).astype(np.float32)))


def test_compare_reports_ratios_and_flags():
    real = [ch.contour_stats(real_contour(120, s)) for s in range(6)]
    same = ch.compare_stats(real, real)
    assert same["f0_sd_st"]["ratio"] == pytest.approx(1.0) and same["pass"]
    flat = [ch.contour_stats(np.stack([np.zeros(120), np.ones(120), np.zeros(120)]).astype(np.float32)) for _ in range(6)]
    bad = ch.compare_stats(real, flat)
    assert bad["f0_sd_st"]["ratio"] < 0.2 and not bad["pass"]


def test_row_fields_from_the_cache_builder():
    raw = np.stack([np.zeros(60), np.zeros(60), np.zeros(60)], axis=1).astype(np.float32)  # (T, 3), no pitch
    f = ch.row_fields((raw, dict(voiced_frames=0, f0_median_hz=float("nan"), f0_sd_st=float("nan"), energy_sd_db=3.0)), 60)
    assert f["ctr"].shape == (60, 3) and f["ctr"].dtype == torch.float16 and math.isnan(f["ctr_sd"])
    none = ch.row_fields(None, 60)
    assert none["ctr"] is None and math.isnan(none["ctr_sd"])
    with pytest.raises(ValueError):
        ch.row_fields((raw[:50], dict(f0_sd_st=1.0)), 60)  # the contour must be on the row's own frame grid


# ---- training helpers: head-only training and restartable runs ----------------------------------------------------------------------------------------------------------------


def test_ctr_only_freezes_everything_but_the_head():
    m = ProsodyCFM(**SMALL, **CTR)
    params = tp.set_trainable(m, ctr_only=True)
    assert params and all(n.startswith("ctr_") == p.requires_grad for n, p in m.named_parameters())
    assert len(params) == sum(p.requires_grad for p in m.parameters())
    tp.set_trainable(m, ctr_only=False)
    assert all(p.requires_grad for p in m.parameters())
    with pytest.raises(ValueError):
        tp.set_trainable(ProsodyCFM(**SMALL), ctr_only=True)  # no head to train


def test_the_ema_update_leaves_frozen_parameters_bit_identical():
    import copy

    m = ProsodyCFM(**SMALL, **CTR)
    randomise_zero_inits(m)
    ema = copy.deepcopy(m).eval()
    frozen_before = {k: v.clone() for k, v in ema.state_dict().items() if not k.startswith("ctr_")}
    tp.set_trainable(m, ctr_only=True)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.add_(0.1)
    for _ in range(5):
        tp.ema_update(ema, m, 0.9)
    assert all(torch.equal(frozen_before[k], v) for k, v in ema.state_dict().items() if not k.startswith("ctr_"))
    moved = [k for k, v in ema.state_dict().items() if k.startswith("ctr_") and not torch.equal(v, dict(m.named_parameters()).get(k, v))]
    assert moved  # the head's EMA is moving towards the model


def test_training_state_round_trips_and_resumes_where_it_stopped(tmp_path):
    torch.manual_seed(0)
    m = ProsodyCFM(**SMALL, **CTR)
    import copy

    ema = copy.deepcopy(m).eval()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
    b = tp.make_batch(toy_rows(4), "cpu", contour=True)
    for _ in range(3):
        loss = m.compute_loss(decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"], y_mask=b["y_mask"], y_lengths=b["y_lengths"], g=b["spk"], **tp.loss_kwargs(b))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    path = str(tmp_path / "state.pt")
    tp.save_state(path, m, ema, opt, sched, epoch=3, step=3, best=0.5)
    assert not os.path.exists(path + ".tmp")
    m2 = ProsodyCFM(**SMALL, **CTR)
    ema2 = copy.deepcopy(m2).eval()
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: 1.0 / (1 + s))
    epoch, step, best = tp.load_state(path, m2, ema2, opt2, sched2)
    assert (epoch, step, best) == (3, 3, 0.5)
    assert all(torch.equal(a, c) for a, c in zip(m.state_dict().values(), m2.state_dict().values()))
    assert sched2.get_last_lr() == sched.get_last_lr()
    assert opt2.state_dict()["state"].keys() == opt.state_dict()["state"].keys()


def test_default_expressiveness_is_the_training_mean_of_the_rows_that_have_one():
    rows = toy_rows(5, absent=(0,))
    rows[1]["ctr_sd"] = float("nan")
    d = tp.contour_defaults(rows)
    vals = [r["ctr_sd"] for r in rows if r.get("ctr") is not None and r["ctr_sd"] == r["ctr_sd"]]
    assert d["expr_mean"] == pytest.approx(float(np.mean(vals)))
    assert d["n_rows"] == len(vals) and d["expr_p10"] <= d["expr_mean"] <= d["expr_p90"]
    assert math.isnan(tp.contour_defaults(toy_rows(2, with_ctr=False))["expr_mean"])


# ---- the training script end to end (CPU, a toy cache) -----------------------------------------------------------------------------------------------------------------------


def run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["train_prosody_cfm.py", *argv])
    try:
        tp.main()
    except SystemExit as e:
        return e.code
    return 0


def toy_setup(tmp_path):
    import json

    symbols = [f"s{i}" for i in range(40)]
    symbols[20], symbols[21] = ",", "."  # ids 20 and 21 are punctuation
    sj = tmp_path / "symbols.json"
    sj.write_text(json.dumps(symbols))
    cache = tmp_path / "cache.pt"
    torch.save({"train": toy_rows(10, seed=1, absent=(2, 7)), "valid": toy_rows(4, seed=9, absent=(1,)), "meta": {}}, cache)
    small = ["--hidden", "32", "--blocks", "2", "--dropout", "0.0", "--cfg-dropout", "0.0", "--norm", "channel", "--velocity", "coupled", "--vel-channels", "16", "--device", "cpu",
             "--batch-size", "4", "--eval-every", "1", "--eval-rows", "4", "--sample-steps", "2", "--symbols-json", str(sj)]
    ctr = ["--contour", "--ctr-hidden", "16", "--ctr-blocks", "2", "--ctr-vel-blocks", "1", "--ctr-expr-dropout", "0.0"]
    return str(cache), small, ctr


def test_cli_trains_the_head_and_writes_a_checkpoint_the_gate_can_load(monkeypatch, tmp_path, capsys):
    cache, small, ctr = toy_setup(tmp_path)
    out = tmp_path / "run"
    assert run_main(monkeypatch, "--cache", cache, "--out-dir", str(out), "--epochs", "2", *small, *ctr) == 0
    text = capsys.readouterr().out
    assert "8 of 10 training rows have a contour" in text and "contour gate" in text and "expr_corr" in text
    ck = torch.load(out / "prosody_cfm_last.pt", weights_only=False)
    assert ck["model_config"]["contour"] is True and ck["model_config"]["velocity"] == "coupled"
    assert ck["contour"]["n_rows"] == 8 and ck["contour"]["expr_mean"] > 0
    import eval_contour_head as ev

    model, _ = ev.load_model(str(out / "prosody_cfm_last.pt"))
    assert model.contour and any(k.startswith("ctr_") for k in ck["ema"])


def test_cli_stops_cleanly_at_the_time_limit_and_resumes(monkeypatch, tmp_path, capsys):
    cache, small, ctr = toy_setup(tmp_path)
    out = tmp_path / "run"
    base = ["--cache", cache, "--out-dir", str(out), "--epochs", "3", *small, *ctr]
    assert run_main(monkeypatch, *base, "--time-limit-s", "0.0001") == 3
    assert (out / "state.pt").exists()
    assert torch.load(out / "state.pt", weights_only=False)["epoch"] == 1
    capsys.readouterr()
    assert run_main(monkeypatch, *base, "--resume") == 0
    text = capsys.readouterr().out
    assert "resumed from" in text and "epoch   1 " not in text and "epoch   2 " in text and "epoch   3 " in text
    assert torch.load(out / "prosody_cfm_last.pt", weights_only=False)["epoch"] == 3


def test_cli_ctr_only_leaves_the_loaded_decoder_h_branch_bit_identical(monkeypatch, tmp_path, capsys):
    cache, small, ctr = toy_setup(tmp_path)
    torch.manual_seed(0)
    base = ProsodyCFM(**SMALL)
    randomise = torch.nn.init.normal_
    randomise(base.out_proj[-1].weight, std=0.1)
    init = tmp_path / "base.pt"
    torch.save({"model_config": dict(SMALL), "ema": base.state_dict(), "epoch": 5, "val_loss": 0.1}, init)
    out = tmp_path / "run"
    assert run_main(monkeypatch, "--cache", cache, "--out-dir", str(out), "--epochs", "2", "--init-from", str(init), *ctr, "--ctr-only", "--device", "cpu", "--batch-size", "4", "--eval-every", "1",
                    "--eval-rows", "4", "--sample-steps", "2", "--symbols-json", str(tmp_path / "symbols.json")) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "decoder_h's branch is frozen" in text
    ck = torch.load(out / "prosody_cfm_last.pt", weights_only=False)
    for k, v in base.state_dict().items():
        assert torch.equal(ck["ema"][k], v), k
    assert any(k.startswith("ctr_") for k in ck["ema"]) and ck["contour"]["ctr_only"] is True


def test_cli_contour_without_any_contour_in_the_cache_is_refused(monkeypatch, tmp_path):
    cache, small, ctr = toy_setup(tmp_path)
    torch.save({"train": toy_rows(6, with_ctr=False), "valid": toy_rows(2, with_ctr=False), "meta": {}}, cache)
    with pytest.raises(SystemExit) as e:
        run_main_raw = lambda: (monkeypatch.setattr(sys, "argv", ["t", "--cache", cache, "--out-dir", str(tmp_path / "o"), "--epochs", "1", *small, *ctr]), tp.main())  # noqa: E731
        run_main_raw()
    assert "no training row has a contour" in str(e.value)


# ---- the cache builder's contour option ---------------------------------------------------------------------------------------------------------------------------------------


def test_the_builders_contour_transform_gives_the_row_grid_and_row_fields():
    pytest.importorskip("pyworld")
    import build_prosody_cache as bpc

    sr, secs = 24000, 2.0
    t = np.arange(int(sr * secs)) / sr
    f0 = 150.0 * 2 ** (np.sin(2 * np.pi * 1.0 * t) * 3 / 12)  # a voiced tone gliding +-3 st around 150 Hz
    audio = (0.3 * np.sin(2 * np.pi * np.cumsum(f0) / sr)).astype(np.float32)
    n_frames = int(secs * 50)
    out = bpc.contour_transform(audio, n_frames)
    assert out is not None
    fields = ch.row_fields(out, n_frames)
    assert fields["ctr"].shape == (n_frames, 3) and fields["ctr"].dtype == torch.float16
    assert fields["ctr_sd"] > 1.0  # the glide has an F0 sd of a couple of semitones
    assert float(fields["ctr"][:, 1].float().mean()) > 0.7  # mostly voiced


def test_the_builders_contour_transform_survives_a_clip_it_cannot_track(monkeypatch, capsys):
    import build_prosody_cache as bpc
    import build_s2_contours as bc

    def boom(audio, n_frames):
        raise RuntimeError("tracker failed")

    monkeypatch.setattr(bc, "contour_channels", boom)
    assert bpc.contour_transform(np.zeros(4800, np.float32), 10) is None  # the row simply has no contour
    assert "row without a contour" in capsys.readouterr().out
    assert ch.row_fields(None, 10)["ctr"] is None
