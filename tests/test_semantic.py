"""The semantic stream: a small encoder over the text units, its per-unit prosody / sentiment heads, the expansion of unit vectors to frames, and the
zero-initialised conditioning of ProsodyCFM (a model with it behaves exactly like one without until training moves it).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_semantic.py
"""
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402
from jyutvoice.models.semantic import HEADS, SemanticEncoder, aux_loss, unit_to_frames  # noqa: E402


def small_encoder(**kw):
    cfg = dict(vocab_size=50, d_model=32, n_layers=2, n_heads=4, d_ff=64, style_dim=8, p_dropout=0.0)
    cfg.update(kw)
    return SemanticEncoder(**cfg).eval()


def test_encoder_returns_per_unit_vectors_a_style_vector_and_one_value_per_head():
    enc = small_encoder()
    ids = torch.randint(1, 50, (3, 7))
    mask = torch.ones(3, 7, dtype=torch.bool)
    out = enc(ids, mask)
    assert out["unit"].shape == (3, 7, 32) and out["style"].shape == (3, 8) and out["heads"].shape == (3, 7, len(HEADS))


def test_padding_does_not_change_a_row():
    enc = small_encoder()
    ids = torch.randint(1, 50, (1, 5))
    alone = enc(ids, torch.ones(1, 5, dtype=torch.bool))
    padded_ids = torch.cat([ids, torch.zeros(1, 4, dtype=torch.long)], 1)
    mask = torch.arange(9)[None] < 5
    padded = enc(padded_ids, mask)
    assert torch.allclose(alone["unit"][0], padded["unit"][0, :5], atol=1e-5)
    assert torch.allclose(alone["style"], padded["style"], atol=1e-5)


def test_the_same_character_gets_a_different_vector_in_a_different_context():
    enc = small_encoder()
    a = torch.tensor([[3, 7, 9, 3]])  # character 3 twice, in different places
    out = enc(a, torch.ones(1, 4, dtype=torch.bool))["unit"][0]
    assert not torch.allclose(out[0], out[3], atol=1e-4)


def test_default_size_stays_slim():
    enc = SemanticEncoder(vocab_size=6000)
    n = sum(p.numel() for p in enc.parameters())
    assert n < 3.5e6, n


def test_precomputed_features_are_used_when_the_encoder_is_built_for_them():
    enc = small_encoder(feat_dim=12)
    ids = torch.randint(1, 50, (2, 6))
    mask = torch.ones(2, 6, dtype=torch.bool)
    f1, f2 = torch.randn(2, 6, 12), torch.randn(2, 6, 12)
    a, b = enc(ids, mask, feats=f1)["unit"], enc(ids, mask, feats=f2)["unit"]
    assert not torch.allclose(a, b, atol=1e-4)
    with pytest.raises(ValueError):
        enc(ids, mask)  # built for features, none given


def test_unit_to_frames_repeats_a_units_vector_over_the_frames_of_its_tokens():
    unit = torch.tensor([[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]])  # (1, 3 units, 2)
    unit_of_tok = torch.tensor([[0, 0, 1, 2]])  # four tokens
    attn = torch.zeros(1, 4, 7)
    for t, (s, e) in enumerate([(0, 2), (2, 3), (3, 5), (5, 7)]):
        attn[0, t, s:e] = 1
    f = unit_to_frames(unit, unit_of_tok, attn)
    assert f.shape == (1, 2, 7)
    assert f[0, 0].tolist() == [1, 1, 1, 2, 2, 3, 3] and f[0, 1].tolist() == [10, 10, 10, 20, 20, 30, 30]


def test_aux_loss_ignores_masked_targets_and_is_zero_for_a_perfect_prediction():
    pred = torch.zeros(1, 4, len(HEADS))
    target = torch.zeros(1, 4, len(HEADS))
    mask = torch.ones(1, 4, len(HEADS), dtype=torch.bool)
    assert float(aux_loss(pred, target, mask)) == 0.0
    target[0, 1, 0] = 5.0
    assert float(aux_loss(pred, target, mask)) > 0
    mask[0, 1, 0] = False
    assert float(aux_loss(pred, target, mask)) == 0.0  # the only error is masked out
    assert float(aux_loss(pred, target, torch.zeros_like(mask))) == 0.0  # nothing labelled: no NaN


def test_aux_loss_weights_channels():
    pred = torch.zeros(1, 2, len(HEADS))
    target = torch.zeros(1, 2, len(HEADS))
    target[..., 0] = 1.0
    mask = torch.ones_like(target, dtype=torch.bool)
    w = torch.zeros(len(HEADS))
    assert float(aux_loss(pred, target, mask, w)) == 0.0
    w[0] = 2.0
    assert float(aux_loss(pred, target, mask, w)) == pytest.approx(2.0 * float(aux_loss(pred, target, mask, torch.eye(len(HEADS))[0])))


def cfm(sem_dim=0, seed=0):
    torch.manual_seed(seed)
    return ProsodyCFM(in_channels=8, text_channels=12, hidden_channels=16, n_blocks=2, kernel_size=3, spk_embed_dim=6, cfg_dropout=0.0, p_dropout=0.0, sem_dim=sem_dim, sem_dropout=0.0)


def cfm_inputs(B=2, T=9, sem_dim=5):
    g = torch.Generator().manual_seed(1)
    attn = torch.zeros(B, 3, T)
    attn[:, 0, :3], attn[:, 1, 3:6], attn[:, 2, 6:] = 1, 1, 1
    return dict(
        decoder_h=torch.randn(B, 8, T, generator=g), mu_y=torch.randn(B, 8, T, generator=g), h_text_y=torch.randn(B, 12, T, generator=g), attn=attn,
        y_mask=torch.ones(B, 1, T), y_lengths=torch.full((B,), T), g=torch.randn(B, 6, generator=g),
    ), torch.randn(B, sem_dim, T, generator=g)


def test_a_new_conditioning_path_changes_nothing_at_initialisation():
    base, sem = cfm(0), cfm(5)
    torch.nn.init.normal_(base.out_proj[-1].weight, std=0.3)  # a trained-like output layer, so the comparison below is not between two all-zero velocities
    missing, unexpected = sem.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == [] and missing and all(k.startswith("sem_film") for k in missing)
    base.eval(), sem.eval()
    kw, sem_y = cfm_inputs()
    torch.manual_seed(3)
    a = base.compute_loss(**kw)
    torch.manual_seed(3)
    b = sem.compute_loss(**kw, sem_y=sem_y)
    assert float(a) > 0 and torch.allclose(a, b, atol=1e-7)
    torch.manual_seed(0)
    ya = base(kw["mu_y"], kw["h_text_y"], kw["attn"], kw["y_mask"], g=kw["g"], n_steps=3, temperature=0.5)
    torch.manual_seed(0)
    yb = sem(kw["mu_y"], kw["h_text_y"], kw["attn"], kw["y_mask"], g=kw["g"], n_steps=3, temperature=0.5, sem_y=sem_y)
    assert torch.allclose(ya, yb, atol=1e-6)
    assert not torch.allclose(ya, torch.zeros_like(ya))  # the sampled values really come from the velocity net


def test_no_semantics_is_the_same_as_a_zero_semantic_input():
    sem = cfm(5)
    torch.nn.init.normal_(sem.sem_film.weight, std=0.5)
    sem.eval()
    kw, sem_y = cfm_inputs()
    tau, dur = ProsodyCFM.compute_fractional_pos(kw["attn"])
    none = sem.extract_cond(kw["mu_y"], kw["h_text_y"], tau, dur, kw["y_mask"], g=kw["g"], sem_y=None)
    zero = sem.extract_cond(kw["mu_y"], kw["h_text_y"], tau, dur, kw["y_mask"], g=kw["g"], sem_y=torch.zeros_like(sem_y))
    assert torch.allclose(none, zero, atol=1e-6)  # what semantic dropout trains the model to do


def test_the_conditioning_acts_once_its_weights_move():
    sem = cfm(5)
    torch.nn.init.normal_(sem.sem_film.weight, std=0.5)
    sem.eval()
    kw, sem_y = cfm_inputs()
    tau, dur = ProsodyCFM.compute_fractional_pos(kw["attn"])
    cond = lambda y: sem.extract_cond(kw["mu_y"], kw["h_text_y"], tau, dur, kw["y_mask"], g=kw["g"], sem_y=y)  # noqa: E731
    assert not torch.allclose(cond(sem_y), cond(None), atol=1e-4) and not torch.allclose(cond(sem_y), cond(sem_y + 3.0), atol=1e-4)


def test_semantic_dropout_only_applies_in_training():
    torch.manual_seed(0)
    m = ProsodyCFM(in_channels=8, text_channels=12, hidden_channels=16, n_blocks=1, kernel_size=3, spk_embed_dim=6, cfg_dropout=0.0, p_dropout=0.0, sem_dim=5, sem_dropout=1.0)
    torch.nn.init.normal_(m.sem_film.weight, std=0.5)
    torch.nn.init.normal_(m.out_proj[-1].weight, std=0.3)
    kw, sem_y = cfm_inputs()
    m.eval()
    torch.manual_seed(1)
    ev_with = m.compute_loss(**kw, sem_y=sem_y)
    torch.manual_seed(1)
    ev_zero = m.compute_loss(**kw, sem_y=torch.zeros_like(sem_y))
    assert not torch.allclose(ev_with, ev_zero)  # eval keeps the semantic input (no dropout outside training)
    m.train()
    torch.manual_seed(1)
    tr_with = m.compute_loss(**kw, sem_y=sem_y)
    torch.manual_seed(1)
    tr_zero = m.compute_loss(**kw, sem_y=torch.zeros_like(sem_y))  # a zero input draws the same random numbers as the dropped one
    assert torch.allclose(tr_with, tr_zero)  # sem_dropout=1: always dropped in training


def test_gradient_reaches_the_semantic_encoder_only_after_the_film_has_moved():
    enc = small_encoder(d_model=8, style_dim=0)
    enc.train()
    model = cfm(8)
    model.train()
    ids = torch.randint(1, 50, (2, 3))
    mask = torch.ones(2, 3, dtype=torch.bool)
    unit_of_tok = torch.tensor([[0, 1, 2], [0, 1, 2]])
    kw, _ = cfm_inputs()
    opt = torch.optim.SGD(list(model.parameters()) + list(enc.parameters()), lr=0.1)
    grads = []
    for _ in range(3):
        sem_y = unit_to_frames(enc(ids, mask)["unit"], unit_of_tok, kw["attn"])
        loss = model.compute_loss(**kw, sem_y=sem_y)
        opt.zero_grad()
        loss.backward()
        grads.append(sum(float(p.grad.abs().sum()) for p in enc.parameters() if p.grad is not None))
        opt.step()
    # step 0: the output layer is zero, so nothing flows to the film; step 1: the film is still zero, so nothing flows to the encoder; step 2: it does
    assert grads[0] == 0.0 and grads[1] == 0.0 and grads[2] > 0.0


def test_film_scales_the_condition_by_one_plus_gamma_and_shifts_it_by_beta():
    m = ProsodyCFM(in_channels=8, text_channels=12, hidden_channels=16, n_blocks=1, kernel_size=3, spk_embed_dim=6, cfg_dropout=0.0, p_dropout=0.0, sem_dim=5, sem_dropout=0.0).eval()
    kw, _ = cfm_inputs()
    tau, dur = ProsodyCFM.compute_fractional_pos(kw["attn"])
    seen = []
    m.blocks[0].register_forward_pre_hook(lambda mod, args: seen.append(args[0].detach().clone()))
    ones = torch.ones(2, 5, 9)
    m.extract_cond(kw["mu_y"], kw["h_text_y"], tau, dur, kw["y_mask"], g=kw["g"], sem_y=None)
    with torch.no_grad():
        m.sem_film.weight[:16, 0] = 0.25  # gamma = 0.25 for every channel (sem input is ones)
    m.extract_cond(kw["mu_y"], kw["h_text_y"], tau, dur, kw["y_mask"], g=kw["g"], sem_y=ones)
    assert torch.allclose(seen[1], seen[0] * 1.25, atol=1e-5)
    with torch.no_grad():
        m.sem_film.weight.zero_()
        m.sem_film.weight[16:, 0] = 0.5  # beta = 0.5
    m.extract_cond(kw["mu_y"], kw["h_text_y"], tau, dur, kw["y_mask"], g=kw["g"], sem_y=ones)
    assert torch.allclose(seen[2], (seen[0] + 0.5) * kw["y_mask"], atol=1e-5)


def test_aux_loss_averages_over_the_labelled_entries_only():
    pred = torch.zeros(1, 2, len(HEADS))
    target = torch.ones(1, 2, len(HEADS))
    mask = torch.zeros(1, 2, len(HEADS), dtype=torch.bool)
    mask[0, 0, :2] = True  # two labelled entries, each off by 1
    assert float(aux_loss(pred, target, mask)) == pytest.approx(1.0)
