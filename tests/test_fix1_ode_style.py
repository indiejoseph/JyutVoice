"""Tests for Fix #1: full-backbone ODE coupling (`velocity="ode"`) in FlowDurationPredictor & ProsodyCFM,
plus the shared non-VAE utterance delivery prior (`StyleFlowPrior`)."""
import time

import torch

from jyutvoice.models.flow_duration_predictor import FlowDurationPredictor, clause_position
from jyutvoice.models.prosody_cfm import ProsodyCFM
from jyutvoice.models.style_flow import DELIVERY_DIM, StyleFlowPrior, compute_delivery_vector


def _dummy_attn(dur: torch.Tensor):
    B, T = dur.shape
    Ty = int(dur.sum(dim=1).max().item())
    cum = dur.cumsum(-1)
    start = cum - dur
    frames = torch.arange(Ty)[None, None, :]
    attn = ((frames >= start[:, :, None]) & (frames < cum[:, :, None])).float()
    y_mask = (torch.arange(Ty)[None, :] < dur.sum(dim=1, keepdim=True)).float().unsqueeze(1)
    return attn, y_mask, Ty


def test_ode_dp_strong_coupling_and_padding_invariance():
    torch.manual_seed(0)
    dp = FlowDurationPredictor(
        in_channels=192, filter_channels=256, n_layers=4, kernel_size=5,
        bert_dim=0, spk_embed_dim=0, velocity="ode", n_vel_attn=2, vel_heads=4,
        pause_embed=True, clause_pos=True, style_dim=DELIVERY_DIM, cfg_dropout=0.0,
    ).eval()
    # Non-zero output weights so velocity responds to perturbations (out_proj starts zero-init)
    torch.nn.init.normal_(dp.out_proj[-1].weight, std=0.05)

    B, T = 1, 40
    x = torch.randn(B, 192, T)
    x_mask = torch.ones(B, 1, T)
    pause = torch.zeros(B, T, dtype=torch.bool)
    pause[:, [0, 1, 2, 18, 37, 38, 39]] = True
    clause = clause_position(pause, x_mask)
    style_z = torch.randn(B, DELIVERY_DIM)

    cond = dp.extract_cond(x, x_mask, pause_mask=pause, clause_pos=clause)
    w = torch.randn(B, 1, T)
    t = torch.tensor([0.5])
    v0 = dp.forward_velocity(w, t, cond, x_mask, style_z=style_z)
    w1 = w.clone()
    w1[:, :, 15] += 1.0
    v1 = dp.forward_velocity(w1, t, cond, x_mask, style_z=style_z)
    diff = (v1 - v0).abs()[0, 0]
    own = float(diff[15])
    others = float(torch.cat([diff[:15], diff[16:]]).mean())
    assert own > 1e-4
    # Neighboring tokens must move meaningfully (well above pointwise 0.25%)
    assert others / own > 0.05, f"weak DP ODE coupling: {others / own:.4f}"

    # Padding invariance: pad to 3x length -> valid positions must match to 1e-5
    Tpad = T * 3
    x_p = torch.zeros(B, 192, Tpad); x_p[:, :, :T] = x
    xm_p = torch.zeros(B, 1, Tpad); xm_p[:, :, :T] = 1.0
    pm_p = torch.zeros(B, Tpad, dtype=torch.bool); pm_p[:, :T] = pause
    cl_p = torch.zeros(B, Tpad); cl_p[:, :T] = clause
    w_p = torch.zeros(B, 1, Tpad); w_p[:, :, :T] = w
    cond_p = dp.extract_cond(x_p, xm_p, pause_mask=pm_p, clause_pos=cl_p)
    v_p = dp.forward_velocity(w_p, t, cond_p, xm_p, style_z=style_z)
    assert (v_p[:, :, :T] - v0).abs().max().item() < 1e-5


def test_ode_prosody_strong_coupling_and_padding_invariance():
    torch.manual_seed(1)
    pro = ProsodyCFM(
        in_channels=80, text_channels=192, hidden_channels=256, n_blocks=6,
        spk_embed_dim=0, velocity="ode", n_ode_attn=2, ode_heads=4,
        style_dim=DELIVERY_DIM, cfg_dropout=0.0,
    ).eval()
    torch.nn.init.normal_(pro.out_proj[-1].weight, std=0.05)

    B, T_mel = 1, 60
    mu_y = torch.randn(B, 80, T_mel)
    h_text = torch.randn(B, 192, T_mel)
    tau = torch.linspace(0, 1, T_mel).view(1, 1, T_mel)
    dur = torch.full((1, 1, T_mel), 3.0)
    y_mask = torch.ones(B, 1, T_mel)
    style_z = torch.randn(B, DELIVERY_DIM)

    cond = pro.extract_cond(mu_y, h_text, tau, dur, y_mask)
    h = torch.randn(B, 80, T_mel)
    t = torch.tensor([0.5])
    v0 = pro.forward_velocity(h, t, cond, y_mask, style_z=style_z)
    h1 = h.clone()
    h1[:, :, 25] += 1.0
    v1 = pro.forward_velocity(h1, t, cond, y_mask, style_z=style_z)
    diff = (v1 - v0).abs().mean(dim=1)[0]  # (T_mel,)
    own = float(diff[25])
    others = float(torch.cat([diff[:25], diff[26:]]).mean())
    assert own > 1e-4
    # Must be vastly above pointwise ProsodyCFM's 0.03%
    assert others / own > 0.05, f"weak ProsodyCFM ODE coupling: {others / own:.4f}"

    # Padding invariance: pad to 3x length -> valid frames match to 1e-5
    Tpad = T_mel * 3
    mu_p = torch.zeros(B, 80, Tpad); mu_p[:, :, :T_mel] = mu_y
    ht_p = torch.zeros(B, 192, Tpad); ht_p[:, :, :T_mel] = h_text
    tau_p = torch.zeros(B, 1, Tpad); tau_p[:, :, :T_mel] = tau
    dur_p = torch.ones(B, 1, Tpad); dur_p[:, :, :T_mel] = dur
    ym_p = torch.zeros(B, 1, Tpad); ym_p[:, :, :T_mel] = 1.0
    h_p = torch.zeros(B, 80, Tpad); h_p[:, :, :T_mel] = h
    cond_p = pro.extract_cond(mu_p, ht_p, tau_p, dur_p, ym_p)
    v_p = pro.forward_velocity(h_p, t, cond_p, ym_p, style_z=style_z)
    assert (v_p[:, :, :T_mel] - v0).abs().max().item() < 1e-5


def test_style_flow_prior_and_end_to_end_losses():
    torch.manual_seed(2)
    B, T = 4, 24
    x = torch.randn(B, 192, T)
    x_mask = torch.ones(B, 1, T)
    dur = torch.randint(1, 6, (B, T))
    pause = torch.zeros(B, T, dtype=torch.bool)
    pause[:, [0, 1, 10, 23]] = True
    attn, y_mask, Ty = _dummy_attn(dur)
    mu_y = torch.randn(B, 80, Ty) * y_mask
    h = mu_y + 0.3 * torch.randn(B, 80, Ty) * y_mask
    h_text_y = torch.matmul(x, attn)

    z_raw = compute_delivery_vector(dur, pause, x_mask, h=h, mu_y=mu_y, y_mask=y_mask)
    assert z_raw.shape == (B, DELIVERY_DIM)
    assert torch.isfinite(z_raw).all()

    prior = StyleFlowPrior(text_dim=192, style_dim=DELIVERY_DIM, hidden_dim=128, n_layers=3)
    prior.set_stats(z_raw.mean(0), z_raw.std(0).clamp_min(1e-2))
    z_norm = prior.normalise(z_raw)

    opt = torch.optim.AdamW(prior.parameters(), lr=3e-3)
    l0 = float(prior.compute_loss(x, x_mask, z_norm))
    for _ in range(30):
        opt.zero_grad()
        loss = prior.compute_loss(x, x_mask, z_norm)
        loss.backward()
        opt.step()
    l1 = float(prior.compute_loss(x, x_mask, z_norm))
    assert l1 < l0

    z_samp = prior.sample(x, x_mask, n_steps=8, temperature=0.7)
    assert z_samp.shape == (B, DELIVERY_DIM) and torch.isfinite(z_samp).all()

    # Check both ODE DP and ODE ProsodyCFM backward passes cleanly with style_z
    dp = FlowDurationPredictor(
        in_channels=192, filter_channels=256, n_layers=4, bert_dim=0, spk_embed_dim=0,
        velocity="ode", n_vel_attn=2, vel_heads=4, pause_embed=True, clause_pos=True,
        style_dim=DELIVERY_DIM, aux_total_weight=0.1, cfg_dropout=0.0,
    )
    loss_dp = dp.compute_loss(x, x_mask, dur.unsqueeze(1).float(), torch.full((B,), T), pause_mask=pause, clause_pos=clause_position(pause, x_mask), style_z=z_norm)
    loss_dp.backward()
    assert torch.isfinite(loss_dp)

    pro = ProsodyCFM(
        in_channels=80, text_channels=192, hidden_channels=256, n_blocks=6, spk_embed_dim=0,
        velocity="ode", n_ode_attn=2, ode_heads=4, style_dim=DELIVERY_DIM, cfg_dropout=0.0,
    )
    loss_pro = pro.compute_loss(h, mu_y, h_text_y, attn, y_mask, dur.sum(dim=1), style_z=z_norm)
    loss_pro.backward()
    assert torch.isfinite(loss_pro)


def test_ode_param_and_cpu_latency_budget():
    dp = FlowDurationPredictor(
        in_channels=192, filter_channels=256, n_layers=4, bert_dim=0, spk_embed_dim=0,
        velocity="ode", n_vel_attn=2, vel_heads=4, pause_embed=True, clause_pos=True,
        style_dim=DELIVERY_DIM, cfg_dropout=0.0,
    ).eval()
    pro = ProsodyCFM(
        in_channels=80, text_channels=192, hidden_channels=256, n_blocks=6, spk_embed_dim=0,
        velocity="ode", n_ode_attn=2, ode_heads=4, style_dim=DELIVERY_DIM, cfg_dropout=0.0,
    ).eval()
    prior = StyleFlowPrior().eval()
    n_dp = sum(p.numel() for p in dp.parameters())
    n_pro = sum(p.numel() for p in pro.parameters())
    n_pr = sum(p.numel() for p in prior.parameters())
    assert n_dp < 4_500_000, f"DP params {n_dp}"
    assert n_pro < 7_000_000, f"Prosody params {n_pro}"
    assert n_pr < 300_000, f"Prior params {n_pr}"

    # Quick CPU forward smoke (5 s = 250 frames, 120 tokens, 6 Euler steps)
    x = torch.randn(1, 192, 120)
    xm = torch.ones(1, 1, 120)
    pm = torch.zeros(1, 120, dtype=torch.bool)
    with torch.inference_mode():
        t0 = time.time()
        z = prior.sample(x, xm, n_steps=8)
        _ = dp(x, xm, pause_mask=pm, clause_pos=clause_position(pm, xm), style_z=z, n_steps=6, cfg_scale=0.0)
        t_dp = (time.time() - t0) * 1000
        dur = torch.full((1, 120), 2)
        attn, ym, Ty = _dummy_attn(dur)
        t0 = time.time()
        _ = pro(torch.randn(1, 80, Ty), torch.randn(1, 192, Ty), attn, ym, style_z=z, n_steps=6, cfg_scale=0.0)
        t_pro = (time.time() - t0) * 1000
    print(f"Fix1 params: prior={n_pr/1e6:.2f}M dp={n_dp/1e6:.2f}M pro={n_pro/1e6:.2f}M | CPU 6-step: dp={t_dp:.1f}ms pro={t_pro:.1f}ms")
