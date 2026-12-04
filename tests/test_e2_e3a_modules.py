"""Unit tests for Arm E2 (SemanticEncoder + unpunctuated boundary supervision) and Arm E3a (GaussianSoftUpsampler)."""
import time

import torch

from jyutvoice.models.flow_duration_predictor import FlowDurationPredictor, clause_position
from jyutvoice.models.prosody_cfm import ProsodyCFM
from jyutvoice.models.semantic import SemanticEncoder, aux_loss
from jyutvoice.models.semantic_e2 import (
    build_unit_vocab,
    prepare_semantic_batch,
    semantic_to_frame_cond,
    semantic_to_token_cond,
)
from jyutvoice.models.soft_upsample import GaussianSoftUpsampler
from jyutvoice.text import text_to_sequence
from jyutvoice.utils.utils import intersperse


def _dummy_rows():
    texts = [
        ("v37_001", "佢 話 呢個 星期五 會 落 雨 ， 所以 我哋 改咗 時間 。", "yue"),
        ("v37_002", "呢間 cafe 嘅 coffee 好 好飲 ， 不過 個 價錢 有 啲 貴 。", "yue"),
        ("en_001", "After a long morning of meetings, we walked down to the water.", "en"),
    ]
    rows = []
    for cid, txt, lang in texts:
        ids, _, _, _, _, w2p = text_to_sequence(txt, lang, return_word2ph=True)
        ids_b = intersperse(ids, 0)
        tt = len(ids_b)
        dur = torch.randint(1, 5, (tt,), dtype=torch.int16)
        ty = int(dur.sum().item())
        rows.append(
            {
                "id": cid,
                "text": txt,
                "lang": lang,
                "word2ph": torch.tensor(w2p, dtype=torch.int16),
                "ids": torch.tensor(ids_b, dtype=torch.int16),
                "x": torch.randn(tt, 192).half(),
                "mu": torch.randn(tt, 80).half(),
                "dur": dur,
                "h": torch.randn(ty, 80).half(),
                "spk": torch.randn(192),
            }
        )
    return rows


def test_e2_semantic_end_to_end():
    rows = _dummy_rows()
    vocab = build_unit_vocab(rows, min_count=1)
    assert len(vocab) > 15

    B = len(rows)
    tt_max = max(r["x"].shape[0] for r in rows)
    ty_max = max(r["h"].shape[0] for r in rows)
    x = torch.zeros(B, 192, tt_max)
    mu = torch.zeros(B, 80, tt_max)
    dur = torch.zeros(B, tt_max, dtype=torch.long)
    h = torch.zeros(B, 80, ty_max)
    x_lengths = torch.zeros(B, dtype=torch.long)
    y_lengths = torch.zeros(B, dtype=torch.long)
    for i, r in enumerate(rows):
        tt, ty = r["x"].shape[0], r["h"].shape[0]
        x[i, :, :tt] = r["x"].float().T
        mu[i, :, :tt] = r["mu"].float().T
        dur[i, :tt] = r["dur"].long()
        h[i, :, :ty] = r["h"].float().T
        x_lengths[i], y_lengths[i] = tt, ty

    x_mask = (torch.arange(tt_max)[None] < x_lengths[:, None]).float().unsqueeze(1)
    y_mask = (torch.arange(ty_max)[None] < y_lengths[:, None]).float().unsqueeze(1)
    cum = dur.cumsum(-1)
    start = cum - dur
    fr = torch.arange(ty_max)[None, None, :]
    attn = ((fr >= start[:, :, None]) & (fr < cum[:, :, None])).float()
    mu_y = torch.matmul(mu, attn)
    h_text_y = torch.matmul(x, attn)

    b = dict(x=x, mu=mu, dur=dur, h=h, mu_y=mu_y, h_text_y=h_text_y, x_lengths=x_lengths, y_lengths=y_lengths, x_mask=x_mask, y_mask=y_mask, attn=attn)
    # Inject a synthetic unpunctuated internal pause at 0.40s for v37_001
    pause_map = {"v37_001": [0.40]}
    sb = prepare_semantic_batch(rows, vocab, b, torch.device("cpu"), pause_map=pause_map, compute_targets=True)
    assert sb["target_mask"][:, :, 0].any() and sb["target_mask"][:, :, 2].any() and sb["target_mask"][:, :, 3].any()
    assert (sb["target"][0, :, 3] > 0.5).any(), "expected boundary label from pause_map or punctuation"

    sem = SemanticEncoder(vocab_size=len(vocab), d_model=128, n_layers=2, n_heads=4, d_ff=256, style_dim=64)
    sem_out = sem(sb["unit_ids"], sb["unit_mask"])
    loss_aux = aux_loss(sem_out["heads"], sb["target"], sb["target_mask"], [1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0])
    assert torch.isfinite(loss_aux) and loss_aux.item() > 0

    # Wire into E2 Coupled ODE DP (via bert_dim=192) and E2 Coupled ODE ProsodyCFM (via sem_dim=192)
    tok_sem = semantic_to_token_cond(sem_out, sb["unit_of_tok"], x_mask)  # (B, T_text, 192)
    frm_sem = semantic_to_frame_cond(sem_out, sb["unit_of_tok"], attn, y_mask)  # (B, 192, T_mel)
    assert tok_sem.shape == (B, tt_max, 192)
    assert frm_sem.shape == (B, 192, ty_max)

    dp = FlowDurationPredictor(
        in_channels=192, filter_channels=128, n_layers=2, velocity="ode", norm="channel",
        spk_embed_dim=0, bert_dim=192, style_dim=6, pause_embed=True, clause_pos=True, n_vel_attn=1,
    )
    pause = torch.zeros(B, tt_max, dtype=torch.bool)
    pause[:, 0] = True
    clause = clause_position(pause, x_mask)
    loss_dp = dp.compute_loss(x, x_mask, dur.unsqueeze(1).float(), x_lengths, bert=tok_sem, pause_mask=pause, clause_pos=clause, style_z=torch.zeros(B, 6))

    pro = ProsodyCFM(
        in_channels=80, text_channels=192, hidden_channels=128, n_blocks=2, velocity="ode", norm="channel",
        spk_embed_dim=0, sem_dim=192, style_dim=6, n_ode_attn=1,
    )
    loss_pro = pro.compute_loss(h, mu_y, h_text_y, attn, y_mask, y_lengths, sem_y=frm_sem, style_z=torch.zeros(B, 6))

    total = loss_aux + loss_dp + loss_pro
    total.backward()
    assert sem.embed.weight.grad is not None and sem.embed.weight.grad.abs().sum() > 0


def test_e3a_soft_upsampler_properties_and_speed():
    torch.manual_seed(0)
    up = GaussianSoftUpsampler(in_channels=192, hidden_channels=128)
    B, T_txt = 2, 48
    x_enc = torch.randn(B, 192, T_txt, requires_grad=True)
    mu_x = torch.randn(B, 80, T_txt, requires_grad=True)
    dur = torch.randint(2, 8, (B, T_txt)).float().requires_grad_(True)
    x_mask = torch.ones(B, 1, T_txt)
    x_mask[1, :, 35:] = 0.0

    out = up(x_enc, mu_x, dur, x_mask)
    T_mel = out["mu_y"].shape[-1]
    assert out["mu_y"].shape == (B, 80, T_mel)
    assert out["h_text_y"].shape == (B, 192, T_mel)
    assert out["tau"].shape == (B, 1, T_mel)
    # Partition of unity on valid frames
    col_sum = out["attn"].sum(dim=1, keepdim=True)
    valid = out["y_mask"] > 0.5
    assert torch.allclose(col_sum[valid], torch.ones_like(col_sum[valid]), atol=1e-5)
    # Differentiable w.r.t. dur, x_enc, mu_x, and range_net weights
    (out["mu_y"].pow(2).mean() + out["tau"].mean()).backward()
    assert dur.grad is not None and dur.grad.abs().sum() > 0
    assert up.range_net[0].weight.grad is not None

    # Padding invariance: 3x right-padding gives identical output on valid frames
    up.eval()
    with torch.no_grad():
        x1 = torch.randn(1, 192, 40)
        m1 = torch.randn(1, 80, 40)
        d1 = torch.full((1, 40), 5.0)
        mk1 = torch.ones(1, 1, 40)
        o1 = up(x1, m1, d1, mk1)

        x3 = torch.cat([x1, torch.randn(1, 192, 80)], dim=-1)
        m3 = torch.cat([m1, torch.randn(1, 80, 80)], dim=-1)
        d3 = torch.cat([d1, torch.full((1, 80), 5.0)], dim=-1)
        mk3 = torch.cat([mk1, torch.zeros(1, 1, 80)], dim=-1)
        o3 = up(x3, m3, d3, mk3)
        diff = (o1["mu_y"] - o3["mu_y"]).abs().max().item()
        assert diff < 1e-5, f"padding leakage: {diff}"

        # CPU latency on 5s utterance (T_txt=64, T_mel=250)
        torch.set_num_threads(6)
        xb, mb, db, mkb = torch.randn(1, 192, 64), torch.randn(1, 80, 64), torch.full((1, 64), 4.0), torch.ones(1, 1, 64)
        up(xb, mb, db, mkb)
        t0 = time.perf_counter()
        for _ in range(10):
            up(xb, mb, db, mkb)
        ms = (time.perf_counter() - t0) / 10 * 1000.0
        print(f"[E3a GaussianSoftUpsampler] params={sum(p.numel() for p in up.parameters())/1e3:.1f}K | 5s CPU latency={ms:.2f} ms")
        assert ms < 30.0
