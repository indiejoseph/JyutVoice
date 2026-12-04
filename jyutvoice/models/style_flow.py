"""Utterance-level speaker-relative delivery vector + Flow-Matching prior (`StyleFlowPrior`).

Fixes Phase 1's VAE posterior collapse (docs/phase1-coupled-delivery.md §7): instead of a KL-penalised VAE,
a deterministic 6-d speaker-relative delivery summary is computed directly from cached rows (durations, pauses,
and `decoder_h` excursion around `mu_y`), standardised by dataset mean/std, and predicted from text by a tiny
OT-CFM flow prior (~0.15M params, <0.5 ms CPU). One sampled `z` per utterance feeds both the coupled
FlowDurationPredictor and the coupled ProsodyCFM via AdaLN, coupling speaking rate, pauses, and prosody dynamics.
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from jyutvoice.models.flow_duration_predictor import SinusoidalPosEmb

DELIVERY_NAMES = (
    "mean_log_speech_dur",
    "std_log_speech_dur",
    "mean_log_pause_dur",
    "pause_frame_frac",
    "prosody_dev_rms",
    "prosody_delta_ratio",
)
DELIVERY_DIM = len(DELIVERY_NAMES)


def compute_delivery_vector(
    dur: torch.Tensor,
    pause_mask: torch.Tensor,
    x_mask: torch.Tensor,
    h: Optional[torch.Tensor] = None,
    mu_y: Optional[torch.Tensor] = None,
    y_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute raw (unstandardised) 6-d delivery summary (B, 6) per utterance.

    Args:
        dur: (B, 1, T_text) or (B, T_text) frame counts per token (>= 1 on valid tokens).
        pause_mask: (B, T_text) bool True on punctuation / edge pause tokens.
        x_mask: (B, 1, T_text) float valid-token mask.
        h: optional (B, 80, T_mel) real `decoder_h` frames.
        mu_y: optional (B, 80, T_mel) expanded encoder mean.
        y_mask: optional (B, 1, T_mel) float valid-frame mask.
    """
    d = dur.squeeze(1).float() if dur.dim() == 3 else dur.float()  # (B, T_text)
    xm = x_mask.squeeze(1).float() if x_mask.dim() == 3 else x_mask.float()  # (B, T_text)
    pm = pause_mask.float() * xm
    sm = (1.0 - pause_mask.float()) * xm  # speech tokens (non-pause)

    logw = torch.log(d.clamp_min(1.0)) * xm
    sm_cnt = sm.sum(dim=1).clamp_min(1.0)
    pm_cnt = pm.sum(dim=1).clamp_min(1.0)

    mean_log_speech = (logw * sm).sum(dim=1) / sm_cnt
    var_log_speech = (((logw - mean_log_speech.unsqueeze(1)) ** 2) * sm).sum(dim=1) / sm_cnt
    std_log_speech = torch.sqrt(var_log_speech.clamp_min(1e-6))

    mean_log_pause = (logw * pm).sum(dim=1) / pm_cnt
    tot_frames = (d * xm).sum(dim=1).clamp_min(1.0)
    pause_frac = (d * pm).sum(dim=1) / tot_frames

    if h is not None and mu_y is not None and y_mask is not None:
        ym = y_mask.float()  # (B, 1, T_mel)
        n_fr = ym.sum(dim=(1, 2)).clamp_min(1.0)
        C = float(h.shape[1])
        dev = ((h.float() - mu_y.float()) ** 2 * ym).sum(dim=(1, 2)) / (n_fr * C)
        dev_rms = torch.sqrt(dev.clamp_min(1e-6))
        if h.shape[2] > 1:
            ym_d = ym[:, :, 1:] * ym[:, :, :-1]
            n_d = ym_d.sum(dim=(1, 2)).clamp_min(1.0)
            dh = ((h.float()[:, :, 1:] - h.float()[:, :, :-1]).abs() * ym_d).sum(dim=(1, 2)) / (n_d * C)
            dm = ((mu_y.float()[:, :, 1:] - mu_y.float()[:, :, :-1]).abs() * ym_d).sum(dim=(1, 2)) / (n_d * C)
            delta_ratio = (dh / dm.clamp_min(1e-3)).clamp(0.0, 5.0)
        else:
            delta_ratio = torch.ones_like(dev_rms)
    else:
        dev_rms = torch.zeros_like(mean_log_speech)
        delta_ratio = torch.ones_like(mean_log_speech)

    return torch.stack(
        [mean_log_speech, std_log_speech, mean_log_pause, pause_frac, dev_rms, delta_ratio],
        dim=-1,
    )


class StyleFlowPrior(nn.Module):
    """Small OT-CFM prior p(z | x_enc) over standardised utterance delivery vectors (B, style_dim)."""

    def __init__(
        self,
        text_dim: int = 192,
        style_dim: int = DELIVERY_DIM,
        hidden_dim: int = 128,
        n_layers: int = 3,
        p_dropout: float = 0.1,
        sigma_min: float = 1e-4,
    ):
        super().__init__()
        self.config = dict(
            text_dim=text_dim,
            style_dim=style_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            p_dropout=p_dropout,
            sigma_min=sigma_min,
        )
        self.text_dim = text_dim
        self.style_dim = style_dim
        self.hidden_dim = hidden_dim
        self.sigma_min = sigma_min

        # Attention pooling over text encoder states (captures utterance length, punctuation, lexical structure)
        self.pool_proj = nn.Linear(text_dim, hidden_dim)
        self.pool_attn = nn.Linear(hidden_dim, 1)
        self.len_emb = nn.Sequential(SinusoidalPosEmb(32), nn.Linear(32, hidden_dim), nn.GELU())

        self.z_in = nn.Linear(style_dim, hidden_dim)
        self.t_emb = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        blocks = []
        for _ in range(n_layers):
            blocks.append(
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim * 2),
                    nn.GELU(),
                    nn.Dropout(p_dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, style_dim))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

        # Standardisation statistics stored as buffers so checkpoints are self-contained
        self.register_buffer("z_mean", torch.zeros(style_dim))
        self.register_buffer("z_std", torch.ones(style_dim))

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.z_mean.copy_(mean.to(self.z_mean.device, self.z_mean.dtype))
        self.z_std.copy_(std.clamp_min(1e-4).to(self.z_std.device, self.z_std.dtype))

    def normalise(self, z_raw: torch.Tensor) -> torch.Tensor:
        return ((z_raw - self.z_mean) / self.z_std.clamp_min(1e-4)).clamp(-5.0, 5.0)

    def denormalise(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm * self.z_std + self.z_mean

    def encode_text(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        """x: (B, text_dim, T), x_mask: (B, 1, T) -> (B, hidden_dim)."""
        h = F.gelu(self.pool_proj(x.transpose(1, 2)))  # (B, T, H)
        m = x_mask.squeeze(1).bool()  # (B, T)
        logits = self.pool_attn(h).squeeze(-1).masked_fill(~m, -1e4)
        w = torch.softmax(logits, dim=-1).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)
        log_len = torch.log(m.float().sum(dim=1).clamp_min(1.0)) * 20.0
        return pooled + self.len_emb(log_len)

    def forward_velocity(self, z_t: torch.Tensor, t: torch.Tensor, c_text: torch.Tensor) -> torch.Tensor:
        h = self.z_in(z_t) + c_text + self.t_emb(t)
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h)

    def compute_loss(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        z_target_norm: torch.Tensor,
        dim_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """OT-CFM loss predicting normalised z_target_norm (B, style_dim). `dim_mask` (B, style_dim) optional."""
        B = x.shape[0]
        device = x.device
        c_text = self.encode_text(x.detach(), x_mask)
        t = torch.rand(B, device=device)
        te = t.view(B, 1)
        z0 = torch.randn_like(z_target_norm)
        z_t = (1.0 - (1.0 - self.sigma_min) * te) * z0 + te * z_target_norm
        u = z_target_norm - (1.0 - self.sigma_min) * z0
        v = self.forward_velocity(z_t, t, c_text)
        err = (v - u) ** 2
        if dim_mask is not None:
            m = dim_mask.to(err.dtype)
            return (err * m).sum() / m.sum().clamp_min(1.0)
        return err.mean()

    @torch.inference_mode()
    def sample(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        n_steps: int = 8,
        temperature: float = 0.7,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample standardised delivery vector (B, style_dim) via Euler ODE integration."""
        B = x.shape[0]
        c_text = self.encode_text(x, x_mask)
        z = (torch.randn(B, self.style_dim, device=x.device) * temperature) if noise is None else (noise * temperature)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((B,), i * dt, device=x.device)
            z = z + dt * self.forward_velocity(z, t, c_text)
        return z.clamp(-4.0, 4.0)
