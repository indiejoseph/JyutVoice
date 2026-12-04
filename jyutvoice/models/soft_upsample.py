"""Arm E3a Gaussian Soft Upsampling (Non-Attentive Tacotron style) replacing hard-repeat `attn @ mu_x`.

Given token encoder states `x` (B, C, T_text), encoder prior `mu_x` (B, F, T_text), and continuous
positive token durations `dur` (B, T_text) (summing to T_mel):
  1. Predicts per-token Gaussian range `sigma` (B, T_text) > 0 (clamped/softplus around each token's
     half-width so transitions blend smoothly across phone boundaries without smearing distant phones).
  2. Computes token centers `c_i = cumsum(dur_i) - 0.5 * dur_i` and soft normalized weights:
        W[b, t, i] = softmax_i( -0.5 * ((t + 0.5 - c_i) / sigma_i)^2 + mask_i )
     so every frame t is a convex combination of neighboring phone states (smooth coarticulation!).
  3. Also produces soft within-token relative position `tau_soft` (B, 1, T_mel) and soft token width
     `dur_soft` (B, 1, T_mel) for ProsodyCFM conditioning, with full differentiability through `dur`
     and `sigma`.

Zero padding leakage (masked tokens get -inf before softmax) and fast (~1.5 ms on CPU for 5 s audio).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianSoftUpsampler(nn.Module):
    def __init__(self, in_channels: int = 192, hidden_channels: int = 128, min_sigma: float = 0.35, max_sigma: float = 12.0):
        super().__init__()
        self.config = dict(in_channels=in_channels, hidden_channels=hidden_channels, min_sigma=min_sigma, max_sigma=max_sigma)
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)
        # Predicts a log-scale multiplier on each token's natural half-width (0.5 * dur), initialized near 0 -> sigma ≈ 0.5 * dur
        self.range_net = nn.Sequential(
            nn.Conv1d(in_channels + 1, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_channels, 1, kernel_size=1),
        )
        nn.init.zeros_(self.range_net[-1].weight)
        nn.init.zeros_(self.range_net[-1].bias)

    def forward(
        self,
        x_enc: torch.Tensor,
        mu_x: torch.Tensor,
        dur: torch.Tensor,
        x_mask: torch.Tensor,
        y_lengths: torch.Tensor = None,
    ):
        """
        Args:
            x_enc:     (B, C, T_text) encoder hidden states
            mu_x:      (B, F, T_text) encoder prior mean
            dur:       (B, T_text) positive continuous/integer token durations in frames (masked positions 0)
            x_mask:    (B, 1, T_text) float mask (1 valid, 0 pad)
            y_lengths: optional (B,) int frame lengths; defaults to round(dur.sum(-1)).clamp_min(1)
        Returns dict:
            mu_y:      (B, F, T_mel) softly upsampled prior
            h_text_y:  (B, C, T_mel) softly upsampled encoder states
            attn:      (B, T_text, T_mel) soft alignment weights (column sums == 1 on valid frames)
            tau:       (B, 1, T_mel) smooth within-token fractional position in [0, 1]
            dur_y:     (B, 1, T_mel) smooth frame-level token duration
            y_mask:    (B, 1, T_mel) float frame mask
            sigma:     (B, T_text) learned Gaussian widths
        """
        B, _, T_text = x_enc.shape
        device, dtype = x_enc.device, x_enc.dtype
        m = x_mask[:, 0].float()  # (B, T_text)
        dur_f = dur.float().clamp_min(0.0) * m

        if y_lengths is None:
            y_lengths = dur_f.sum(dim=-1).round().clamp_min(1).long()
        T_mel = int(y_lengths.max().item())
        y_mask = (torch.arange(T_mel, device=device)[None, :] < y_lengths[:, None]).float().unsqueeze(1)  # (B, 1, T_mel)

        # Learned per-token Gaussian width sigma around 0.5 * dur (in fp32 for sharp numerical stability)
        log_dur = torch.log(dur_f.clamp_min(0.5)).unsqueeze(1)  # (B, 1, T_text)
        rn_in = torch.cat([x_enc.float(), log_dur], dim=1) * x_mask.float()
        delta = self.range_net(rn_in).squeeze(1)  # (B, T_text)
        base_sigma = (0.5 * dur_f).clamp_min(self.min_sigma)
        sigma = (base_sigma * F.softplus(delta + 0.54132485)).clamp(self.min_sigma, self.max_sigma)  # softplus(0.5413)=1.0

        # Centers c_i = cumsum(dur_i) - 0.5 * dur_i
        cum = dur_f.cumsum(dim=-1)
        starts = cum - dur_f
        centers = cum - 0.5 * dur_f  # (B, T_text)

        # Frame grid t + 0.5 in [0.5, T_mel - 0.5]
        t_grid = torch.arange(T_mel, device=device, dtype=torch.float32)[None, None, :] + 0.5  # (1, 1, T_mel)
        dist = (t_grid - centers.unsqueeze(-1)) / sigma.unsqueeze(-1)  # (B, T_text, T_mel)
        logits = -0.5 * (dist ** 2)
        # Mask out padded or zero-duration tokens cleanly
        valid_tok = (m > 0.5) & (dur_f > 1e-4)  # (B, T_text)
        # Guard against an all-zero row (should never happen, fallback to token 0)
        any_valid = valid_tok.any(dim=-1, keepdim=True)
        valid_tok = torch.where(any_valid, valid_tok, F.one_hot(torch.zeros(B, dtype=torch.long, device=device), T_text).bool())
        logits = logits.masked_fill(~valid_tok.unsqueeze(-1), -1e9)
        attn = F.softmax(logits, dim=1) * y_mask  # (B, T_text, T_mel)

        # Softly upsample mu_x, x_enc, dur, and relative within-phone position tau
        mu_y = torch.matmul(mu_x.float(), attn).to(dtype) * y_mask.to(dtype)
        h_text_y = torch.matmul(x_enc.float(), attn).to(dtype) * y_mask.to(dtype)
        dur_y = torch.matmul(dur_f.clamp_min(1.0).unsqueeze(1), attn).to(dtype) * y_mask.to(dtype)

        # Smooth intra-token position: weighted average of ((t + 0.5 - start_i) / dur_i).clamp(0, 1)
        rel_pos = ((t_grid - starts.unsqueeze(-1)) / dur_f.clamp_min(1.0).unsqueeze(-1)).clamp(0.0, 1.0)
        tau = (attn * rel_pos).sum(dim=1, keepdim=True).to(dtype) * y_mask.to(dtype)

        return {
            "mu_y": mu_y,
            "h_text_y": h_text_y,
            "attn": attn.to(dtype),
            "tau": tau,
            "dur_y": dur_y,
            "y_mask": y_mask.to(dtype),
            "sigma": sigma,
        }
