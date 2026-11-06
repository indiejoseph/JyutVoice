"""The semantic stream: how a sentence is said, as opposed to what is said.

The phone encoder (`TextEncoder`) keeps carrying only phone features; this stream reads the text units (a character, an English word, a mark) and produces, per unit,
a vector that conditions the duration sampler and ProsodyCFM (`ProsodyCFM(sem_dim=...)`, FiLM with zero-initialised weights so a warm-started model behaves
identically until training moves them) and a style vector for the whole sentence. Per-unit heads predict the measured prosody (energy, pitch, stretch, pause:
`jyutvoice.prosody.heatmap`) and the LLM labels (valence, arousal, emphasis: `jyutvoice.prosody.llm_labels`): they are the training signal that makes the vectors
carry meaning, and at inference the control surface (a unit's predicted energy can be overridden).

A small pre-LN transformer over unit embeddings; precomputed per-unit features (a frozen BERT's) can be added through a linear layer for the first experiments.
"""
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn

HEADS = ("energy", "pitch", "stretch", "pause", "valence", "arousal", "emphasis")


def sinusoidal_positions(length: int, dim: int, device=None) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[:, : dim // 2]
    return pe


class SemanticEncoder(nn.Module):
    """unit ids (B, U) -> {"unit": (B, U, d_model), "style": (B, style_dim), "heads": (B, U, len(HEADS))}.

    `feat_dim > 0` builds the encoder for precomputed per-unit features (B, U, feat_dim), which are then required."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 384,
        style_dim: int = 64,
        feat_dim: int = 0,
        p_dropout: float = 0.1,
    ):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, style_dim=style_dim, feat_dim=feat_dim, p_dropout=p_dropout)
        self.d_model, self.style_dim, self.feat_dim = d_model, style_dim, feat_dim
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.feat_proj = nn.Linear(feat_dim, d_model) if feat_dim else None
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, p_dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.style = nn.Linear(d_model, style_dim) if style_dim else None
        self.heads = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, len(HEADS)))

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, feats: Optional[torch.Tensor] = None):
        """`mask` (B, U) bool: True for real units."""
        x = self.embed(ids) * math.sqrt(self.d_model)
        if self.feat_proj is not None:
            if feats is None:
                raise ValueError("this SemanticEncoder was built for per-unit features (feat_dim > 0): pass `feats`")
            x = x + self.feat_proj(feats)
        x = x + sinusoidal_positions(ids.shape[1], self.d_model, ids.device)[None]
        h = self.norm(self.encoder(x, src_key_padding_mask=~mask))
        h = h * mask.unsqueeze(-1)
        m = mask.unsqueeze(-1).to(h.dtype)
        pooled = h.sum(1) / m.sum(1).clamp(min=1.0)
        style = self.style(pooled) if self.style is not None else h.new_zeros(h.shape[0], 0)
        return {"unit": h, "style": style, "heads": self.heads(h) * m}


def unit_to_frames(unit: torch.Tensor, unit_of_tok: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
    """(B, U, d) per-unit vectors -> (B, d, T_mel): every token takes its unit's vector (`unit_of_tok` (B, T_text)), every frame its token's (`attn` (B, T_text, T_mel))."""
    d = unit.shape[-1]
    per_token = unit.gather(1, unit_of_tok.long().unsqueeze(-1).expand(-1, -1, d))
    return torch.matmul(per_token.transpose(1, 2), attn.to(per_token.dtype))


def aux_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weights: Optional[Sequence[float]] = None) -> torch.Tensor:
    """Masked, channel-weighted mean squared error of the heads: (B, U, C) each. Only labelled entries count; with nothing labelled the loss is 0."""
    w = torch.ones(pred.shape[-1], device=pred.device) if weights is None else torch.as_tensor(weights, dtype=pred.dtype, device=pred.device)
    m = mask.to(pred.dtype)
    return (((pred - target) ** 2) * m * w).sum() / m.sum().clamp(min=1.0)
