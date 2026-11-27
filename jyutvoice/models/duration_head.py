"""Duration-aware residual head: the stage after the length expansion that sees the frame counts.

The text encoder runs before any duration exists, so its mean `mu_x` (one vector per token) is the same whatever counts the duration sampler draws, and the flow decoder
gets a step function of constants. A vowel that the sampler gives one frame too few (a 2-frame nucleus between 1-frame blanks) is then heard as the closer vowel
(docs/duration-prosody-review.md, sections 7 and 9). English systems solve this after the expansion, not in the encoder: Non-Attentive Tacotron concatenates the durations to
the encoder output and the index of every frame inside its token to the upsampled sequence. This head does the same, as a zero-initialised residual on the mean:

    mu_y' = mu_y + head(mu_y, h_text_y, per-frame duration features)

`mu_y` (B, 80, T_mel) is the encoder mean repeated for the counts, `h_text_y` (B, 192, T_mel) the encoder hidden state repeated likewise, and the features (B, N_FEATURES,
T_mel) come from `frame_features(counts)`: the position of the frame inside its token, the frames to the token's end, the log duration of this token and of its two neighbours.
The body is a stack of ConvNeXt blocks over the frames, so the neighbours' features (the blank before and after a vowel) are inside its receptive field.
The output layer starts at zero, so a freshly built head is the identity (the shipped model).
"""
import torch
import torch.nn as nn

from jyutvoice.models.flow_duration_predictor import ConvNeXt1DBlock

N_FEATURES = 6


def frame_features(counts: torch.Tensor) -> torch.Tensor:
    """(T_text,) integer frames per token -> (N_FEATURES, T_mel) float32, T_mel = counts.sum().

    0: tau, the frame's index inside its token over the token's frames (0 for the first frame); 1: log1p(index); 2: log1p(frames left in the token after this one);
    3, 4, 5: log of the frames of this token, of the previous token and of the next token (a missing neighbour or a token without frames counts as 1 frame)."""
    c = counts.long()
    n = int(c.sum())
    cf = c.clamp_min(1).float()
    prev = torch.cat([cf.new_ones(1), cf[:-1]])
    nxt = torch.cat([cf[1:], cf.new_ones(1)])
    tok = torch.repeat_interleave(torch.arange(len(c), device=c.device), c)
    start = torch.cumsum(c, 0) - c
    idx = (torch.arange(n, device=c.device) - start[tok]).float()
    dur = cf[tok]
    rev = dur - 1.0 - idx
    return torch.stack([idx / dur, torch.log1p(idx), torch.log1p(rev.clamp_min(0.0)), dur.log(), prev[tok].log(), nxt[tok].log()], dim=0)


class DurationResidualHead(nn.Module):
    def __init__(self, mu_channels: int = 80, text_channels: int = 192, hidden: int = 256, blocks: int = 4, kernel: int = 7, dropout: float = 0.1, use_feats: bool = True):
        super().__init__()
        self.use_feats = use_feats  # False: the duration features are zeroed, the control that sees the same inputs but not the counts
        self.config = dict(mu_channels=mu_channels, text_channels=text_channels, hidden=hidden, blocks=blocks, kernel=kernel, dropout=dropout, use_feats=use_feats)
        self.inp = nn.Conv1d(mu_channels + text_channels + N_FEATURES, hidden, 1)
        self.blocks = nn.ModuleList([ConvNeXt1DBlock(hidden, kernel_size=kernel, p_dropout=dropout) for _ in range(blocks)])
        self.norm = nn.GroupNorm(1, hidden)
        self.out = nn.Conv1d(hidden, mu_channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, mu_y: torch.Tensor, h_text_y: torch.Tensor, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """(B, 80, T), (B, 192, T), (B, N_FEATURES, T), (B, 1, T) -> mu_y' (B, 80, T)."""
        if not self.use_feats:
            feats = torch.zeros_like(feats)
        h = self.inp(torch.cat([mu_y, h_text_y, feats], dim=1)) * mask
        for blk in self.blocks:
            h = blk(h, mask)
        return (mu_y + self.out(self.norm(h))) * mask
