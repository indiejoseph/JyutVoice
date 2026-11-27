"""Contour conditioning for the flow decoder (docs/intmeanflow-decoder-plan.md, stage S2): three speaker-normalised RELATIVE channels per mel frame, [f0_rel (semitones), voiced (0 / 1), energy_rel (dB)]
(`scripts/build_s2_contours.py` makes them), added to the decoder's `mu` through a zero-initialised 1x1 projection. At initialisation the wrapped estimator is exactly the original one; an
all-zero contour is "no contour" (a real contour is never all zero: its energy channel is relative to a median and the voiced flag is 1 somewhere), so a model trained with contour dropout reproduces the
unconditioned behaviour when the channels are zero, and contour classifier-free guidance `v = v_uncond + w (v_cond - v_uncond)` is available.

The channels are scaled before the projection (`CONTOUR_SCALES`: 6 st, flag, 10 dB, so each lies in about [-2, 2]).

`hidden > 0` replaces the 1x1 projection by a small bias-free conv adapter (`ContourAdapter`, still exactly zero for a zero contour and at initialisation), and `freeze_backbone` keeps the wrapped estimator fixed
(and in eval mode), so that only the adapter learns: the unconditioned decoder is then the teacher's by construction (S2 variant b: fine-tuning the whole estimator on real mel drifted the register, tilt and level).
"""
import math

import torch
import torch.nn as nn

CONTOUR_SCALES = (6.0, 1.0, 10.0)
N_CONTOUR = 3


def scale_contour(contour):
    """(B, 3, T) raw channels (st, flag, dB) -> the projection's inputs, a float tensor of the same shape."""
    s = torch.tensor(CONTOUR_SCALES, dtype=contour.dtype, device=contour.device).view(1, N_CONTOUR, 1)
    return contour / s


class ContourAdapter(nn.Module):
    """Contour (B, 3, T) -> a (B, mu_channels, T) offset for `mu`: conv(k=5) - SiLU - conv(k=5) - SiLU - conv(1), all bias-free (so a zero input gives exactly zero, SiLU(0) = 0), the last one zero-initialised.
    `weight` is the last layer's weight (what the logs and the 1x1 projection's tests look at)."""

    def __init__(self, hidden, mu_channels=80, kernel=5):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(nn.Conv1d(N_CONTOUR, hidden, kernel, padding=pad, bias=False), nn.SiLU(), nn.Conv1d(hidden, hidden, kernel, padding=pad, bias=False), nn.SiLU(),
                                 nn.Conv1d(hidden, mu_channels, 1, bias=False))
        nn.init.zeros_(self.net[-1].weight)

    @property
    def weight(self):
        return self.net[-1].weight

    def forward(self, x):
        return self.net(x)


def hidden_from_state(state):
    """The adapter width of a ContourEstimator state dict: 0 for the 1x1 projection (`proj.weight`), else the first adapter layer's output channels."""
    if "proj.weight" in state:
        return 0
    return int(state["proj.net.0.weight"].shape[0])


def hidden_from_checkpoint(path):
    """`hidden_from_state` of a checkpoint file (an S2 `ckpt.pt` with a `model` entry, or a state dict)."""
    sd = torch.load(path, map_location="cpu")
    return hidden_from_state(sd["model"] if isinstance(sd, dict) and "model" in sd else sd)


class ContourEstimator(nn.Module):
    """A flow estimator (`ConditionalDecoder` / `CausalConditionalDecoder`) whose `mu` input gets `proj(contour)` added. `forward(x, mask, mu, t, spks, cond, contour=None, **kw)`;
    `contour` None (or zeros) leaves `mu` untouched. The projection has no bias, so a zero contour adds exactly nothing, and its weight starts at zero. `hidden` > 0: a `ContourAdapter` instead of the 1x1 conv.
    `freeze_backbone`: the estimator's weights do not train and it stays in eval mode (`train()` does not switch it on)."""

    def __init__(self, estimator, mu_channels=80, hidden=0, freeze_backbone=False):
        super().__init__()
        self.estimator = estimator
        if hidden > 0:
            self.proj = ContourAdapter(hidden, mu_channels)
        else:
            self.proj = nn.Conv1d(N_CONTOUR, mu_channels, 1, bias=False)
            nn.init.zeros_(self.proj.weight)
        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            self.estimator.requires_grad_(False)
            self.estimator.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.estimator.eval()
        return self

    def forward(self, x, mask, mu, t, spks=None, cond=None, contour=None, **kw):
        if contour is not None:
            mu = mu + self.proj(scale_contour(contour).to(mu.dtype)) * mask
        return self.estimator(x, mask, mu, t, spks, cond, **kw)

    def n_added_parameters(self):
        return sum(p.numel() for p in self.proj.parameters())


def guided_velocity_fn(estimator, mask, mu, spks, cond, contour, cfg=0.7, w_contour=1.0):
    """The S2 teacher's velocity. Branches per step: the conditional one (mu, contour, spks, cond), the unconditional one (everything zeroed, the contour too) and, when `w_contour != 1`, the conditional
    one with the contour zeroed. Contour guidance mixes the conditional branches, `v_c = v_nc + w_contour * (v_cc - v_nc)` (`w_contour` 1 = the plain conditional velocity, two evaluations per step as the
    original; 0 = the contour is ignored; above 1 = it is exaggerated), then the original CFG `(1 + cfg) * v_c - cfg * v_u`. With `contour` None this is the original guided velocity."""
    zero = torch.zeros_like(mu)
    branches = [(mu, contour, spks, cond), (zero, None if contour is None else torch.zeros_like(contour), torch.zeros_like(spks), torch.zeros_like(cond))]
    if contour is not None and w_contour != 1.0:
        branches.insert(1, (mu, torch.zeros_like(contour), spks, cond))
    k = len(branches)

    def v(z, tau):
        mus = torch.cat([b[0] for b in branches])
        ctr = None if contour is None else torch.cat([b[1] for b in branches])
        out = estimator(torch.cat([z] * k), torch.cat([mask] * k), mus, torch.cat([tau] * k), torch.cat([b[2] for b in branches]), torch.cat([b[3] for b in branches]), contour=ctr).chunk(k)
        v_c, v_u = out[0], out[-1]
        if k == 3:
            v_c = out[1] + w_contour * (out[0] - out[1])
        return (1.0 + cfg) * v_c - cfg * v_u

    return v


@torch.no_grad()
def sample(estimator, mu, mask, spks, contour, noise, n_steps=10, cfg=0.7, w_contour=1.0):
    """The decoder's Euler sampler (cosine time grid, as `ConditionalCFM.forward`) around `guided_velocity_fn`: mel (B, 80, T) from `noise` (B, 80, T). `contour` None = no contour."""
    t_span = 1 - torch.cos(torch.linspace(0, 1, n_steps + 1, device=mu.device, dtype=mu.dtype) * 0.5 * math.pi)
    v = guided_velocity_fn(estimator, mask, mu, spks, torch.zeros_like(mu), contour, cfg, w_contour)
    z = noise
    for k in range(n_steps):
        z = z + (t_span[k + 1] - t_span[k]) * v(z, t_span[k].expand(z.shape[0]))
    return z
