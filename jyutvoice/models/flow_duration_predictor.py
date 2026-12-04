import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,)
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device, dtype=x.dtype) * -emb)
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class ChannelNorm(nn.Module):
    """LayerNorm over the channels of every position of a (B, C, T) tensor: no statistic crosses time, so padded frames cannot shift the valid ones.
    Parameters `weight` / `bias` (C,), the names GroupNorm uses."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps
        self.dim = dim  # a plain int: the ONNX tracer cannot take the shape from x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.transpose(1, 2), (self.dim,), self.weight, self.bias, self.eps).transpose(1, 2)


def make_norm(norm: str, dim: int) -> nn.Module:
    """`group`: GroupNorm(1, C), over channels AND time, padding included (set C / set D); `channel`: ChannelNorm (docs/phase1-coupled-delivery.md 2a)."""
    if norm == "group":
        return nn.GroupNorm(1, dim)
    if norm == "channel":
        return ChannelNorm(dim)
    raise ValueError(f"norm must be 'group' or 'channel', got {norm!r}")


class ConvNeXt1DBlock(nn.Module):
    """1D ConvNeXt block with depthwise conv, a norm (see make_norm) and a point-wise MLP."""

    def __init__(self, dim: int, kernel_size: int = 7, dilation: int = 1, mlp_ratio: int = 4, p_dropout: float = 0.1, norm: str = "group"):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=padding, dilation=dilation, groups=dim
        )
        self.norm = make_norm(norm, dim)
        self.pwconv1 = nn.Conv1d(dim, dim * mlp_ratio, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv1d(dim * mlp_ratio, dim, kernel_size=1)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T), mask: (B, 1, T)
        residual = x
        x = self.dwconv(x * mask)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.pwconv2(x)
        return (residual + x) * mask




def clause_position(pause_mask: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
    """(B, T) position of every token inside its clause, 0 at the clause's first token and 1 at its last; pause tokens and padding get 0.
    Clauses are the runs of non-pause tokens between `pause_mask` tokens (punctuation and edge pads), so it needs no extra dataset column.
    Torch only (cummax / flip): the ONNX path computes it in numpy and feeds it as an input."""
    valid = x_mask[:, 0].bool()
    pause = pause_mask.bool() | ~valid
    B, T = pause.shape
    idx = torch.arange(T, device=pause.device).expand(B, T)
    start = torch.where(pause, idx, torch.full_like(idx, -1)).cummax(1).values + 1  # first token after the last pause at or before t
    nxt = torch.where(pause, idx, torch.full_like(idx, T)).flip(1).cummin(1).values.flip(1) - 1  # last token before the next pause at or after t
    span = (nxt - start).clamp_min(1).float()
    pos = ((idx - start).float() / span).clamp(0, 1)
    return torch.where(pause, torch.zeros_like(pos), pos)


class FlowDurationPredictor(nn.Module):
    """
    Conditional Flow Matching Duration Predictor with BERT, speaker, and phrase-level context.
    Models the distribution of log-durations: log(w) = log(frames).

    Phase 1 options (docs/phase1-coupled-delivery.md 2b), all off by default so set C / set D checkpoints load strictly and sample the same:
      norm            "group" (set C / D) or "channel" for the context blocks (and the coupled velocity net, which always uses "channel")
      velocity        "pointwise" (set C / D: every token's log duration is its own ODE) or "coupled": the noisy log durations go through
                      `n_vel_layers` ConvNeXt blocks and `n_vel_attn` RoPE self-attention layers at every step, so the draws of neighbouring tokens
                      (and of the whole sentence) are decided together
      pause_embed     a learned embedding of the pause mask (punctuation / edge tokens) added to the condition
      clause_pos      sinusoidal features of `clause_position` added to the condition
      latent_dim      a small per-utterance pace / pause latent z: posterior q(z | target log durations, pause mask) in training, a text prior
                      p(z | x) at inference (or z given), injected into the condition; KL(q || p) weighted by `kl_weight`
      aux_total_weight  L1 between the log total length of the one-step estimate w1 = w_t + (1 - t) v and the target's log total
    The new input layers are zero-initialised: a model built with them and loaded from an old checkpoint samples the same durations until trained.
    """

    def __init__(
        self,
        in_channels: int = 192,
        filter_channels: int = 256,
        n_layers: int = 4,
        kernel_size: int = 5,
        dilations=(1, 2, 4, 8),
        p_dropout: float = 0.1,
        bert_dim: int = 1024,
        spk_embed_dim: int = 192,
        sigma_min: float = 1e-4,
        cfg_dropout: float = 0.15,
        grad_scale: float = 0.1,
        infer_steps: int = 10,
        infer_cfg_scale: float = 1.5,
        infer_temperature: float = 1.0,
        norm: str = "group",
        velocity: str = "pointwise",
        n_vel_layers: int = 3,
        n_vel_attn: int = 1,
        vel_heads: int = 4,
        vel_mlp_ratio: int = 2,
        vel_channels: int = 128,
        pause_embed: bool = False,
        clause_pos: bool = False,
        clause_pos_dim: int = 16,
        latent_dim: int = 0,
        latent_dropout: float = 0.15,
        kl_weight: float = 0.0,
        kl_free_bits: float = 0.05,
        aux_total_weight: float = 0.0,
        style_dim: int = 0,
        style_dropout: float = 0.15,
    ):
        super().__init__()
        if velocity not in ("pointwise", "coupled", "ode"):
            raise ValueError(f"velocity must be 'pointwise', 'coupled', or 'ode', got {velocity!r}")
        self.infer_steps, self.infer_cfg_scale, self.infer_temperature = infer_steps, infer_cfg_scale, infer_temperature  # sampling defaults
        self.in_channels = in_channels
        self.filter_channels = filter_channels
        self.sigma_min = sigma_min
        self.cfg_dropout = cfg_dropout
        self.grad_scale = grad_scale
        self.velocity = velocity
        self.latent_dim = latent_dim
        self.latent_dropout = latent_dropout
        self.kl_weight, self.kl_free_bits, self.aux_total_weight = kl_weight, kl_free_bits, aux_total_weight
        self.clause_pos_dim = clause_pos_dim
        self.style_dim = style_dim
        self.style_dropout = style_dropout
        self.last_losses = {}

        # Feature projections
        self.x_proj = nn.Conv1d(in_channels, filter_channels, 1)

        if bert_dim > 0:
            self.bert_proj = nn.Sequential(
                nn.LayerNorm(bert_dim, elementwise_affine=False),
                nn.Linear(bert_dim, filter_channels, bias=False),
            )
        else:
            self.bert_proj = None

        if spk_embed_dim > 0:
            self.spk_proj = nn.Linear(spk_embed_dim, filter_channels)
        else:
            self.spk_proj = None

        self.pause_emb = nn.Embedding(2, filter_channels) if pause_embed else None
        self.clause_proj = nn.Linear(clause_pos_dim, filter_channels) if clause_pos else None
        if latent_dim > 0:
            # posterior from the target durations only (log duration, pause flag), so z holds pace / pause choices, not text or speaker
            self.post_net = nn.Sequential(nn.Conv1d(2, 64, 3, padding=1), nn.GELU(), nn.Conv1d(64, 64, 3, padding=1), nn.GELU())
            self.post_out = nn.Linear(128, 2 * latent_dim)
            self.prior_net = nn.Linear(in_channels, 2 * latent_dim)  # from the masked mean of the text states
            self.latent_proj = nn.Linear(latent_dim, filter_channels)
        else:
            self.post_net = self.post_out = self.prior_net = self.latent_proj = None
        for layer in (self.pause_emb, self.clause_proj, self.latent_proj, self.prior_net):
            if layer is not None:
                nn.init.zeros_(layer.weight)
                if getattr(layer, "bias", None) is not None:
                    nn.init.zeros_(layer.bias)

        # Time step embedding
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(filter_channels),
            nn.Linear(filter_channels, filter_channels),
            nn.GELU(),
            nn.Linear(filter_channels, filter_channels),
        )

        # Context backbone (dilated ConvNeXt blocks for wide receptive field across sentence;
        # when velocity == "ode", these blocks run INSIDE forward_velocity on the noisy state with ChannelNorm + AdaLN)
        block_norm = "channel" if velocity == "ode" else norm
        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            d = dilations[i % len(dilations)]
            self.blocks.append(
                ConvNeXt1DBlock(
                    dim=filter_channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    mlp_ratio=4,
                    p_dropout=p_dropout,
                    norm=block_norm,
                )
            )

        if style_dim > 0:
            self.style_proj = nn.Linear(style_dim, filter_channels, bias=False)
            nn.init.zeros_(self.style_proj.weight)
        else:
            self.style_proj = None

        # Velocity net for Flow Matching
        self.dur_in_proj = nn.Conv1d(1, filter_channels, 1)
        self.time_proj = nn.Linear(filter_channels, filter_channels)
        self.ode_ada = None
        self._ode_attn_after = {}
        if velocity == "coupled":  # runs at every ODE step, so it works at a narrower width (`vel_channels`) to stay inside the CPU budget
            vc = vel_channels
            self.vel_in = nn.Conv1d(filter_channels, vc, 1)
            self.vel_blocks = nn.ModuleList(
                ConvNeXt1DBlock(vc, kernel_size, dilations[i % len(dilations)], vel_mlp_ratio, p_dropout, norm="channel") for i in range(n_vel_layers)
            )
            self.vel_attn_norm = nn.ModuleList(ChannelNorm(vc) for _ in range(n_vel_attn))
            from jyutvoice.models.text_encoder import MultiHeadAttention

            self.vel_attn = nn.ModuleList(MultiHeadAttention(vc, vc, vel_heads, p_dropout=p_dropout) for _ in range(n_vel_attn))
        elif velocity == "ode":
            vc = filter_channels
            self.vel_in = self.vel_blocks = None
            self.ode_ada = nn.ModuleList(nn.Linear(filter_channels, 2 * filter_channels) for _ in range(n_layers))
            for ada in self.ode_ada:
                nn.init.zeros_(ada.weight)
                nn.init.zeros_(ada.bias)
            if n_vel_attn > 0:
                from jyutvoice.models.text_encoder import MultiHeadAttention

                self.vel_attn_norm = nn.ModuleList(ChannelNorm(vc) for _ in range(n_vel_attn))
                self.vel_attn = nn.ModuleList(MultiHeadAttention(vc, vc, vel_heads, p_dropout=p_dropout) for _ in range(n_vel_attn))
                # Evenly place RoPE self-attention after blocks (e.g. blocks 1 and 3 for n_layers=4, n_vel_attn=2)
                stride = max(1, n_layers // n_vel_attn)
                for k in range(n_vel_attn):
                    pos = min(n_layers - 1, (k + 1) * stride - 1)
                    self._ode_attn_after[pos] = k
            else:
                self.vel_attn_norm = self.vel_attn = None
        else:
            vc = filter_channels
            self.vel_in = self.vel_blocks = self.vel_attn_norm = self.vel_attn = None
        self.out_proj = nn.Sequential(
            make_norm("channel" if (norm == "channel" or velocity in ("coupled", "ode")) else "group", vc),
            nn.GELU(),
            nn.Conv1d(vc, 1, 1),
        )
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    # ---- per-utterance pace / pause latent ----
    def _masked_mean(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return (h * m).sum(-1) / m.sum(-1).clamp_min(1.0)

    def prior(self, x: torch.Tensor, x_mask: torch.Tensor):
        """(mean, log variance) of p(z | text), each (B, latent_dim)."""
        mu, logvar = self.prior_net(self._masked_mean(x, x_mask)).chunk(2, dim=-1)
        return mu, logvar.clamp(-8.0, 4.0)  # bounded: exp() in the KL and in sampling cannot overflow

    def posterior(self, logw: torch.Tensor, pause_mask: torch.Tensor, x_mask: torch.Tensor):
        """(mean, log variance) of q(z | target log durations, pause mask): speech tokens and pause tokens pooled separately."""
        p = pause_mask.to(logw.dtype).unsqueeze(1) * x_mask
        conv1, act1, conv2, act2 = self.post_net
        h = act1(conv1(torch.cat([logw, p], dim=1) * x_mask)) * x_mask  # masked between the convs: conv1's bias on padding must not reach the last valid token
        h = act2(conv2(h)) * x_mask
        s = x_mask - p
        mu, logvar = self.post_out(torch.cat([self._masked_mean(h, s), self._masked_mean(h, p)], dim=-1)).chunk(2, dim=-1)
        return mu, logvar.clamp(-8.0, 4.0)

    def sample_prior(self, x, x_mask, temperature: float = 1.0):
        mu, logvar = self.prior(x, x_mask)
        return mu + temperature * torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def extract_cond(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        bert: torch.Tensor = None,
        g: torch.Tensor = None,
        pause_mask: torch.Tensor = None,
        clause_pos: torch.Tensor = None,
        z: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Fused conditioning vector: (B, filter_channels, T). `pause_mask` (B, T) bool, `clause_pos` (B, T) in [0, 1], `z` (B, latent_dim): used only by a
        model built with the matching option.
        """
        if self.grad_scale < 1.0:
            x = x * self.grad_scale + x.detach() * (1.0 - self.grad_scale)

        cond = self.x_proj(x)

        if bert is not None and self.bert_proj is not None:
            # bert: (B, T, bert_dim) -> (B, filter_channels, T)
            b = self.bert_proj(bert.to(x.dtype)).transpose(1, 2)
            cond = cond + b

        if g is not None and self.spk_proj is not None:
            # g: (B, spk_embed_dim) -> (B, filter_channels, 1)
            s = self.spk_proj(g).unsqueeze(-1)
            cond = cond + s

        if pause_mask is not None and self.pause_emb is not None:
            cond = cond + self.pause_emb(pause_mask.long()).transpose(1, 2)

        if clause_pos is not None and self.clause_proj is not None:
            cond = cond + self.clause_proj(SinusoidalPosEmb(self.clause_pos_dim)(clause_pos.reshape(-1).to(x.dtype) * 100.0).view(
                *clause_pos.shape, self.clause_pos_dim)).transpose(1, 2)  # fmt: skip

        if z is not None and self.latent_proj is not None:
            cond = cond + self.latent_proj(z.to(x.dtype)).unsqueeze(-1)

        cond = cond * x_mask
        if self.velocity != "ode":
            for block in self.blocks:
                cond = block(cond, x_mask)

        return cond

    def forward_velocity(
        self,
        w_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        x_mask: torch.Tensor,
        style_z: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Predicts d(w_t)/dt given w_t (B, 1, T), time t (B,), and condition (B, C, T).
        """
        h_w = self.dur_in_proj(w_t)
        t_emb = self.time_emb(t)  # (B, C)
        if style_z is not None and self.style_proj is not None:
            t_emb = t_emb + self.style_proj(style_z.to(t_emb.dtype))
        h_t = self.time_proj(t_emb).unsqueeze(-1)  # (B, C, 1)

        h = (h_w + cond + h_t) * x_mask
        if self.velocity == "ode":
            attn_mask = (x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)) if self.vel_attn is not None else None
            for idx, (block, ada) in enumerate(zip(self.blocks, self.ode_ada)):
                scale, shift = ada(t_emb).unsqueeze(-1).chunk(2, dim=1)
                h = (h * (1.0 + scale) + shift) * x_mask
                h = block(h, x_mask)
                if idx in self._ode_attn_after:
                    k = self._ode_attn_after[idx]
                    y = self.vel_attn_norm[k](h) * x_mask
                    h = (h + self.vel_attn[k](y, y, attn_mask)) * x_mask
        elif self.vel_blocks is not None:
            h = self.vel_in(h) * x_mask
            for block in self.vel_blocks:
                h = block(h, x_mask)
            attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)  # (B, 1, T, T)
            for norm, attn in zip(self.vel_attn_norm, self.vel_attn):
                y = norm(h) * x_mask
                h = (h + attn(y, y, attn_mask)) * x_mask
        v = self.out_proj(h) * x_mask
        return v

    def compute_loss(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        target_dur: torch.Tensor,
        x_lengths: torch.Tensor,
        bert: torch.Tensor = None,
        g: torch.Tensor = None,
        token_weight: torch.Tensor = None,
        pause_mask: torch.Tensor = None,
        clause_pos: torch.Tensor = None,
        latent: str = "posterior",
        style_z: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        `latent` (latent models only): "posterior" (training: z ~ q(z | target durations)) or "prior" (z ~ p(z | text), what inference does; for validation).
        OT-Flow Matching loss over log-durations (`token_weight` (B, T): per-token weight, 0 drops a token from the loss):
        target_dur: (B, 1, T) integer frame counts from MAS (>= 1)
        Plus `aux_total_weight` * aux total-length L1 and `kl_weight` * KL of the latent (when built with them); the terms are left in `last_losses`.
        """
        B, _, T = x.shape
        device = x.device

        # Target in log domain
        target_logw = torch.log(target_dur.float().clamp_min(1.0)) * x_mask

        z, kl = None, None
        if self.latent_dim > 0:
            if pause_mask is None:
                pause_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
            q_mu, q_logvar = self.posterior(target_logw, pause_mask, x_mask)
            p_mu, p_logvar = self.prior(x.detach(), x_mask)
            if latent == "prior":
                z = p_mu + torch.exp(0.5 * p_logvar) * torch.randn_like(p_mu)
            elif latent == "posterior":
                z = q_mu + torch.exp(0.5 * q_logvar) * torch.randn_like(q_mu)
            else:
                raise ValueError(f"latent must be 'posterior' or 'prior', got {latent!r}")
            kl_d = 0.5 * (p_logvar - q_logvar + (torch.exp(q_logvar) + (q_mu - p_mu) ** 2) / torch.exp(p_logvar) - 1.0)  # (B, latent_dim)
            kl = kl_d.mean(0).clamp_min(self.kl_free_bits).sum()
            if self.training and self.latent_dropout > 0:
                z = z * (torch.rand(B, 1, device=device) >= self.latent_dropout).to(z.dtype)

        # Condition extraction
        cond = self.extract_cond(x, x_mask, bert=bert, g=g, pause_mask=pause_mask, clause_pos=clause_pos, z=z)

        # Classifier-Free Guidance dropout during training
        cfg_mask = torch.ones(B, 1, 1, device=device)
        if self.cfg_dropout > 0.0 and self.training:
            cfg_mask = (torch.rand(B, 1, 1, device=device) >= self.cfg_dropout).float()
            cond = cond * cfg_mask

        if style_z is not None and self.training and self.style_dropout > 0.0:
            style_z = style_z * (torch.rand(B, 1, device=device) >= self.style_dropout).to(style_z.dtype)
        if style_z is not None:
            style_z = style_z * cfg_mask.view(B, 1).to(style_z.dtype)

        # Sample time t ~ U(0, 1)
        t = torch.rand(B, device=device)
        t_expand = t.view(B, 1, 1)

        # Standard normal noise as prior w_0
        w_0 = torch.randn_like(target_logw) * x_mask

        # Flow path: w_t = (1 - (1 - sigma_min) * t) * w_0 + t * target_logw
        w_t = (1.0 - (1.0 - self.sigma_min) * t_expand) * w_0 + t_expand * target_logw
        # Target vector field: u = target_logw - (1 - sigma_min) * w_0
        u = (target_logw - (1.0 - self.sigma_min) * w_0) * x_mask

        # Predict vector field
        pred_v = self.forward_velocity(w_t, t, cond, x_mask, style_z=style_z)

        # Duration loss: weighted by valid token lengths
        if token_weight is None:
            loss = torch.sum((pred_v - u) ** 2) / torch.sum(x_lengths).clamp_min(1.0)
        else:
            w = token_weight.unsqueeze(1).to(pred_v.dtype) * x_mask
            loss = torch.sum(((pred_v - u) ** 2) * w) / torch.sum(w).clamp_min(1.0)
        if self.aux_total_weight == 0.0 and kl is None:
            return loss
        self.last_losses = {"flow": float(loss)}
        total = loss
        if self.aux_total_weight > 0.0:
            w1 = (w_t + (1.0 - t_expand) * pred_v).clamp(-4.0, 7.0)  # one-step estimate of the target log durations (bounded: no exp overflow)
            log_tot = torch.logsumexp(torch.where(x_mask.bool(), w1, torch.full_like(w1, -1e9)), dim=-1).squeeze(1)
            log_tgt = torch.log(target_dur.float().clamp_min(1.0).mul(x_mask).sum((1, 2)))
            # weighted by t (the estimate is poor near the noise end); rows whose condition was dropped (CFG) cannot know the length: left out
            wt = t * cfg_mask.view(B)
            aux = (wt * (log_tot - log_tgt).abs()).sum() / wt.sum().clamp_min(1e-6)
            self.last_losses["aux_total"] = float(aux)
            total = total + self.aux_total_weight * aux
        if kl is not None:
            self.last_losses["kl"] = float(kl)
            total = total + self.kl_weight * kl
        return total

    def sample(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        noise: torch.Tensor,
        bert: torch.Tensor = None,
        g: torch.Tensor = None,
        pause_mask: torch.Tensor = None,
        clause_pos: torch.Tensor = None,
        z: torch.Tensor = None,
        n_steps: int = None,
        cfg_scale: float = None,
        style_z: torch.Tensor = None,
    ) -> torch.Tensor:
        """Euler integration from the given `noise` (B, 1, T) (already scaled by the temperature): (B, 1, T) log durations."""
        n_steps = self.infer_steps if n_steps is None else n_steps
        cfg_scale = self.infer_cfg_scale if cfg_scale is None else cfg_scale
        B = x.shape[0]
        cond = self.extract_cond(x, x_mask, bert=bert, g=g, pause_mask=pause_mask, clause_pos=clause_pos, z=z)
        cond_null = torch.zeros_like(cond) if cfg_scale > 0.0 else None
        style_null = torch.zeros_like(style_z) if (cfg_scale > 0.0 and style_z is not None) else None
        w = noise * x_mask
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((B,), i * dt, device=x.device)
            v = self.forward_velocity(w, t, cond, x_mask, style_z=style_z)
            if cfg_scale > 0.0:
                v = (1.0 + cfg_scale) * v - cfg_scale * self.forward_velocity(w, t, cond_null, x_mask, style_z=style_null)
            w = w + dt * v
        return w * x_mask

    @torch.inference_mode()
    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        bert: torch.Tensor = None,
        g: torch.Tensor = None,
        n_steps: int = None,
        cfg_scale: float = None,
        temperature: float = None,
        pause_mask: torch.Tensor = None,
        clause_pos: torch.Tensor = None,
        z: torch.Tensor = None,
        z_temperature: float = 1.0,
        style_z: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Samples log-durations via Euler integration:
        Returns: (B, 1, T) predicted log-durations. A latent model with no `z` draws it from the text prior at `z_temperature`.
        """
        B, _, T = x.shape
        temperature = self.infer_temperature if temperature is None else temperature
        # Sample prior w_0 (drawn first, so a model without the latent draws exactly what set C / D drew)
        noise = torch.randn(B, 1, T, device=x.device) * temperature * x_mask
        if self.latent_dim > 0 and z is None:
            z = self.sample_prior(x, x_mask, z_temperature)
        return self.sample(x, x_mask, noise, bert=bert, g=g, pause_mask=pause_mask, clause_pos=clause_pos, z=z, n_steps=n_steps, cfg_scale=cfg_scale, style_z=style_z)
