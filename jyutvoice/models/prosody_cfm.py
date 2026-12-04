import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from jyutvoice.models.flow_duration_predictor import ChannelNorm, SinusoidalPosEmb, ConvNeXt1DBlock, make_norm
from jyutvoice.flow.contour import CONTOUR_SCALES, N_CONTOUR

EXPR_SCALE = 3.0  # semitones: the contour head's expressiveness scalar (utterance F0 sd) is fed as sd / 3


MARK_CLASSES = 6  # 0 no punctuation ahead, 1 comma, 2 full stop, 3 question mark, 4 exclamation mark, 5 other (… ' -)
PUNCT_CLASS = {",": 1, ".": 2, "?": 3, "!": 4, "…": 5, "'": 5, "-": 5}
MARK_MAX_DIST = 250  # frames (5 s): farther than this (or no mark ahead) counts as 250


def mark_class_table(symbols) -> torch.Tensor:
    """(n_symbols,) long: the punctuation class (see MARK_CLASSES) of every symbol id, 0 for everything that is not punctuation."""
    return torch.tensor([PUNCT_CLASS.get(s, 0) for s in symbols], dtype=torch.long)


def mark_features(x: torch.Tensor, attn: torch.Tensor, class_of_id: torch.Tensor):
    """What punctuation is coming up, for every frame: the class of the next punctuation token at or after the frame's own token, and the frames until that token starts.

    x: (B, T_text) symbol ids (blanks included, as fed to the encoder); attn: (B, [1,] T_text, T_mel) 0/1 alignment; class_of_id: from `mark_class_table`.
    Returns mark_y (B, T_mel) long (0: none ahead) and dist_y (B, 1, T_mel) float frames (inside the mark's own frames 0, capped at MARK_MAX_DIST).
    """
    a = attn.squeeze(1) if attn.dim() == 4 else attn
    B, T, Ty = a.shape
    cls = class_of_id.to(x.device)[x]  # (B, T_text)
    idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
    cand = torch.where(cls > 0, idx, torch.full_like(idx, T))
    nxt = torch.flip(torch.cummin(torch.flip(cand, [1]), dim=1).values, [1])  # index of the next mark token (T: none)
    has = nxt < T
    nxt_c = nxt.clamp(max=T - 1)
    nxt_cls = torch.where(has, cls.gather(1, nxt_c), torch.zeros_like(cls))
    dur = a.sum(-1)
    start = dur.cumsum(-1) - dur  # first frame of every token
    start_next = start.gather(1, nxt_c)
    tok = a.argmax(1)  # (B, T_mel): the token of every frame
    frames = torch.arange(Ty, device=x.device).unsqueeze(0)
    dist = (start_next.gather(1, tok) - frames).clamp(0, MARK_MAX_DIST).float()
    dist = torch.where(has.gather(1, tok), dist, torch.full_like(dist, float(MARK_MAX_DIST)))
    return nxt_cls.gather(1, tok), dist.unsqueeze(1)


class ProsodyCFM(nn.Module):
    """
    Frame-Level Conditional Flow Matching Prosody Generator at 50 Hz.
    Generates dynamic `decoder_h` trajectories from expanded phoneme + BERT + intra-phone fractional positions.

    `contour=True` adds the contour head (docs/intmeanflow-decoder-plan.md section 2, jyutvoice/prosody/contour_head.py): a separate branch that samples the three relative contour channels the S2 / S3
    decoder takes (f0_rel, voiced, energy_rel, in the decoder's scaled units) in the same Euler loop as `decoder_h`. It sees the text-encoder states, the position inside the phone, the punctuation
    features, the pause flag and the position inside the clause, and an optional target expressiveness (the utterance's F0 sd in semitones, dropout-able), and NOT the speaker vector `g`: the x-vector
    carries a flat-voice pitch prior that would flatten the sampled contour. All its parameters are named `ctr_*`; without it the model, its state dict and its random stream are what they were.
    """

    def __init__(
        self,
        in_channels: int = 80,
        text_channels: int = 192,
        hidden_channels: int = 256,
        n_blocks: int = 6,
        kernel_size: int = 7,
        dilations=(1, 2, 4, 1, 2, 4),
        p_dropout: float = 0.1,
        spk_embed_dim: int = 192,
        sigma_min: float = 1e-4,
        cfg_dropout: float = 0.15,
        residual: bool = False,
        use_mark: bool = False,
        sem_dim: int = 0,
        sem_dropout: float = 0.1,
        norm: str = "group",
        velocity: str = "pointwise",
        n_vel_blocks: int = 2,
        vel_channels: int = 128,
        contour: bool = False,
        ctr_hidden: int = 128,
        ctr_blocks: int = 3,
        ctr_vel_blocks: int = 2,
        ctr_expr_dropout: float = 0.3,
        n_ode_attn: int = 2,
        ode_heads: int = 4,
        style_dim: int = 0,
        style_dropout: float = 0.15,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.residual = residual  # True: the flow generates decoder_h - mu_y (the detail the encoder's average misses) and `forward` adds mu_y back
        self.hidden_channels = hidden_channels
        self.sigma_min = sigma_min
        self.cfg_dropout = cfg_dropout
        self.sem_dim = sem_dim  # > 0: per-frame semantic vectors (B, sem_dim, T_mel) from the semantic stream modulate the condition, FiLM style (`sem_y`)
        self.sem_dropout = sem_dropout  # in training, the share of the batch whose semantic vectors are zeroed, so the model also works without them
        self.velocity = velocity
        self.style_dim = style_dim
        self.style_dropout = style_dropout

        # Target decoder_h projection and condition projections
        self.target_proj = nn.Conv1d(in_channels, hidden_channels, 1)
        self.mu_proj = nn.Conv1d(in_channels, hidden_channels, 1)
        self.text_proj = nn.Conv1d(text_channels, hidden_channels, 1)

        # Intra-phone fractional position and duration embeddings
        self.tau_emb = nn.Sequential(
            SinusoidalPosEmb(64),
            nn.Linear(64, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.dur_emb = nn.Sequential(
            SinusoidalPosEmb(64),
            nn.Linear(64, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, hidden_channels),
        )

        self.use_mark = use_mark  # True: every frame also gets the class of the next punctuation mark and the frames until it (`mark_features`)
        if use_mark:
            self.mark_emb = nn.Embedding(MARK_CLASSES, hidden_channels)
            self.dist_emb = nn.Sequential(
                SinusoidalPosEmb(64),
                nn.Linear(64, hidden_channels),
                nn.GELU(),
                nn.Linear(hidden_channels, hidden_channels),
            )

        if spk_embed_dim > 0:
            self.spk_proj = nn.Linear(spk_embed_dim, hidden_channels)
        else:
            self.spk_proj = None

        if sem_dim > 0:  # scale and shift of the condition; no bias and zero weights: a zero input, or a new model, is exactly the model without it
            self.sem_film = nn.Conv1d(sem_dim, 2 * hidden_channels, 1, bias=False)
            nn.init.zeros_(self.sem_film.weight)

        # Time step embedding
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(hidden_channels),
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, hidden_channels),
        )

        # 50 Hz frame-level ConvNeXt backbone (when velocity == "ode", runs INSIDE forward_velocity on h_t with ChannelNorm + AdaLN + RoPE attention)
        block_norm = "channel" if velocity == "ode" else norm
        self.blocks = nn.ModuleList()
        for i in range(n_blocks):
            d = dilations[i % len(dilations)]
            self.blocks.append(
                ConvNeXt1DBlock(
                    dim=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    mlp_ratio=4,
                    p_dropout=p_dropout,
                    norm=block_norm,
                )
            )

        if style_dim > 0:
            self.style_proj = nn.Linear(style_dim, hidden_channels, bias=False)
            nn.init.zeros_(self.style_proj.weight)
        else:
            self.style_proj = None

        # Velocity: "pointwise" (set C / D: every frame is its own ODE), "coupled" (light narrow add-on), or "ode" (Fix #1: full backbone + RoPE attention inside ODE step)
        if velocity not in ("pointwise", "coupled", "ode"):
            raise ValueError(f"velocity must be 'pointwise', 'coupled', or 'ode', got {velocity!r}")
        self.ode_ada = None
        self.ode_attn_norm = None
        self.ode_attn = None
        self._ode_attn_after = {}
        if velocity == "coupled":
            vc = vel_channels
            self.vel_in = nn.Conv1d(hidden_channels, vc, 1)
            self.vel_blocks = nn.ModuleList(
                ConvNeXt1DBlock(vc, kernel_size, dilations[i % len(dilations)], 2, p_dropout, norm="channel") for i in range(n_vel_blocks)
            )
        elif velocity == "ode":
            vc = hidden_channels
            self.vel_in = self.vel_blocks = None
            self.ode_ada = nn.ModuleList(nn.Linear(hidden_channels, 2 * hidden_channels) for _ in range(n_blocks))
            for ada in self.ode_ada:
                nn.init.zeros_(ada.weight)
                nn.init.zeros_(ada.bias)
            if n_ode_attn > 0:
                from jyutvoice.models.text_encoder import MultiHeadAttention

                self.ode_attn_norm = nn.ModuleList(ChannelNorm(vc) for _ in range(n_ode_attn))
                self.ode_attn = nn.ModuleList(MultiHeadAttention(vc, vc, ode_heads, p_dropout=p_dropout) for _ in range(n_ode_attn))
                stride = max(1, n_blocks // n_ode_attn)
                for k in range(n_ode_attn):
                    pos = min(n_blocks - 1, (k + 1) * stride - 1)
                    self._ode_attn_after[pos] = k
        else:
            vc = hidden_channels
            self.vel_in = self.vel_blocks = None
        self.out_proj = nn.Sequential(
            make_norm("channel" if (norm == "channel" or velocity in ("coupled", "ode")) else "group", vc),
            nn.GELU(),
            nn.Conv1d(vc, in_channels, 1),
        )
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

        self.contour = bool(contour)
        self.ctr_expr_dropout = ctr_expr_dropout  # in training, the share of rows whose expressiveness target is hidden from the head
        if self.contour:
            H = ctr_hidden
            emb = lambda d_in: nn.Sequential(SinusoidalPosEmb(d_in), nn.Linear(d_in, H), nn.GELU(), nn.Linear(H, H))  # noqa: E731
            self.ctr_text_proj = nn.Conv1d(text_channels, H, 1)
            self.ctr_tau_emb = emb(64)
            self.ctr_dur_emb = emb(64)
            self.ctr_pause_emb = nn.Embedding(2, H)
            self.ctr_clause_emb = nn.Sequential(SinusoidalPosEmb(16), nn.Linear(16, H))
            self.ctr_expr_proj = nn.Linear(1, H, bias=False)  # no bias: a zero target adds exactly nothing (the "no target" mode)
            if use_mark:
                self.ctr_mark_emb = nn.Embedding(MARK_CLASSES, H)
                self.ctr_dist_emb = emb(64)
            self.ctr_blocks = nn.ModuleList(ConvNeXt1DBlock(H, kernel_size, dilations[i % len(dilations)], 4, p_dropout, norm="channel") for i in range(ctr_blocks))
            self.ctr_in = nn.Conv1d(N_CONTOUR, H, 1)
            self.ctr_time_emb = emb(H)
            self.ctr_vel = nn.ModuleList(ConvNeXt1DBlock(H, kernel_size, dilations[i % len(dilations)], 2, p_dropout, norm="channel") for i in range(ctr_vel_blocks))
            self.ctr_out = nn.Sequential(make_norm("channel", H), nn.GELU(), nn.Conv1d(H, N_CONTOUR, 1))
            nn.init.zeros_(self.ctr_out[-1].weight)
            nn.init.zeros_(self.ctr_out[-1].bias)

    @staticmethod
    def compute_fractional_pos(attn: torch.Tensor):
        """
        attn: (B, 1, T_text, T_mel) or (B, T_text, T_mel) binary alignment matrix.
        Returns:
            tau: (B, 1, T_mel) fractional position within phone in [0, 1)
            dur: (B, 1, T_mel) total duration of phone in frames
        """
        if attn.dim() == 4:
            a = attn.squeeze(1)  # (B, T_text, T_mel)
        else:
            a = attn

        # Cumulative frame count per token:
        intra_tok = (torch.cumsum(a, dim=-1) - 1.0) * a  # (B, T_text, T_mel)
        intra_frame = intra_tok.sum(dim=1, keepdim=True).clamp_min(0.0)  # (B, 1, T_mel)

        # Total duration of phone for each frame:
        dur_tok = a.sum(dim=-1, keepdim=True)  # (B, T_text, 1)
        dur = torch.matmul(a.transpose(1, 2), dur_tok).transpose(1, 2).clamp_min(1.0)  # (B, 1, T_mel)

        tau = (intra_frame / dur).clamp(0.0, 1.0)
        return tau, dur

    def extract_cond(
        self,
        mu_y: torch.Tensor,
        h_text_y: torch.Tensor,
        tau: torch.Tensor,
        dur: torch.Tensor,
        y_mask: torch.Tensor,
        g: torch.Tensor = None,
        mark_y: torch.Tensor = None,
        dist_y: torch.Tensor = None,
        sem_y: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        mu_y: (B, 80, T_mel)
        h_text_y: (B, C, T_mel)
        tau: (B, 1, T_mel)
        dur: (B, 1, T_mel)
        y_mask: (B, 1, T_mel)
        g: (B, spk_dim)
        sem_y: (B, sem_dim, T_mel) semantic vectors, or None for no semantic conditioning
        """
        B, _, T = mu_y.shape

        cond = self.mu_proj(mu_y) + self.text_proj(h_text_y)

        # Intra-phone sinusoidal features
        tau_flat = tau.squeeze(1).reshape(-1)  # (B * T,)
        dur_log = torch.log(dur.squeeze(1).reshape(-1).clamp_min(1.0))  # (B * T,)

        tau_features = self.tau_emb(tau_flat).view(B, T, -1).transpose(1, 2)
        dur_features = self.dur_emb(dur_log).view(B, T, -1).transpose(1, 2)

        cond = cond + tau_features + dur_features

        if self.use_mark:
            if mark_y is None or dist_y is None:
                raise ValueError("this ProsodyCFM uses punctuation (use_mark=True): pass mark_y and dist_y from mark_features()")
            cond = cond + self.mark_emb(mark_y).transpose(1, 2)
            dist_log = torch.log1p(dist_y.squeeze(1).reshape(-1)) * 20.0  # frames -> a range the sinusoids resolve
            cond = cond + self.dist_emb(dist_log).view(B, T, -1).transpose(1, 2)

        if g is not None and self.spk_proj is not None:
            s = self.spk_proj(g).unsqueeze(-1)
            cond = cond + s

        if self.sem_dim > 0 and sem_y is not None:
            gamma, beta = self.sem_film(sem_y).chunk(2, dim=1)
            cond = cond * (1.0 + gamma) + beta

        cond = cond * y_mask
        if self.velocity != "ode":
            for block in self.blocks:
                cond = block(cond, y_mask)

        return cond

    def forward_velocity(
        self,
        h_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        y_mask: torch.Tensor,
        style_z: torch.Tensor = None,
    ) -> torch.Tensor:
        x_in = self.target_proj(h_t)
        t_vec = self.time_emb(t)  # (B, C)
        if style_z is not None and self.style_proj is not None:
            t_vec = t_vec + self.style_proj(style_z.to(t_vec.dtype))
        t_emb = t_vec.unsqueeze(-1)  # (B, C, 1)
        h = (x_in + cond + t_emb) * y_mask
        if self.velocity == "ode":
            attn_mask = (y_mask.unsqueeze(2) * y_mask.unsqueeze(-1)) if self.ode_attn is not None else None
            for idx, (block, ada) in enumerate(zip(self.blocks, self.ode_ada)):
                scale, shift = ada(t_vec).unsqueeze(-1).chunk(2, dim=1)
                h = (h * (1.0 + scale) + shift) * y_mask
                h = block(h, y_mask)
                if idx in self._ode_attn_after:
                    k = self._ode_attn_after[idx]
                    y = self.ode_attn_norm[k](h) * y_mask
                    h = (h + self.ode_attn[k](y, y, attn_mask)) * y_mask
        elif self.vel_blocks is not None:
            h = self.vel_in(h) * y_mask
            for block in self.vel_blocks:
                h = block(h, y_mask)
        v = self.out_proj(h) * y_mask
        return v

    def ctr_extract_cond(
        self,
        h_text_y: torch.Tensor,
        tau: torch.Tensor,
        dur: torch.Tensor,
        y_mask: torch.Tensor,
        mark_y: torch.Tensor = None,
        dist_y: torch.Tensor = None,
        pause_y: torch.Tensor = None,
        clause_y: torch.Tensor = None,
        expr: torch.Tensor = None,
    ) -> torch.Tensor:
        """The contour head's condition (B, ctr_hidden, T_mel): text states, position in the phone, phone length, punctuation features, pause flag, position in the clause and the
        expressiveness target (B,) in semitones (None or 0 = no target). There is no speaker input."""
        B, _, T = h_text_y.shape
        cond = self.ctr_text_proj(h_text_y)
        cond = cond + self.ctr_tau_emb(tau.squeeze(1).reshape(-1)).view(B, T, -1).transpose(1, 2)
        cond = cond + self.ctr_dur_emb(torch.log(dur.squeeze(1).reshape(-1).clamp_min(1.0))).view(B, T, -1).transpose(1, 2)
        if self.use_mark:
            if mark_y is None or dist_y is None:
                raise ValueError("this ProsodyCFM uses punctuation (use_mark=True): pass mark_y and dist_y from mark_features()")
            cond = cond + self.ctr_mark_emb(mark_y).transpose(1, 2)
            cond = cond + self.ctr_dist_emb(torch.log1p(dist_y.squeeze(1).reshape(-1)) * 20.0).view(B, T, -1).transpose(1, 2)
        if pause_y is not None:
            cond = cond + self.ctr_pause_emb((pause_y.squeeze(1) > 0.5).long()).transpose(1, 2)
        if clause_y is not None:
            cond = cond + self.ctr_clause_emb(clause_y.reshape(-1).to(cond.dtype) * 100.0).view(B, T, -1).transpose(1, 2)
        if expr is not None:
            cond = cond + self.ctr_expr_proj((expr.to(cond.dtype) / EXPR_SCALE).view(B, 1)).unsqueeze(-1)
        cond = cond * y_mask
        for block in self.ctr_blocks:
            cond = block(cond, y_mask)
        return cond

    def ctr_velocity(self, c_t: torch.Tensor, t: torch.Tensor, ctr_cond: torch.Tensor, y_mask: torch.Tensor) -> torch.Tensor:
        """Velocity of the contour flow (B, 3, T_mel) at the noisy state `c_t` (the scaled contour channels): coupled, like the light decoder_h velocity (narrow ConvNeXt blocks at every step)."""
        h = (self.ctr_in(c_t) + ctr_cond + self.ctr_time_emb(t).unsqueeze(-1)) * y_mask
        for block in self.ctr_vel:
            h = block(h, y_mask)
        return self.ctr_out(h) * y_mask

    def ctr_loss(self, ctr, ctr_ok, h_text_y, tau, dur, y_mask, mark_y=None, dist_y=None, pause_y=None, clause_y=None, expr=None):
        """Flow-matching loss of the contour channels. ctr (B, 3, T_mel) raw units (st, flag, dB), ctr_ok (B,) bool: rows without a contour (no audio) are left out; the loss is a mean over the
        frames of the rows that have one. In training the expressiveness target is hidden from a `ctr_expr_dropout` share of the rows."""
        B = ctr.shape[0]
        device = ctr.device
        scales = torch.tensor(CONTOUR_SCALES, dtype=ctr.dtype, device=device).view(1, N_CONTOUR, 1)
        c1 = ctr / scales * y_mask
        if expr is not None and self.training and self.ctr_expr_dropout > 0.0:
            expr = expr * (torch.rand(B, device=device) >= self.ctr_expr_dropout).to(expr.dtype)
        cond = self.ctr_extract_cond(h_text_y, tau, dur, y_mask, mark_y=mark_y, dist_y=dist_y, pause_y=pause_y, clause_y=clause_y, expr=expr)
        t = torch.rand(B, device=device)
        te = t.view(B, 1, 1)
        c0 = torch.randn_like(c1) * y_mask
        c_t = (1.0 - (1.0 - self.sigma_min) * te) * c0 + te * c1
        u = (c1 - (1.0 - self.sigma_min) * c0) * y_mask
        v = self.ctr_velocity(c_t, t, cond, y_mask)
        w = y_mask * ctr_ok.view(B, 1, 1).to(y_mask.dtype)
        return torch.sum(((v - u) * w) ** 2) / (torch.sum(w).clamp_min(1.0) * N_CONTOUR)

    def compute_loss(
        self,
        decoder_h: torch.Tensor,
        mu_y: torch.Tensor,
        h_text_y: torch.Tensor,
        attn: torch.Tensor,
        y_mask: torch.Tensor,
        y_lengths: torch.Tensor,
        g: torch.Tensor = None,
        prior_weight: torch.Tensor = None,
        mark_y: torch.Tensor = None,
        dist_y: torch.Tensor = None,
        sem_y: torch.Tensor = None,
        *,
        ctr: torch.Tensor = None,
        ctr_ok: torch.Tensor = None,
        expr: torch.Tensor = None,
        pause_y: torch.Tensor = None,
        clause_y: torch.Tensor = None,
        ctr_weight: float = 1.0,
        h_weight: float = 1.0,
        return_parts: bool = False,
        style_z: torch.Tensor = None,
    ):
        """
        Optimal-Transport Flow Matching Loss matching generated frames to true decoder_h.
        decoder_h: (B, 80, T_mel)
        mu_y: (B, 80, T_mel)
        h_text_y: (B, C, T_mel)

        With the contour head (`contour=True`) and `ctr` (B, 3, T_mel, raw units) the loss also has the contour part, `ctr_weight` times the flow-matching loss of the contour channels over the rows
        flagged in `ctr_ok` (B,) (rows without audio have no contour); `expr` (B,) is the expressiveness target in semitones (0 = none), `pause_y` / `clause_y` the frame features of
        `jyutvoice.prosody.contour_head.frame_pause_features`. `h_weight` 0 leaves the decoder_h flow out altogether (training the head on a frozen model). `return_parts` returns
        (loss, {"h": ..., "ctr": ...}) instead of the loss. Without `ctr` the result is the decoder_h loss, as it always was.
        """
        B, C, T = decoder_h.shape
        device = decoder_h.device

        tau, dur = self.compute_fractional_pos(attn)
        if h_weight == 0.0:
            h_loss = decoder_h.new_zeros(())
        else:
            if sem_y is not None and self.training and self.sem_dropout > 0.0:
                sem_y = sem_y * (torch.rand(B, 1, 1, device=device) >= self.sem_dropout).to(sem_y.dtype)
            cond = self.extract_cond(mu_y, h_text_y, tau, dur, y_mask, g=g, mark_y=mark_y, dist_y=dist_y, sem_y=sem_y)

            # CFG dropout
            cfg_mask = torch.ones(B, 1, 1, device=device)
            if self.cfg_dropout > 0.0 and self.training:
                cfg_mask = (torch.rand(B, 1, 1, device=device) >= self.cfg_dropout).float()
                cond = cond * cfg_mask

            if style_z is not None and self.training and self.style_dropout > 0.0:
                style_z = style_z * (torch.rand(B, 1, device=device) >= self.style_dropout).to(style_z.dtype)
            if style_z is not None:
                style_z = style_z * cfg_mask.view(B, 1).to(style_z.dtype)

            # Time t ~ U(0, 1)
            t = torch.rand(B, device=device)
            t_expand = t.view(B, 1, 1)

            # Prior noise: standard normal (or initialized around mu_y)
            h_0 = torch.randn_like(decoder_h) * y_mask
            h_1 = (decoder_h - mu_y if self.residual else decoder_h) * y_mask

            h_t = (1.0 - (1.0 - self.sigma_min) * t_expand) * h_0 + t_expand * h_1
            u = (h_1 - (1.0 - self.sigma_min) * h_0) * y_mask

            pred_v = self.forward_velocity(h_t, t, cond, y_mask, style_z=style_z)

            # Loss with optional sample prior_weight
            sample_mask = y_mask if prior_weight is None else y_mask * prior_weight.view(-1, 1, 1).to(y_mask.dtype)
            diff = (pred_v - u) * sample_mask
            h_loss = torch.sum(diff ** 2) / (torch.sum(sample_mask).clamp_min(1.0) * C)

        if ctr is None or not self.contour:
            return (h_weight * h_loss, {"h": h_loss, "ctr": h_loss.new_zeros(())}) if return_parts else h_weight * h_loss
        if ctr_ok is None:
            ctr_ok = torch.ones(B, dtype=torch.bool, device=device)
        c_loss = self.ctr_loss(ctr, ctr_ok, h_text_y, tau, dur, y_mask, mark_y=mark_y, dist_y=dist_y, pause_y=pause_y, clause_y=clause_y, expr=expr)
        loss = h_weight * h_loss + ctr_weight * c_loss
        return (loss, {"h": h_loss, "ctr": ctr_weight * c_loss}) if return_parts else loss

    @torch.inference_mode()
    def sample(
        self,
        mu_y: torch.Tensor,
        h_text_y: torch.Tensor,
        attn: torch.Tensor,
        y_mask: torch.Tensor,
        g: torch.Tensor = None,
        n_steps: int = 10,
        cfg_scale: float = 0.0,
        temperature: float = 0.5,
        mark_y: torch.Tensor = None,
        dist_y: torch.Tensor = None,
        sem_y: torch.Tensor = None,
        pause_y: torch.Tensor = None,
        clause_y: torch.Tensor = None,
        expr: torch.Tensor = None,
        ctr_temperature: float = 1.0,
        style_z: torch.Tensor = None,
    ):
        """
        Reverse Euler flow integration: (decoder_h (B, 80, T_mel), contour (B, 3, T_mel) in the decoder's scaled units, or None for a model without the head).

        The two flows share the time grid and the loop and nothing else: the contour branch has no speaker input and does not see the decoder_h state. Its noise is drawn after decoder_h's, so
        decoder_h is the same sample with or without the head. Turn the contour into the decoder's input with `jyutvoice.prosody.contour_head.contour_for_decoder`. `expr` (B,) = target F0 sd in semitones.

        The defaults are the settings chosen by listening and scoring (noise temperature 0.5, no guidance, 10 Euler steps): guidance above 0 inflates the
        movement of the features (std ratio 1.13 at 0.5), temperature 1.0 adds pronunciation errors for no gain in the pitch statistics.
        """
        B, C, T = mu_y.shape
        device = mu_y.device

        tau, dur = self.compute_fractional_pos(attn)
        cond = self.extract_cond(mu_y, h_text_y, tau, dur, y_mask, g=g, mark_y=mark_y, dist_y=dist_y, sem_y=sem_y)

        if cfg_scale > 0.0:
            cond_null = torch.zeros_like(cond)
            style_null = torch.zeros_like(style_z) if style_z is not None else None
        else:
            cond_null = None
            style_null = None

        h = torch.randn(B, self.in_channels, T, device=device) * temperature * y_mask
        c = ctr_cond = None
        if self.contour:
            ctr_cond = self.ctr_extract_cond(h_text_y, tau, dur, y_mask, mark_y=mark_y, dist_y=dist_y, pause_y=pause_y, clause_y=clause_y, expr=expr)
            c = torch.randn(B, N_CONTOUR, T, device=device) * ctr_temperature * y_mask

        dt = 1.0 / n_steps
        for i in range(n_steps):
            t_val = i * dt
            t = torch.full((B,), t_val, device=device)

            v_cond = self.forward_velocity(h, t, cond, y_mask, style_z=style_z)
            if cfg_scale > 0.0:
                v_null = self.forward_velocity(h, t, cond_null, y_mask, style_z=style_null)
                v = (1.0 + cfg_scale) * v_cond - cfg_scale * v_null
            else:
                v = v_cond

            h = h + dt * v
            if c is not None:
                c = c + dt * self.ctr_velocity(c, t, ctr_cond, y_mask)

        if self.residual:
            h = h + mu_y
        return h * y_mask, (None if c is None else c * y_mask)

    @torch.inference_mode()
    def forward(
        self,
        mu_y: torch.Tensor,
        h_text_y: torch.Tensor,
        attn: torch.Tensor,
        y_mask: torch.Tensor,
        g: torch.Tensor = None,
        n_steps: int = 10,
        cfg_scale: float = 0.0,
        temperature: float = 0.5,
        mark_y: torch.Tensor = None,
        dist_y: torch.Tensor = None,
        sem_y: torch.Tensor = None,
        pause_y: torch.Tensor = None,
        clause_y: torch.Tensor = None,
        expr: torch.Tensor = None,
        ctr_temperature: float = 1.0,
        style_z: torch.Tensor = None,
    ) -> torch.Tensor:
        """Dynamic 50 Hz decoder_h (B, 80, T_mel): `sample` without the contour (use `sample` for both). Defaults as in `sample`."""
        return self.sample(mu_y, h_text_y, attn, y_mask, g=g, n_steps=n_steps, cfg_scale=cfg_scale, temperature=temperature, mark_y=mark_y, dist_y=dist_y, sem_y=sem_y,
                           pause_y=pause_y, clause_y=clause_y, expr=expr, ctr_temperature=ctr_temperature, style_z=style_z)[0]  # fmt: skip
