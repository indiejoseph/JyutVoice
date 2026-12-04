"""from https://github.com/jaywalnut310/glow-tts"""

import math

import torch
import torch.nn as nn  # pylint: disable=consider-using-from-import
from einops import rearrange
from jyutvoice.utils.common import sequence_mask


class LayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-4):
        super().__init__()
        self.channels = channels
        self.eps = eps

        self.gamma = torch.nn.Parameter(torch.ones(channels))
        self.beta = torch.nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        n_dims = len(x.shape)
        mean = torch.mean(x, 1, keepdim=True)
        variance = torch.mean((x - mean) ** 2, 1, keepdim=True)

        x = (x - mean) * torch.rsqrt(variance + self.eps)

        shape = [1, -1] + [1] * (n_dims - 2)
        x = x * self.gamma.view(*shape) + self.beta.view(*shape)
        return x


class ConvReluNorm(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        kernel_size,
        n_layers,
        p_dropout,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.n_layers = n_layers
        self.p_dropout = p_dropout

        self.conv_layers = torch.nn.ModuleList()
        self.norm_layers = torch.nn.ModuleList()
        self.conv_layers.append(
            torch.nn.Conv1d(
                in_channels, hidden_channels, kernel_size, padding=kernel_size // 2
            )
        )
        self.norm_layers.append(LayerNorm(hidden_channels))
        self.relu_drop = torch.nn.Sequential(
            torch.nn.ReLU(), torch.nn.Dropout(p_dropout)
        )
        for _ in range(n_layers - 1):
            self.conv_layers.append(
                torch.nn.Conv1d(
                    hidden_channels,
                    hidden_channels,
                    kernel_size,
                    padding=kernel_size // 2,
                )
            )
            self.norm_layers.append(LayerNorm(hidden_channels))
        self.proj = torch.nn.Conv1d(hidden_channels, out_channels, 1)
        self.proj.weight.data.zero_()
        self.proj.bias.data.zero_()

    def forward(self, x, x_mask):
        x_org = x
        for i in range(self.n_layers):
            x = self.conv_layers[i](x * x_mask)
            x = self.norm_layers[i](x)
            x = self.relu_drop(x)
        x = x_org + self.proj(x)
        return x * x_mask


class RotaryPositionalEmbeddings(nn.Module):
    """
    ## RoPE module

    Rotary encoding transforms pairs of features by rotating in the 2D plane.
    That is, it organizes the $d$ features as $\frac{d}{2}$ pairs.
    Each pair can be considered a coordinate in a 2D plane, and the encoding will rotate it
    by an angle depending on the position of the token.
    """

    def __init__(self, d: int, base: int = 10_000):
        r"""
        * `d` is the number of features $d$
        * `base` is the constant used for calculating $\Theta$
        """
        super().__init__()

        self.base = base
        self.d = int(d)
        self.cos_cached = None
        self.sin_cached = None

    def _build_cache(self, x: torch.Tensor):
        r"""
        Cache $\cos$ and $\sin$ values
        """
        # Return if cache is already built
        if self.cos_cached is not None and x.shape[0] <= self.cos_cached.shape[0]:
            return

        # Get sequence length
        seq_len = x.shape[0]

        # $\Theta = {\theta_i = 10000^{-\frac{2(i-1)}{d}}, i \in [1, 2, ..., \frac{d}{2}]}$
        theta = 1.0 / (self.base ** (torch.arange(0, self.d, 2).float() / self.d)).to(
            x.device
        )

        # Create position indexes `[0, 1, ..., seq_len - 1]`
        seq_idx = torch.arange(seq_len, device=x.device).float().to(x.device)

        # Calculate the product of position index and $\theta_i$
        idx_theta = torch.einsum("n,d->nd", seq_idx, theta)

        # Concatenate so that for row $m$ we have
        # $[m \theta_0, m \theta_1, ..., m \theta_{\frac{d}{2}}, m \theta_0, m \theta_1, ..., m \theta_{\frac{d}{2}}]$
        idx_theta2 = torch.cat([idx_theta, idx_theta], dim=1)

        # Cache them
        self.cos_cached = idx_theta2.cos()[:, None, None, :]
        self.sin_cached = idx_theta2.sin()[:, None, None, :]

    def _neg_half(self, x: torch.Tensor):
        # $\frac{d}{2}$
        d_2 = self.d // 2

        # Calculate $[-x^{(\frac{d}{2} + 1)}, -x^{(\frac{d}{2} + 2)}, ..., -x^{(d)}, x^{(1)}, x^{(2)}, ..., x^{(\frac{d}{2})}]$
        return torch.cat([-x[:, :, :, d_2:], x[:, :, :, :d_2]], dim=-1)

    def to(self, *args, **kwargs):
        """Override to() to invalidate cache when moving to different device"""
        super().to(*args, **kwargs)
        # Invalidate cache when device changes
        self.cos_cached = None
        self.sin_cached = None
        return self

    def forward(self, x: torch.Tensor):
        """
        * `x` is the Tensor at the head of a key or a query with shape `[seq_len, batch_size, n_heads, d]`
        """
        # Cache $\cos$ and $\sin$ values
        x = rearrange(x, "b h t d -> t b h d")

        self._build_cache(x)

        # Split the features, we can choose to apply rotary embeddings only to a partial set of features.
        x_rope, x_pass = x[..., : self.d], x[..., self.d :]

        # Calculate
        # $[-x^{(\frac{d}{2} + 1)}, -x^{(\frac{d}{2} + 2)}, ..., -x^{(d)}, x^{(1)}, x^{(2)}, ..., x^{(\frac{d}{2})}]$
        neg_half_x = self._neg_half(x_rope)

        x_rope = (x_rope * self.cos_cached[: x.shape[0]]) + (
            neg_half_x * self.sin_cached[: x.shape[0]]
        )

        return rearrange(torch.cat((x_rope, x_pass), dim=-1), "t b h d -> b h t d")


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels,
        out_channels,
        n_heads,
        heads_share=True,
        p_dropout=0.0,
        proximal_bias=False,
        proximal_init=False,
    ):
        super().__init__()
        assert channels % n_heads == 0

        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.heads_share = heads_share
        self.proximal_bias = proximal_bias
        self.p_dropout = p_dropout
        self.attn = None

        self.k_channels = channels // n_heads
        self.conv_q = torch.nn.Conv1d(channels, channels, 1)
        self.conv_k = torch.nn.Conv1d(channels, channels, 1)
        self.conv_v = torch.nn.Conv1d(channels, channels, 1)

        # from https://nn.labml.ai/transformers/rope/index.html
        self.query_rotary_pe = RotaryPositionalEmbeddings(self.k_channels * 0.5)
        self.key_rotary_pe = RotaryPositionalEmbeddings(self.k_channels * 0.5)

        self.conv_o = torch.nn.Conv1d(channels, out_channels, 1)
        self.drop = torch.nn.Dropout(p_dropout)

        torch.nn.init.xavier_uniform_(self.conv_q.weight)
        torch.nn.init.xavier_uniform_(self.conv_k.weight)
        if proximal_init:
            self.conv_k.weight.data.copy_(self.conv_q.weight.data)
            self.conv_k.bias.data.copy_(self.conv_q.bias.data)
        torch.nn.init.xavier_uniform_(self.conv_v.weight)

    def forward(self, x, c, attn_mask=None):
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)

        x, self.attn = self.attention(q, k, v, mask=attn_mask)

        x = self.conv_o(x)
        return x

    def attention(self, query, key, value, mask=None):
        b, d, t_s, t_t = (*key.size(), query.size(2))
        query = rearrange(query, "b (h c) t-> b h t c", h=self.n_heads)
        key = rearrange(key, "b (h c) t-> b h t c", h=self.n_heads)
        value = rearrange(value, "b (h c) t-> b h t c", h=self.n_heads)

        query = self.query_rotary_pe(query)
        key = self.key_rotary_pe(key)

        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.k_channels)

        if self.proximal_bias:
            assert t_s == t_t, "Proximal bias is only available for self-attention."
            scores = scores + self._attention_bias_proximal(t_s).to(
                device=scores.device, dtype=scores.dtype
            )
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        p_attn = torch.nn.functional.softmax(scores, dim=-1)
        p_attn = self.drop(p_attn)
        output = torch.matmul(p_attn, value)
        output = output.transpose(2, 3).contiguous().view(b, d, t_t)
        return output, p_attn

    @staticmethod
    def _attention_bias_proximal(length):
        r = torch.arange(length, dtype=torch.float32)
        diff = torch.unsqueeze(r, 0) - torch.unsqueeze(r, 1)
        return torch.unsqueeze(torch.unsqueeze(-torch.log1p(torch.abs(diff)), 0), 0)


class FFN(nn.Module):
    def __init__(
        self, in_channels, out_channels, filter_channels, kernel_size, p_dropout=0.0
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout

        self.conv_1 = torch.nn.Conv1d(
            in_channels, filter_channels, kernel_size, padding=kernel_size // 2
        )
        self.conv_2 = torch.nn.Conv1d(
            filter_channels, out_channels, kernel_size, padding=kernel_size // 2
        )
        self.drop = torch.nn.Dropout(p_dropout)

    def forward(self, x, x_mask):
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        return x * x_mask


class Encoder(nn.Module):
    def __init__(
        self,
        hidden_channels,
        filter_channels,
        n_heads,
        n_layers,
        kernel_size=1,
        p_dropout=0.0,
        **kwargs,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.cond_layer_idx = self.n_layers
        if "gin_channels" in kwargs:
            self.gin_channels = kwargs["gin_channels"]
            if self.gin_channels != 0:
                self.spk_emb_linear = nn.Linear(self.gin_channels, self.hidden_channels)
                # vits2 says 3rd block, so idx is 2 by default
                self.cond_layer_idx = (
                    kwargs["cond_layer_idx"] if "cond_layer_idx" in kwargs else 2
                )
                assert (
                    self.cond_layer_idx < self.n_layers
                ), "cond_layer_idx should be less than n_layers"

        self.drop = torch.nn.Dropout(p_dropout)
        self.attn_layers = torch.nn.ModuleList()
        self.norm_layers_1 = torch.nn.ModuleList()
        self.ffn_layers = torch.nn.ModuleList()
        self.norm_layers_2 = torch.nn.ModuleList()
        for _ in range(self.n_layers):
            self.attn_layers.append(
                MultiHeadAttention(
                    hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout
                )
            )
            self.norm_layers_1.append(LayerNorm(hidden_channels))
            self.ffn_layers.append(
                FFN(
                    hidden_channels,
                    hidden_channels,
                    filter_channels,
                    kernel_size,
                    p_dropout=p_dropout,
                )
            )
            self.norm_layers_2.append(LayerNorm(hidden_channels))

    def forward(self, x, x_mask, g=None):
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask

        if g is not None and self.gin_channels != 0:
            B, _, T = x.size()
            g = self.spk_emb_linear(g)
            g = g.unsqueeze(-1).expand(B, self.hidden_channels, T)

        for i in range(self.n_layers):
            if i == self.cond_layer_idx and g is not None:
                x = x + g
                x = x * x_mask
            y = self.attn_layers[i](x, x, attn_mask)
            y = self.drop(y)
            x = self.norm_layers_1[i](x + y)
            y = self.ffn_layers[i](x, x_mask)
            y = self.drop(y)
            x = self.norm_layers_2[i](x + y)
        x = x * x_mask
        return x


class TextEncoder(nn.Module):
    def __init__(
        self,
        encoder_type,
        encoder_params,
        n_vocab,
        n_lang,  # 0: Cantonese, 1: Mandarin, 2: English
        n_tone=11,  # PAD + 6 Cantonese tones + 4 English stress ids (jyutvoice/text/english/stress.py)
        bert_dim=0,  # width of the per-phone BERT features (jyutvoice.text.bert_align); 0 = no BERT input
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.bert_dim = bert_dim
        self.n_vocab = n_vocab
        self.n_feats = encoder_params.n_feats
        self.n_channels = encoder_params.n_channels
        self.filter_channels = encoder_params.filter_channels
        self.n_heads = encoder_params.n_heads
        self.n_layers = encoder_params.n_layers
        self.kernel_size = encoder_params.kernel_size
        self.p_dropout = encoder_params.p_dropout
        self.gin_channels = encoder_params.gin_channels

        # token-level embeddings
        self.emb = nn.Embedding(n_vocab, self.n_channels)
        nn.init.normal_(self.emb.weight, 0.0, self.n_channels**-0.5)

        # language embedding (we'll pool to global later)
        self.lang_emb = nn.Embedding(n_lang, self.n_channels)
        nn.init.normal_(self.lang_emb.weight, 0.0, self.n_channels**-0.5)

        self.tone_emb = nn.Embedding(n_tone, self.n_channels)
        nn.init.normal_(self.tone_emb.weight, 0.0, self.n_channels**-0.5)

        self.word_pos_emb = nn.Embedding(5, self.n_channels)  # Word positions [0=pad/punct, 1=B, 2=M, 3=E, 4=S]
        nn.init.normal_(self.word_pos_emb.weight, 0.0, self.n_channels**-0.5)

        self.syllable_pos = nn.Embedding(4, self.n_channels)  # Syllable positions [0-3]
        nn.init.normal_(self.syllable_pos.weight, 0.0, self.n_channels**-0.5)

        if bert_dim > 0:
            # Parameter-free LayerNorm and a bias-free Linear, so a row of zeros (a sample without BERT features) adds exactly nothing.
            # The weight starts at zero: the model begins as the one without BERT and a checkpoint trained without it can be fine-tuned.
            self.bert_proj = nn.Sequential(
                nn.LayerNorm(bert_dim, elementwise_affine=False),
                nn.Linear(bert_dim, self.n_channels, bias=False),
            )
            nn.init.zeros_(self.bert_proj[1].weight)

        if encoder_params.prenet:
            self.prenet = ConvReluNorm(
                self.n_channels,
                self.n_channels,
                self.n_channels,
                kernel_size=5,
                n_layers=3,
                p_dropout=0.5,
            )
        else:
            self.prenet = lambda x, x_mask: x

        self.encoder = Encoder(
            self.n_channels,
            self.filter_channels,
            self.n_heads,
            self.n_layers,
            self.kernel_size,
            self.p_dropout,
            gin_channels=self.gin_channels,
        )
        self.proj = nn.Conv1d(self.n_channels, self.n_feats, 1)
        # Smart initialization: set proj to output distribution close to target decoder_h
        # This significantly speeds up convergence in early training
        # Values computed from training dataset statistics
        decoder_h_mean = -0.005856  # Mean of decoder_h across dataset
        decoder_h_std = 0.420318  # Std of decoder_h across dataset

        # Initialize bias to target mean (helps with centering)
        nn.init.constant_(self.proj.bias, decoder_h_mean)

        # Initialize weight to target std (helps with scaling)
        # Formula: init_scale = target_std / sqrt(input_channels)
        input_norm = math.sqrt(self.n_channels)
        init_scale = decoder_h_std / input_norm
        nn.init.normal_(self.proj.weight, mean=0, std=init_scale)

    def output_size(self):
        return self.n_channels

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # A checkpoint from before English stress had tone ids of its own (7 rows: pad + 6 Cantonese tones) loads into the larger table: its rows are
        # kept, the new ones keep their initialisation.
        # The same for the symbol table when event tokens were appended (97 -> 102 rows, docs/control-tags.md).
        for name, table in (("tone_emb", self.tone_emb), ("emb", self.emb), ("word_pos_emb", self.word_pos_emb)):
            key = prefix + name + ".weight"
            w = state_dict.get(key)
            if w is not None and w.shape[0] < table.num_embeddings and w.shape[1:] == table.weight.shape[1:]:
                if name == "word_pos_emb" and w.shape[0] == 4 and table.num_embeddings == 5:
                    # Single-char words (4=S) used to share Begin (1=B): warm-start row 4 from row 1.
                    extra = w[1:2].clone()
                else:
                    extra = table.weight.detach()[w.shape[0] :].to(w.dtype)
                state_dict[key] = torch.cat([w, extra])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x, x_lengths, lang, tone, word_pos, syllable_pos, g, bert=None):
        """
        x: (B, T) input token IDs
        x_lengths: (B,) input lengths
        lang: (B, T) language IDs per token
        tone: (B, T) tone IDs per token
        word_pos: (B, T) word position IDs per token
        syllable_pos: (B, T) syllable position IDs per token
        g: (B, C_spk) global speaker embedding
        bert: (B, T, bert_dim) BERT features repeated onto the phone positions (jyutvoice.text.bert_align.expand_to_phones, with the
            same blanks as `x`); zeros where a sample has none. Optional: without it the encoder runs as if there were no BERT.
        """

        # --- token-level phoneme features (NO lang added here) ---
        x = (
            self.emb(x)
            + self.tone_emb(tone)
            + self.lang_emb(lang)
            + self.word_pos_emb(word_pos)
            + self.syllable_pos(syllable_pos)
        ) * math.sqrt(
            self.n_channels
        )  # (B, T, C)

        if bert is not None:
            if self.bert_dim == 0:
                raise ValueError("BERT features were given to an encoder built with bert_dim=0")
            x = x + self.bert_proj(bert.to(x.dtype))

        # (B, T, C) -> (B, C, T)
        x = x.transpose(1, 2)

        # mask: (B, 1, T)
        x_mask = sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)

        # prenet on phoneme channels
        x = self.prenet(x, x_mask)  # (B, C, T)

        # encoder
        x = self.encoder(x, x_mask, g=g)
        mu = self.proj(x) * x_mask  # (B, n_feats, T)

        return x, mu, x_mask


if __name__ == "__main__":
    from omegaconf import DictConfig

    text_encoder = TextEncoder(
        encoder_type="RoPE Encoder",
        encoder_params=DictConfig(
            {
                "n_feats": 80,
                "n_channels": 192,
                "filter_channels": 768,
                "filter_channels_dp": 256,
                "n_heads": 2,
                "n_layers": 6,
                "kernel_size": 3,
                "p_dropout": 0.1,
                "prenet": True,
                "gin_channels": 192,
            }
        ),
        n_vocab=38,  # 49
        n_lang=3,
        n_tone=7,
    )

    x = torch.randint(0, 38, (2, 10))
    x_lengths = torch.tensor([10, 8])
    tone = torch.randint(0, 7, (2, 10))
    word_pos = torch.randint(0, 4, (2, 10))
    syllable_pos = torch.randint(0, 4, (2, 10))
    lang = torch.randint(0, 3, (2, 10))
    spk_embed = torch.randn(2, 192)

    x, mu, x_mask = text_encoder(
        x, x_lengths, lang, tone, word_pos, syllable_pos, spk_embed
    )

    print(x.shape)
    print(mu.shape)
    print(x_mask.shape)
