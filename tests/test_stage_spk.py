"""Per-stage x-vectors in JyutVoiceTTS.synthesise: `encoder_spk_embed`, `dp_spk_embed`, `prosody_spk_embed` (each defaults to `spk_embed`) and
`decoder_spk_embed` (frozen flow decoder). Used by scripts/probe_decoupling.py to find which stage carries a reference clip's delivery.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_stage_spk.py
"""
import os
import sys

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from jyutvoice.models.flow_duration_predictor import FlowDurationPredictor  # noqa: E402
from jyutvoice.models.jyutvoice_tts import JyutVoiceTTS  # noqa: E402
from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402
from jyutvoice.models.text_encoder import TextEncoder  # noqa: E402

C, SPK, T = 32, 16, 8


class Recorder(torch.nn.Module):
    """Stands in for the flow decoder: returns its `mu` and remembers the speaker conditioning it was given."""

    def forward(self, mu, mask, spks, cond, n_timesteps, temperature, streaming=False):
        self.spks = spks.clone()
        return mu.clone(), None


def make():
    enc = TextEncoder(
        encoder_type="RoPE Encoder",
        encoder_params=DictConfig({"n_feats": 80, "n_channels": C, "filter_channels": 64, "filter_channels_dp": 16, "n_heads": 2, "n_layers": 3,
                                   "kernel_size": 3, "p_dropout": 0.0, "prenet": False, "gin_channels": SPK}),
        n_vocab=97, n_lang=4, n_tone=7,
    )  # fmt: skip
    dp = FlowDurationPredictor(in_channels=C, filter_channels=32, n_layers=2, bert_dim=0, spk_embed_dim=SPK)
    pm = ProsodyCFM(in_channels=80, text_channels=C, hidden_channels=32, n_blocks=2, dilations=(1, 2), spk_embed_dim=SPK)
    tts = JyutVoiceTTS(encoder=enc, decoder=Recorder(), dp=dp, prosody_cfm=pm, output_size=80, spk_embed_dim=SPK).eval()
    seen = {}

    def spy(name, module):
        orig = module.forward

        def fwd(*a, **k):
            g = k.get("g", k.get("spk_embed"))
            if g is None and name == "encoder":
                g = a[6]  # TextEncoder(x, x_lengths, lang, tone, word_pos, syllable_pos, spk_embed, ...)
            seen[name] = g.clone()
            return orig(*a, **k)

        module.forward = fwd

    spy("encoder", tts.encoder)
    spy("dp", tts.dp)
    spy("prosody", tts.prosody_cfm)
    return tts, seen


def inputs():
    torch.manual_seed(3)
    z = torch.zeros(1, T, dtype=torch.long)
    return dict(x=torch.randint(1, 97, (1, T)), x_lengths=torch.tensor([T]), lang=z, tone=z, word_pos=z, syllable_pos=z, spk_embed=torch.randn(1, SPK),
                n_timesteps=2)


def run(tts, **kw):
    torch.manual_seed(0)
    with torch.no_grad():
        return tts.synthesise(**{**inputs(), **kw})


def test_by_default_every_stage_gets_the_same_normalised_vector():
    tts, seen = make()
    run(tts)
    g = F.normalize(inputs()["spk_embed"], dim=1)
    for k in ("encoder", "dp", "prosody"):
        assert torch.allclose(seen[k], g), k
    assert torch.allclose(tts.decoder.spks, tts.spk_embed_affine_layer(g))


def test_passing_spk_embed_to_every_stage_explicitly_changes_nothing():
    tts, _ = make()
    s = inputs()["spk_embed"]
    a, b = run(tts), run(tts, encoder_spk_embed=s, dp_spk_embed=s, prosody_spk_embed=s, decoder_spk_embed=s)
    assert torch.equal(a["mel"], b["mel"])


def test_each_stage_vector_goes_only_to_its_stage():
    tts, seen = make()
    torch.manual_seed(9)
    other = {k: torch.randn(1, SPK) for k in ("encoder", "dp", "prosody", "decoder")}
    run(tts, encoder_spk_embed=other["encoder"], dp_spk_embed=other["dp"], prosody_spk_embed=other["prosody"], decoder_spk_embed=other["decoder"])
    for k in ("encoder", "dp", "prosody"):
        assert torch.allclose(seen[k], F.normalize(other[k], dim=1)), k
    assert torch.allclose(tts.decoder.spks, tts.spk_embed_affine_layer(F.normalize(other["decoder"], dim=1)))


def test_a_dp_only_swap_leaves_the_encoder_and_prosody_inputs_alone():
    tts, seen = make()
    run(tts, dp_spk_embed=torch.randn(1, SPK))
    g = F.normalize(inputs()["spk_embed"], dim=1)
    assert torch.allclose(seen["encoder"], g) and torch.allclose(seen["prosody"], g) and not torch.allclose(seen["dp"], g)
