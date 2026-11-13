"""Event tokens (docs/control-tags.md): symbols appended without moving any id, the front end puts one token per tag, tag-free text is untouched, an old 97-row embedding loads into the larger table."""
import pytest
import torch
from omegaconf import DictConfig
from torch import nn

from jyutvoice.models.text_encoder import TextEncoder
from jyutvoice.text import _symbol_to_id, text_to_sequence
from jyutvoice.text.symbols import EVENT_TAGS, event_symbols, symbols

OLD_N = 97


def test_event_symbols_are_appended_after_every_old_id():
    assert len(symbols) == OLD_N + len(EVENT_TAGS)
    assert [_symbol_to_id[s] for s in event_symbols] == list(range(OLD_N, OLD_N + len(EVENT_TAGS)))
    assert not any(s.startswith("<") for s in symbols[:OLD_N])
    assert _symbol_to_id["_"] == 0  # the pad / blank id never moves


def test_text_without_tags_is_unchanged():
    text = "你 好 ， 我 係 Zoom 。"
    a = text_to_sequence(text, "yue", return_word2ph=True)
    assert all(i < OLD_N for i in a[0])
    assert a == text_to_sequence(text + " ", "yue", return_word2ph=True)


def test_one_token_per_tag_with_neutral_positions():
    plain = text_to_sequence("你 好 ， 我 係", "yue", return_word2ph=True)
    ids, tone, wpos, spos, lang, w2ph = text_to_sequence("你 好 ， <cough> 我 係 <laugh>", "yue", return_word2ph=True)
    assert ids.count(_symbol_to_id["<cough>"]) == 1 and ids.count(_symbol_to_id["<laugh>"]) == 1
    k = ids.index(_symbol_to_id["<cough>"])
    assert (tone[k], spos[k], lang[k]) == (0, 0, 0) and ids[k - 1] == plain[0][plain[0].index(_symbol_to_id[","])]  # right after the comma
    assert ids[0] == ids[-1] == 0 and len(ids) == len(tone) == len(wpos) == len(spos) == len(lang)
    assert sum(w2ph) == len(ids)
    assert [i for i in ids if i < OLD_N] == plain[0]  # the speech tokens are exactly the tag-free ones (only the tags were added)


def test_tag_at_the_ends_and_alone():
    ids = text_to_sequence("<breath> 你 好", "yue")[0]
    assert ids[1] == _symbol_to_id["<breath>"]
    assert text_to_sequence("<cry>", "yue")[0] == [0, _symbol_to_id["<cry>"], 0]


def test_tags_with_a_phone_override_are_refused():
    with pytest.raises(ValueError):
        text_to_sequence("你 <cough> 好", "yue", phone="nei5 hou2")


class Holder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder


def make_encoder(n_vocab):
    return TextEncoder(
        encoder_type="RoPE Encoder",
        encoder_params=DictConfig({"n_feats": 80, "n_channels": 32, "filter_channels": 64, "filter_channels_dp": 16, "n_heads": 2, "n_layers": 3, "kernel_size": 3,
                                   "p_dropout": 0.0, "prenet": False, "gin_channels": 16}),
        n_vocab=n_vocab, n_lang=4,
    )  # fmt: skip


def test_an_old_97_row_embedding_loads_into_the_larger_table():
    torch.manual_seed(0)
    old, new = Holder(make_encoder(OLD_N)).eval(), Holder(make_encoder(len(symbols))).eval()
    fresh = new.encoder.emb.weight.detach().clone()
    result = new.load_state_dict(old.state_dict())  # strict
    assert not result.missing_keys and not result.unexpected_keys
    w = new.encoder.emb.weight
    assert torch.equal(w[:OLD_N], old.encoder.emb.weight) and torch.equal(w[OLD_N:], fresh[OLD_N:])
    B, T = 2, 9
    ids = torch.randint(0, 4, (B, T))
    args = dict(x=torch.randint(1, OLD_N, (B, T)), x_lengths=torch.full((B,), T), lang=ids, tone=torch.randint(0, 7, (B, T)), word_pos=ids.clone(), syllable_pos=ids.clone(), g=torch.randn(B, 16))
    with torch.no_grad():
        a, b = old.encoder(**args), new.encoder(**args)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a[:2], b[:2]))  # tag-free input gives the same output as before
