"""The event_span alignment (docs/control-tags.md): the event token owns exactly the inserted frames, the other tokens split the rest monotonically."""
import torch

import jyutvoice.utils.monotonic_align as monotonic_align
from jyutvoice.text.symbols import symbol_to_id

LAUGH = symbol_to_id["<laugh>"]


def _mask(x, T):
    xm = (x > 0).float().unsqueeze(1)
    ym = torch.ones(x.shape[0], 1, T)
    return (xm.unsqueeze(-1) * ym.unsqueeze(2)).squeeze(1)


def test_event_token_owns_exactly_its_span():
    x = torch.tensor([[1, 5, 6, LAUGH, 7, 8, 9]])
    T = 40
    torch.manual_seed(0)
    log_prior = torch.randn(1, 7, T)
    log_prior[0, 3, :] -= 20.0  # an untrained event token fits nothing
    m = _mask(x, T)
    free = monotonic_align.maximum_path(log_prior, m)
    assert free[0, 3].sum() == 1  # without the constraint it is squeezed to one frame
    attn = monotonic_align.fix_event_rows(free, log_prior, m, x, torch.tensor([[14, 26]]))[0]
    assert attn[3, 14:26].sum() == 12 and attn[3].sum() == 12
    assert attn[:, 14:26].sum() == 12  # nobody else touches them
    assert (attn.sum(0) == 1).all() and (attn.sum(1) >= 1).all()  # every frame once, every token at least once
    assert attn[:3, 14:].sum() == 0 and attn[4:, :26].sum() == 0  # tokens before the event end before it, tokens after start after it
    assert (attn.argmax(0)[1:] >= attn.argmax(0)[:-1]).all()  # still a monotonic path: the token index never goes down along the frames


def test_rows_without_event_keep_their_path_and_padding_is_respected():
    x = torch.tensor([[1, 5, LAUGH, 7, 8, 0, 0], [1, 5, 6, 7, 8, 9, 2]])
    T = 30
    torch.manual_seed(1)
    log_prior = torch.randn(2, 7, T)
    m = _mask(x, T)
    m[0, :, 25:] = 0  # row 0 is 25 frames long
    free = monotonic_align.maximum_path(log_prior, m)
    got = monotonic_align.fix_event_rows(free, log_prior, m, x, torch.tensor([[10, 18], [-1, -1]]))
    assert torch.equal(got[1], free[1])
    assert got[0, 2, 10:18].sum() == 8 and got[0, :, 25:].sum() == 0 and got[0, 5:].sum() == 0
    assert (got[0, :, :25].sum(0) == 1).all()
