"""add_optional_chunk_mask: rows that are all false become all true (as the old in-place `chunk_masks[rows] = True` did), other rows are unchanged, and nothing reads the GPU."""
import torch

from jyutvoice.utils.mask import add_optional_chunk_mask


def reference(chunk_masks):
    out = chunk_masks.clone()
    out[out.sum(dim=-1) == 0] = True
    return out


def test_padded_mask_non_streaming():
    masks = torch.ones(2, 1, 10, dtype=torch.bool)
    masks[1, :, 7:] = False
    x = torch.zeros(2, 10, 4)
    assert torch.equal(add_optional_chunk_mask(x, masks, False, False, 0, 0, -1), masks)


def test_all_false_rows_become_true_streaming():
    masks = torch.ones(2, 1, 8, dtype=torch.bool)
    masks[1, :, :] = False  # a fully padded sequence: every row of its chunk mask is false
    x = torch.zeros(2, 8, 4)
    out = add_optional_chunk_mask(x, masks, False, False, 0, 3, -1)
    assert out.shape == (2, 8, 8)
    assert out[1].all()
    assert torch.equal(out[0], add_optional_chunk_mask(x[:1], masks[:1], False, False, 0, 3, -1)[0])


def test_matches_the_old_in_place_rule_on_random_masks():
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        m = torch.rand(3, 5, 7, generator=g) > 0.7
        assert torch.equal(m | (m.sum(dim=-1, keepdim=True) == 0), reference(m))
        x = torch.zeros(3, 7, 2)
        assert torch.equal(add_optional_chunk_mask(x, m, False, False, 0, 0, -1), reference(m))
