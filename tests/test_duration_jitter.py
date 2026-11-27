import random

import torch

from jyutvoice.prosody.duration_jitter import jitter_durations, jitter_row, warp_features


def test_identity_without_noise():
    dur = torch.tensor([1, 2, 3, 12, 2], dtype=torch.int16)
    assert torch.equal(jitter_durations(dur, random.Random(0), sigma=0.0, sigma_long=0.0), dur.long())


def test_durations_stay_positive_and_pauses_move_less():
    rng = random.Random(1)
    dur = torch.tensor([1] * 200 + [40] * 200, dtype=torch.int16)
    new = jitter_durations(dur, rng)
    assert int(new.min()) >= 1
    assert (new[:200] != 1).any() and (new[:200] <= 3).all()
    rel = ((new[200:].float() - 40).abs() / 40).mean()
    assert rel < 0.15


def test_zero_frame_tokens_stay_zero():
    dur = torch.tensor([2, 0, 3], dtype=torch.int16)
    assert int(jitter_durations(dur, random.Random(2), sigma=1.0)[1]) == 0


def test_warp_follows_the_new_grid_and_preserves_a_ramp():
    dur = torch.tensor([4, 4, 4])
    new = torch.tensor([2, 6, 4])
    h = torch.arange(12, dtype=torch.float32).unsqueeze(1).repeat(1, 3)  # a ramp in time
    out = warp_features(h, dur, new)
    assert out.shape == (12, 3)
    assert torch.all(out[1:, 0] >= out[:-1, 0])  # still monotone: the warp is monotone
    # token 0 squeezes original frames 0..3 into 2 frames: they read the centres of [0, 2) and [2, 4) = 0.5 and 2.5; token 2 keeps its 4 frames (8..11)
    assert abs(float(out[0, 0]) - 0.5) < 1e-4 and abs(float(out[1, 0]) - 2.5) < 1e-4 and abs(float(out[-1, 0]) - 11.0) < 1e-4
    assert out.shape[0] == int(new.sum())


def test_warp_is_identity_when_durations_are_unchanged():
    dur = torch.tensor([3, 1, 5])
    h = torch.randn(9, 80)
    assert torch.allclose(warp_features(h, dur, dur), h, atol=1e-6)


def test_row_roundtrip_types_and_alignment():
    rng = random.Random(3)
    dur = torch.tensor([2, 2, 3, 1, 12, 2], dtype=torch.int16)
    row = dict(x=torch.randn(6, 192).half(), mu=torch.randn(6, 80).half(), dur=dur, h=torch.randn(int(dur.sum()), 80).half(), spk=torch.randn(192))
    out = jitter_row(row, rng, sigma=0.6)
    assert out["dur"].dtype == dur.dtype and out["h"].dtype == row["h"].dtype
    assert out["h"].shape[0] == int(out["dur"].sum())
    assert out["x"] is row["x"] and out["mu"] is row["mu"]
