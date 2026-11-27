import torch

from jyutvoice.models.duration_head import N_FEATURES, DurationResidualHead, frame_features


def test_frame_features_values():
    f = frame_features(torch.tensor([2, 1, 3]))
    assert f.shape == (N_FEATURES, 6)
    assert torch.allclose(f[0], torch.tensor([0.0, 0.5, 0.0, 0.0, 1 / 3, 2 / 3]))  # tau
    assert torch.allclose(f[1], torch.log1p(torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 2.0])))  # log1p(index in token)
    assert torch.allclose(f[2], torch.log1p(torch.tensor([1.0, 0.0, 0.0, 2.0, 1.0, 0.0])))  # log1p(frames left)
    assert torch.allclose(f[3], torch.log(torch.tensor([2.0, 2.0, 1.0, 3.0, 3.0, 3.0])))  # this token
    assert torch.allclose(f[4], torch.log(torch.tensor([1.0, 1.0, 2.0, 1.0, 1.0, 1.0])))  # previous token (none = 1 frame)
    assert torch.allclose(f[5], torch.log(torch.tensor([1.0, 1.0, 3.0, 1.0, 1.0, 1.0])))  # next token


def test_frame_features_skips_empty_tokens():
    f = frame_features(torch.tensor([2, 0, 2]))
    assert f.shape == (N_FEATURES, 4)
    assert torch.allclose(f[4][2:], torch.zeros(2))  # the neighbour with no frames counts as 1 frame: log 1 = 0


def test_head_starts_as_identity_and_respects_the_mask():
    torch.manual_seed(0)
    head = DurationResidualHead(hidden=32, blocks=2).eval()
    mu, h = torch.randn(2, 80, 10), torch.randn(2, 192, 10)
    feats = torch.cat([frame_features(torch.tensor([3, 4, 3])).unsqueeze(0)] * 2)
    mask = torch.ones(2, 1, 10)
    mask[1, :, 7:] = 0
    out = head(mu, h, feats, mask)
    assert torch.allclose(out, mu * mask)
    head.out.weight.data.normal_(0, 0.1)
    out = head(mu, h, feats, mask)
    assert not torch.allclose(out, mu * mask)
    assert out[1, :, 7:].abs().max() == 0


def test_head_depends_on_the_counts():
    torch.manual_seed(0)
    head = DurationResidualHead(hidden=32, blocks=2).eval()
    head.out.weight.data.normal_(0, 0.1)
    mu, h, mask = torch.randn(1, 80, 6), torch.randn(1, 192, 6), torch.ones(1, 1, 6)
    a = head(mu, h, frame_features(torch.tensor([2, 2, 2])).unsqueeze(0), mask)
    b = head(mu, h, frame_features(torch.tensor([1, 1, 4])).unsqueeze(0), mask)
    assert not torch.allclose(a, b)
