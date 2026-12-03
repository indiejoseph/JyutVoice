"""CompiledCFMDecoder without compiling (compile=False): length buckets, the padding mask, the eager fallback, the worker thread, autocast in the worker."""
import threading

import pytest
import torch

from jyutvoice.utils.compiled_decoder import CompiledCFMDecoder, bucket_for


class FakeEstimator(torch.nn.Module):
    unpadded_attention = True


class FakeDecoder(torch.nn.Module):
    """Returns mu * 2 + the mask (so a wrongly padded mask shows), and records what it was called with."""

    def __init__(self):
        super().__init__()
        self.estimator = FakeEstimator()
        self.calls = []

    def forward(self, mu, mask, n_timesteps, temperature=1.0, spks=None, cond=None, streaming=False):
        self.calls.append(dict(frames=mu.shape[-1], mask=mask.clone(), cond=cond.clone(), thread=threading.current_thread().name,
                               autocast=torch.is_autocast_enabled("cpu"), dtype=torch.get_autocast_dtype("cpu"), n=n_timesteps, inference=torch.is_inference_mode_enabled()))
        return mu * 2 + mask, None


def call(dec, frames):
    mu = torch.arange(80 * frames, dtype=torch.float32).reshape(1, 80, frames)
    return mu, dec(mu=mu, mask=torch.ones(1, 1, frames), spks=torch.zeros(1, 80), cond=torch.zeros_like(mu), n_timesteps=10, temperature=1.0)


@pytest.mark.parametrize("frames, expected", [(1, 128), (128, 128), (129, 256), (600, 768), (2048, 2048), (2049, None)])
def test_bucket_for(frames, expected):
    assert bucket_for(frames, (128, 256, 384, 512, 768, 1024, 1536, 2048)) == expected


def test_bucket_for_unsorted_buckets():
    assert bucket_for(200, (512, 256, 128)) == 256


def test_pads_to_the_bucket_and_cuts_back():
    fake = FakeDecoder()
    dec = CompiledCFMDecoder(fake, None, buckets=(128, 256), compile=False)
    mu, (mel, extra) = call(dec, 150)
    assert extra is None
    assert fake.calls[0]["frames"] == 256
    assert mel.shape == (1, 80, 150)
    assert torch.equal(mel, mu * 2 + 1)  # the real frames, mask 1 there


def test_padded_frames_are_masked():
    fake = FakeDecoder()
    dec = CompiledCFMDecoder(fake, None, buckets=(128, 256), compile=False)
    call(dec, 150)
    mask, cond = fake.calls[0]["mask"], fake.calls[0]["cond"]
    assert torch.equal(mask[..., :150], torch.ones(1, 1, 150))
    assert torch.equal(mask[..., 150:], torch.zeros(1, 1, 106))
    assert cond.shape[-1] == 256 and not cond.any()


def test_exact_bucket_is_not_padded():
    fake = FakeDecoder()
    dec = CompiledCFMDecoder(fake, None, buckets=(128, 256), compile=False)
    _, (mel, _) = call(dec, 128)
    assert fake.calls[0]["frames"] == 128 and mel.shape[-1] == 128


def test_longer_than_every_bucket_runs_unpadded():
    fake = FakeDecoder()
    dec = CompiledCFMDecoder(fake, None, buckets=(128, 256), compile=False)
    mu, (mel, _) = call(dec, 300)
    assert fake.calls[0]["frames"] == 300
    assert torch.equal(mel, mu * 2 + 1)


def test_masked_attention_is_switched_on():
    fake = FakeDecoder()
    CompiledCFMDecoder(fake, None, buckets=(128,), compile=False)
    assert fake.estimator.unpadded_attention is False


def test_every_call_runs_on_one_worker_thread():
    fake = FakeDecoder()
    dec = CompiledCFMDecoder(fake, None, buckets=(128, 256), compile=False)
    threads = [threading.Thread(target=call, args=(dec, n)) for n in (50, 150, 300, 90)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    names = {c["thread"] for c in fake.calls}
    assert len(fake.calls) == 4 and len(names) == 1 and names.pop().startswith("flow-decoder")


def test_worker_sets_autocast_and_inference_mode():
    fake = FakeDecoder()
    dec = CompiledCFMDecoder(fake, torch.bfloat16, buckets=(128,), compile=False)
    call(dec, 100)
    call(dec, 200)  # the eager fallback too
    for c in fake.calls:
        assert c["autocast"] and c["dtype"] == torch.bfloat16 and c["inference"]


def test_no_autocast_for_fp32():
    fake = FakeDecoder()
    dec = CompiledCFMDecoder(fake, None, buckets=(128,), compile=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):  # the caller's autocast does not reach the worker thread
        call(dec, 100)
    assert not fake.calls[0]["autocast"]


def test_n_timesteps_passed_through():
    fake = FakeDecoder()
    dec = CompiledCFMDecoder(fake, None, buckets=(128,), compile=False)
    mu = torch.zeros(1, 80, 64)
    dec(mu=mu, mask=torch.ones(1, 1, 64), spks=None, cond=None, n_timesteps=3)
    assert fake.calls[0]["n"] == 3 and fake.calls[0]["cond"].shape[-1] == 128


@pytest.mark.parametrize("kw", [{"streaming": True}, {"contour": torch.zeros(1)}])
def test_other_paths_are_refused(kw):
    dec = CompiledCFMDecoder(FakeDecoder(), None, buckets=(128,), compile=False)
    with pytest.raises(ValueError):
        dec(mu=torch.zeros(1, 80, 10), mask=torch.ones(1, 1, 10), spks=None, cond=None, n_timesteps=2, **kw)


def test_warmup_runs_every_bucket():
    fake = FakeDecoder()
    dec = CompiledCFMDecoder(fake, None, buckets=(256, 128), compile=False)
    dec.warmup(torch.zeros(1, 80), n_timesteps=3)
    assert [c["frames"] for c in fake.calls] == [128, 256]
