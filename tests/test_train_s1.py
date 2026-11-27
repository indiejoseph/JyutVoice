"""scripts/train_s1.py: the S1 trainer around the cache (scripts/precompute_s1_cache.py). Sampling is source -> recording -> clip (a long recording or one source cannot dominate), crops are padded with a
mask when a clip is shorter than the crop, batches are formed from samples with similar teacher step counts (the teacher's Euler loop runs as many steps as its slowest sample), the learning-rate schedule
is warm-up then cosine, and a run that is stopped and resumed from its checkpoint ends with exactly the weights of an uninterrupted run (chained Genkai jobs depend on it)."""
import copy
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import distill_intmeanflow as dm  # noqa: E402
import precompute_s1_cache as pc  # noqa: E402
import train_s1 as ts  # noqa: E402
from jyutvoice.flow.decoder import CausalConditionalDecoder  # noqa: E402

N = 8  # channels of the tiny test decoder (the real one has 80)


def test_group_key_strips_the_clip_number_of_a_recording():
    assert ts.group_key("1069-102110_00098") == "1069-102110"
    assert ts.group_key("EN_B00000_S02035_W000001") == "EN_B00000_S02035"
    assert ts.group_key("common_voice_yue_31173394") == "common_voice_yue"
    assert ts.group_key("plain") == "plain"


def make_ids():
    ids, src = [], []
    for g, n in (("a1", 100), ("a2", 10), ("a3", 10)):  # source A: three recordings, one of them ten times larger
        ids += [f"{g}_{i:03d}" for i in range(n)]; src += ["A"] * n
    ids += [f"b1_{i:03d}" for i in range(20)]; src += ["B"] * 20
    return ids, src


def test_sampler_is_uniform_over_recordings_inside_a_source_and_follows_source_temperature():
    ids, src = make_ids()
    idx = list(range(len(ids)))
    rng = np.random.RandomState(0)
    s0 = ts.HierarchicalSampler(ids, src, idx, source_temp=0.0)
    d = s0.draw(6000, rng)
    from_a = [ids[i] for i in d if src[i] == "A"]
    assert 0.45 < len(from_a) / 6000 < 0.55  # temperature 0: every source equally often although A has 120 clips against B's 20
    share = {g: sum(x.startswith(g) for x in from_a) / len(from_a) for g in ("a1", "a2", "a3")}
    assert all(0.28 < v < 0.39 for v in share.values()), share  # recordings equally often although a1 has 100 clips
    s1 = ts.HierarchicalSampler(ids, src, idx, source_temp=1.0)
    d1 = s1.draw(6000, rng)
    assert 0.80 < sum(src[i] == "A" for i in d1) / 6000 < 0.90  # temperature 1: clips proportional to the source's size (120 of 140)
    sw = ts.HierarchicalSampler(ids, src, idx, source_weights={"A": 1, "B": 3})
    assert 0.70 < sum(src[i] == "B" for i in sw.draw(6000, rng)) / 6000 < 0.80


def test_sampler_only_draws_from_the_indices_it_was_given_and_is_reproducible():
    ids, src = make_ids()
    keep = [i for i in range(len(ids)) if i % 2 == 0]
    s = ts.HierarchicalSampler(ids, src, keep)
    d = s.draw(500, np.random.RandomState(3))
    assert set(d) <= set(keep)
    assert d == ts.HierarchicalSampler(ids, src, keep).draw(500, np.random.RandomState(3))


def small_cache(tmp_path, lens=(40, 18, 60), c=N):
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, n in enumerate(lens):
        mel = (np.arange(n, dtype=np.float32)[:, None] + 100.0 * k + np.arange(c, dtype=np.float32)[None, :] * 0.01).astype(np.float16)
        rows.append(dict(id=f"g{k}_{0:03d}", mel=mel, mu=(mel.astype(np.float32) * 0.5).astype(np.float16), spk=np.full(192, 0.1, np.float32), source="s", duration=n / 50, lang="yue"))
    pc.write_part(str(tmp_path / "p0"), rows, eval_mod=0)
    return pc.S1Cache(str(tmp_path))


def test_collate_crops_pads_short_clips_and_masks_the_padding(tmp_path):
    cache = small_cache(tmp_path)
    mu, x1, spk, mask = ts.collate_crops(cache, [0, 1, 2], 32, np.random.RandomState(0))
    assert mu.shape == (3, N, 32) and x1.shape == (3, N, 32) and spk.shape == (3, 192) and mask.shape == (3, 1, 32)
    assert mask[0].sum() == 32 and mask[2].sum() == 32 and mask[1].sum() == 18  # the 18-frame clip fills 18 of 32
    assert float(x1[1, :, 18:].abs().sum()) == 0.0 and float(mu[1, :, 18:].abs().sum()) == 0.0
    start = int(round(float(x1[0, 0, 0])))  # a crop of the 40-frame clip is a contiguous slice
    np.testing.assert_allclose(x1[0, 0].numpy(), np.arange(start, start + 32), atol=0.2)


def test_group_by_steps_keeps_every_sample_and_lowers_the_batch_maxima():
    counts = torch.tensor([1, 10, 1, 10, 5, 5, 1, 10])
    groups = ts.group_by_steps(counts, 2)
    assert sorted(i for g in groups for i in g) == list(range(8)) and all(len(g) == 4 for g in groups)
    assert sum(int(counts[g].max()) for g in groups) <= 10 + 10  # two batches: the slow ones are together
    assert sorted(int(counts[i]) for i in groups[0]) == [1, 1, 1, 5]  # the cheap batch
    assert ts.group_by_steps(counts, 1) == [list(range(8))]


def test_step_counts_match_native_times():
    t, r = dm.sample_times(64, generator=torch.Generator().manual_seed(0))
    k = ts.step_counts(t, r, 10)
    _, kmax = dm.native_times(t, r, 10)
    assert int(k.max()) == kmax and int(k.min()) >= 0 and bool((k[r == t] == 0).all())


def test_lr_schedule_warms_up_then_decays_to_the_floor():
    f = lambda s: ts.lr_at(s, total=1000, base=1e-4, warmup=100, min_frac=0.1)  # noqa: E731
    assert f(0) == pytest.approx(1e-6) and f(49) == pytest.approx(5e-5) and f(99) == pytest.approx(1e-4)
    assert f(100) == pytest.approx(1e-4) and f(1000) == pytest.approx(1e-5) and f(10_000) == pytest.approx(1e-5)
    assert f(550) == pytest.approx(5.5e-5, rel=1e-3)  # halfway of the cosine: (1 + 0.1) / 2 * base


def test_step_rng_depends_on_seed_and_super_batch_only():
    a, b = ts.superbatch_rng(7, 5), ts.superbatch_rng(7, 5)
    assert a[0].randint(0, 10**9) == b[0].randint(0, 10**9) and torch.equal(torch.randn(3, generator=a[1]), torch.randn(3, generator=b[1]))
    assert ts.superbatch_rng(7, 6)[0].randint(0, 10**9) != ts.superbatch_rng(7, 5)[0].randint(0, 10**9)


def tiny_decoder():
    torch.manual_seed(0)
    return CausalConditionalDecoder(in_channels=4 * N, out_channels=N, channels=[16], dropout=0.0, attention_head_dim=8, n_blocks=1, num_mid_blocks=1, num_heads=2, act_fn="gelu").eval()


def tiny_models():
    teacher = tiny_decoder()
    student = copy.deepcopy(teacher).enable_meanflow()
    dm.init_mixer_identity(student)
    torch.manual_seed(1)
    affine = torch.nn.Linear(192, N)
    for m in (teacher, affine):
        m.eval().requires_grad_(False)
    return teacher, student, affine


def args_for(ckpt_path, total, **kw):
    d = dict(bs=2, frames=16, lr=1e-3, warmup=1, min_lr_frac=0.5, total_steps=total, group_steps=2, native_steps=3, seed=5, amp=False, ckpt_every=2, ckpt_path=str(ckpt_path), log_every=0, source_temp=0.0, source_weights=None)
    d.update(kw)
    return SimpleNamespace(**d)


def run(cache, ckpt_path, total, resume, stop_after=None, **kw):
    """One (possibly interrupted) training run on fresh tiny models; returns (student estimator, the loop's result)."""
    teacher, student, affine = tiny_models()
    sampler = ts.HierarchicalSampler(cache.ids, cache.source, cache.train_idx + cache.eval_idx, source_temp=0.0)
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return stop_after is not None and calls["n"] > stop_after

    return student, ts.train_loop(teacher, student, affine, cache, sampler, args_for(ckpt_path, total, **kw), torch.device("cpu"), resume=resume, should_stop=stop)


def test_stopped_and_resumed_run_ends_with_the_weights_of_an_uninterrupted_run(tmp_path):
    cache = small_cache(tmp_path / "cache")
    full_student, full = run(cache, tmp_path / "full.pt", 8, resume=False)
    _, part = run(cache, tmp_path / "part.pt", 8, resume=False, stop_after=2)
    assert part["finished"] is False and part["step"] == 4  # two super-batches of two steps, then the checkpoint
    resumed_student, rest = run(cache, tmp_path / "part.pt", 8, resume=True)
    assert rest["finished"] is True and rest["step"] == 8 and full["finished"] is True and full["step"] == 8
    moved = False
    for (n1, p1), (n2, p2) in zip(full_student.named_parameters(), resumed_student.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), n1
        moved = moved or float((p1 - dict(tiny_models()[1].named_parameters())[n1]).abs().sum()) > 0
    assert moved  # the weights did change: the test is not comparing two untrained models


def test_resume_without_a_checkpoint_starts_from_step_zero(tmp_path):
    cache = small_cache(tmp_path / "cache")
    _, res = run(cache, tmp_path / "none.pt", 4, resume=True)
    assert res["step"] == 4 and res["finished"] is True


def test_eval_callback_runs_at_the_requested_steps_but_not_at_the_end(tmp_path):
    cache = small_cache(tmp_path / "cache")
    teacher, student, affine = tiny_models()
    sampler = ts.HierarchicalSampler(cache.ids, cache.source, cache.train_idx + cache.eval_idx, source_temp=0.0)
    seen = []
    a = args_for(tmp_path / "ev.pt", 8, eval_every=4)
    ts.train_loop(teacher, student, affine, cache, sampler, a, torch.device("cpu"), eval_cb=seen.append)
    assert seen == [4]  # step 8 is the end: the caller evaluates there itself


def test_a_reader_thread_ahead_of_the_loop_changes_nothing_and_a_resume_with_it_still_matches(tmp_path):
    """The cache read is slow on the shared file system, so a thread prepares the next super-batches (they depend on (seed, index) only): same weights as the loop reading for itself, also across a stop and resume."""
    cache = small_cache(tmp_path / "cache")
    plain, _ = run(cache, tmp_path / "plain.pt", 8, resume=False)
    ahead, res = run(cache, tmp_path / "ahead.pt", 8, resume=False, prefetch=2)
    assert res["step"] == 8 and res["finished"] is True
    _, part = run(cache, tmp_path / "part.pt", 8, resume=False, stop_after=2, prefetch=3)
    assert part["finished"] is False and part["step"] == 4
    resumed, rest = run(cache, tmp_path / "part.pt", 8, resume=True, prefetch=3)
    assert rest["step"] == 8
    for (n1, p1), (_, p2), (_, p3) in zip(plain.named_parameters(), ahead.named_parameters(), resumed.named_parameters()):
        assert torch.equal(p1, p2) and torch.equal(p1, p3), n1
