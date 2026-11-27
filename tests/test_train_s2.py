"""scripts/train_s2.py (stage S2): the cache view with contours, same-recording x-vector swapping, the flow-matching step with contour dropout, exact resume, and a toy where the target depends on the
contour only, so that training must learn to use it (loss with the true contour below loss with a zero contour)."""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import build_s2_contours as bc  # noqa: E402
import precompute_s1_cache as pc  # noqa: E402
import train_s1 as t1  # noqa: E402
import train_s2 as t2  # noqa: E402
from jyutvoice.flow.contour import ContourEstimator  # noqa: E402
from jyutvoice.flow.decoder import CausalConditionalDecoder  # noqa: E402

N = 8


def unit(seed, dim=192):
    v = np.random.RandomState(seed).randn(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def make_data(tmp_path, spec, toy=False, voiced=40, prefix="s1ds_000_0000"):
    """spec: list of (id, frames, spk_seed, source). Mel / mu / contour carry the frame index so a crop can be checked; toy = mel is a function of the contour only."""
    cache_dir, ctr_dir = tmp_path / "cache", tmp_path / "ctr"
    cache_dir.mkdir(parents=True, exist_ok=True); ctr_dir.mkdir(parents=True, exist_ok=True)
    rows, clips = [], []
    for k, (cid, n, seed, src) in enumerate(spec):
        idx = np.arange(n, dtype=np.float32)
        ph = idx + 11.0 * k  # every clip has its own contour (a foreign contour must differ from the true one)
        ctr = np.stack([np.sin(ph / 5.0) * 3, (idx % 4 < 3).astype(np.float32), np.cos(ph / 7.0) * 5], 1).astype(np.float32)
        if toy:
            mel = np.repeat((ctr[:, 2:3] / 10.0), N, 1)  # the target is the (scaled) energy channel: nothing else explains it
            mu = np.zeros((n, N), np.float32)
        else:
            mel = idx[:, None] + 1000.0 * k + np.arange(N)[None, :] * 0.01
            mu = mel * 0.5
        rows.append(dict(id=cid, mel=mel.astype(np.float16), mu=mu.astype(np.float16), spk=unit(seed), source=src, duration=n / 50, lang="yue"))
        clips.append((ctr, dict(voiced_frames=voiced, f0_median_hz=200.0, f0_sd_st=3.0, energy_sd_db=4.0)))
    pc.write_part(str(cache_dir / prefix), rows, eval_mod=0)
    bc.write_part_contours(str(ctr_dir / prefix), clips)
    return str(cache_dir), str(ctr_dir)


def test_the_cache_view_keeps_only_clips_with_contours_and_enough_voiced_frames(tmp_path):
    cache_dir, ctr_dir = make_data(tmp_path, [("a_001", 300, 1, "A"), ("a_002", 300, 2, "A"), ("b_001", 300, 3, "B")])
    # a part without contours, one clip not ok, one with too few voiced frames
    pc.write_part(os.path.join(cache_dir, "other_000"), [dict(id="o_1", mel=np.zeros((300, N), np.float16), mu=np.zeros((300, N), np.float16), spk=unit(9), source="O", duration=6, lang="yue")], eval_mod=0)
    m = dict(np.load(os.path.join(ctr_dir, "s1ds_000_0000.ctr.meta.npz")))
    m["ok"][1] = 0; m["voiced_frames"][2] = 5
    np.savez(os.path.join(ctr_dir, "s1ds_000_0000.ctr.meta.npz"), **m)
    c = t2.S2Cache(cache_dir, ctr_dir, prefix="s1ds")
    assert c.n_clips == 3 and c.ids == ["a_001", "a_002", "b_001"]  # the other part is not in the view
    assert [c.ids[i] for i in c.train_idx] == ["a_001"]
    c_all = t2.S2Cache(cache_dir, ctr_dir, prefix="nothing")
    assert c_all.n_clips == 0
    c_missing = t2.S2Cache(cache_dir, str(tmp_path / "empty"), prefix="s1ds")
    assert c_missing.train_idx == [] and c_missing.missing == 3


def test_a_crop_cuts_mel_mu_and_contour_at_the_same_frames(tmp_path):
    cache_dir, ctr_dir = make_data(tmp_path, [("a_001", 300, 1, "A")])
    c = t2.S2Cache(cache_dir, ctr_dir)
    mu, mel, spk, ctr, cid = c.crop(0, 100, np.random.RandomState(5))
    assert mu.shape == mel.shape == (N, 100) and ctr.shape == (3, 100) and cid == "a_001"
    o = int(round(float(mel[0, 0])))  # the mel carries the frame index (float16 exact below 2048)
    assert np.allclose(mel[0], np.arange(o, o + 100), atol=0.5)
    idx = np.arange(o, o + 100, dtype=np.float32)
    assert np.allclose(ctr[1], (idx % 4 < 3).astype(np.float32)) and np.allclose(ctr[2], np.cos(idx / 7.0) * 5, atol=1e-2)  # clip 0 has phase 0
    full_mu, full_mel, _, full_ctr, _ = c.clip(0)
    assert full_ctr.shape == (3, 300) and np.allclose(full_ctr[:, o : o + 100], ctr, atol=1e-2)


def test_x_vector_swap_takes_a_same_recording_same_speaker_partner_and_otherwise_keeps_the_own(tmp_path):
    v1 = unit(1); near = v1 + 0.15 * unit(2); near /= np.linalg.norm(near)
    spec = [("rec1_001", 300, 1, "A"), ("rec1_002", 300, 1, "A"), ("rec2_001", 300, 3, "A"), ("rec3_001", 300, 5, "A"), ("rec3_002", 300, 6, "A")]
    cache_dir, ctr_dir = make_data(tmp_path, spec)
    c = t2.S2Cache(cache_dir, ctr_dir)
    ix = {x: i for i, x in enumerate(c.ids)}
    spk, swapped = c.swapped_spk(ix["rec1_001"], np.random.RandomState(0))
    assert swapped and np.allclose(spk, c.spk_of(ix["rec1_002"]))  # same recording, same speaker vector
    spk, swapped = c.swapped_spk(ix["rec2_001"], np.random.RandomState(0))
    assert not swapped and np.allclose(spk, c.spk_of(ix["rec2_001"]))  # alone in its recording
    spk, swapped = c.swapped_spk(ix["rec3_001"], np.random.RandomState(0))
    assert not swapped  # same recording but a different speaker (cosine below the bound)
    r1, r2 = np.random.RandomState(7), np.random.RandomState(7)
    c.swapped_spk(ix["rec1_001"], r1); c.swapped_spk(ix["rec2_001"], r2)
    assert r1.rand() == r2.rand()  # the generator is consumed the same whether a partner exists or not


def args_for(cache_dir, ctr_dir, out, **kw):
    a = dict(cache=cache_dir, ctr=ctr_dir, out=str(out), bs=4, frames=100, lr=1e-3, proj_lr=1e-2, warmup=5, min_lr_frac=0.1, cfg_drop=0.0, ctr_drop=0.0, swap_prob=1.0, swap_min_cos=0.6, swap_min_cos_other=0.7, seed=0, amp=False,
             ckpt_every=0, eval_every=0, log_every=0, total_steps=20, prefetch=0, source_temp=0.5, source_weights=None)
    a.update(kw)
    a["ckpt_path"] = os.path.join(a["out"], "ckpt.pt")
    os.makedirs(a["out"], exist_ok=True)
    return type("A", (), a)()


def tiny_model():
    torch.manual_seed(0)
    est = CausalConditionalDecoder(in_channels=4 * N, out_channels=N, channels=[16], dropout=0.0, attention_head_dim=8, n_blocks=1, num_mid_blocks=1, num_heads=2, act_fn="gelu")
    affine = torch.nn.Linear(192, N).requires_grad_(False)
    return ContourEstimator(est, mu_channels=N), affine


def test_a_batch_depends_on_seed_and_step_only_and_a_reader_thread_ahead_changes_nothing(tmp_path):
    spec = [(f"r{k}_{j:03d}", 300, k, "A") for k in range(3) for j in range(3)]
    cache_dir, ctr_dir = make_data(tmp_path, spec)
    cache = t2.S2Cache(cache_dir, ctr_dir)
    a = args_for(cache_dir, ctr_dir, tmp_path / "o", cfg_drop=0.3, ctr_drop=0.3)
    sampler = t1.HierarchicalSampler(cache.ids, cache.source, cache.train_idx, 0.5, None)
    b1, b2 = t2.make_batch(cache, sampler, a, 7), t2.make_batch(cache, sampler, a, 7)
    for k in ("mu", "x1", "spk", "ctr", "t", "z0", "cfg_keep", "ctr_keep"):
        assert torch.equal(b1[k], b2[k]), k
    assert not torch.equal(b1["x1"], t2.make_batch(cache, sampler, a, 8)["x1"])
    assert b1["ctr"].shape == (4, 3, 100) and set(b1["cfg_keep"].tolist()) <= {0.0, 1.0}


def run(cache_dir, ctr_dir, out, steps, stop_at=None, resume=False, **kw):
    cache = t2.S2Cache(cache_dir, ctr_dir)
    a = args_for(cache_dir, ctr_dir, out, total_steps=steps, **kw)
    sampler = t1.HierarchicalSampler(cache.ids, cache.source, cache.train_idx, 0.5, None)
    model, affine = tiny_model()
    state = {"n": 0}

    def stop():
        state["n"] += 1
        return stop_at is not None and state["n"] > stop_at

    res = t2.train_loop(model, affine, cache, sampler, a, torch.device("cpu"), resume=resume, should_stop=stop if stop_at is not None else None, log=lambda m: None)
    return model, res


def test_a_stopped_and_resumed_run_ends_with_exactly_the_weights_of_an_uninterrupted_one(tmp_path):
    spec = [(f"r{k}_{j:03d}", 300, k, "A") for k in range(3) for j in range(3)]
    cache_dir, ctr_dir = make_data(tmp_path, spec)
    full, _ = run(cache_dir, ctr_dir, tmp_path / "full", 8, cfg_drop=0.2, ctr_drop=0.25)
    part, res = run(cache_dir, ctr_dir, tmp_path / "split", 8, stop_at=3, cfg_drop=0.2, ctr_drop=0.25)
    assert res["finished"] is False and res["step"] == 3
    resumed, res2 = run(cache_dir, ctr_dir, tmp_path / "split", 8, resume=True, cfg_drop=0.2, ctr_drop=0.25)
    assert res2["finished"] and res2["step"] == 8
    for (n, p), (_, q) in zip(full.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(p, q), n


def test_training_learns_to_use_the_contour_when_the_target_depends_on_it_only(tmp_path):
    spec = [(f"r{k}_{j:03d}", 300, k, "A") for k in range(4) for j in range(4)]
    cache_dir, ctr_dir = make_data(tmp_path, spec, toy=True)
    cache = t2.S2Cache(cache_dir, ctr_dir)
    rows = {"A": cache.train_idx[:6]}
    model, affine = tiny_model()
    ev0 = t2.evaluate(model, affine, cache, rows, 100, torch.device("cpu"), False)["_mean"]
    assert abs(ev0["gain_zero"]) < 1e-6 and abs(ev0["gain_other"]) < 1e-6  # step 0: the contour projection is zero, so the contour changes nothing
    a = args_for(cache_dir, ctr_dir, tmp_path / "o", total_steps=500, bs=8, ctr_drop=0.25)
    sampler = t1.HierarchicalSampler(cache.ids, cache.source, cache.train_idx, 0.5, None)
    res = t2.train_loop(model, affine, cache, sampler, a, torch.device("cpu"), log=lambda m: None)
    assert res["finished"] and res["loss_last"] < res["loss_first"]
    ev1 = t2.evaluate(model, affine, cache, rows, 100, torch.device("cpu"), False)["_mean"]
    assert ev1["gain_zero"] > 0.1 and ev1["gain_other"] > 0.1, ev1  # the true contour explains the target, a zero or a foreign contour does not
    assert ev1["loss_true"] < ev1["loss_zero"] < 10 and float(model.proj.weight.abs().max()) > 0.05


def test_dropout_zeroes_the_contour_together_with_mu_and_alone(tmp_path):
    spec = [(f"r{k}_{j:03d}", 300, k, "A") for k in range(3) for j in range(3)]
    cache_dir, ctr_dir = make_data(tmp_path, spec)
    cache = t2.S2Cache(cache_dir, ctr_dir)
    model, affine = tiny_model()
    torch.nn.init.normal_(model.proj.weight, std=0.5)
    a = args_for(cache_dir, ctr_dir, tmp_path / "o")
    sampler = t1.HierarchicalSampler(cache.ids, cache.source, cache.train_idx, 0.5, None)
    b = t2.make_batch(cache, sampler, a, 0)
    seen = {}
    orig = model.forward

    def spy(y, mask, mu, t, spks, cond, contour=None, **kw):
        seen.update(mu=mu.clone(), spks=spks.clone(), contour=contour.clone())
        return orig(y, mask, mu, t, spks, cond, contour=contour, **kw)

    model.forward = spy
    b["cfg_keep"] = torch.tensor([1.0, 0.0, 1.0, 1.0]); b["ctr_keep"] = torch.tensor([1.0, 1.0, 0.0, 1.0])
    t2.fm_loss(model, affine, b, torch.device("cpu"), False)
    assert seen["mu"][1].abs().sum() == 0 and seen["spks"][1].abs().sum() == 0 and seen["contour"][1].abs().sum() == 0  # the guidance dropout zeroes everything, the contour too
    assert seen["contour"][2].abs().sum() == 0 and seen["mu"][2].abs().sum() > 0 and seen["spks"][2].abs().sum() > 0  # contour dropout alone
    assert seen["contour"][0].abs().sum() > 0 and seen["contour"][3].abs().sum() > 0


def test_neighbours_are_same_group_similar_vectors_sorted_and_never_the_clip_itself():
    import build_s2_partners as bp

    base = unit(1)
    near = base + 0.3 * unit(2); near /= np.linalg.norm(near)
    far = unit(3)
    spk = np.stack([base, near, far, base, unit(4)]).astype(np.float32)
    groups = ["a", "a", "a", "b", "a"]  # clip 3 is the same vector as clip 0 but in another source
    nbr, cos = bp.neighbours(spk, groups, k=3, min_cos=0.7)
    assert nbr[0, 0] == 1 and cos[0, 0] > 0.9 and 3 not in nbr[0]  # the other source is never a candidate
    assert (nbr[0, 1:] == -1).all() and (nbr[2] == -1).all() and (nbr[4] == -1).all()  # nothing else is close
    assert nbr[1, 0] == 0
    assert nbr[3, 0] == -1  # alone in its source
    for i in range(len(spk)):
        assert i not in nbr[i]


def test_a_partners_file_gives_clips_alone_in_their_recording_a_swap_partner(tmp_path):
    import build_s2_partners as bp

    v = unit(1); w = v + 0.1 * unit(2); w /= np.linalg.norm(w)
    spec = [("recA_001", 300, 1, "S"), ("recB_001", 300, 1, "S"), ("recC_001", 300, 7, "S")]  # A and B: same speaker, different recordings; C: another speaker
    cache_dir, ctr_dir = make_data(tmp_path, spec)
    c0 = t2.S2Cache(cache_dir, ctr_dir)
    nbr, cos = bp.neighbours(np.stack([c0.spk_of(i) for i in range(c0.n_clips)]), [c0.source[i] for i in range(c0.n_clips)], k=2, min_cos=0.7)
    np.savez(tmp_path / "partners.npz", ids=np.array(c0.ids, dtype=object), source=np.array(c0.source, dtype=object), nbr=nbr, cos=cos.astype(np.float16))
    c = t2.S2Cache(cache_dir, ctr_dir, partners_path=str(tmp_path / "partners.npz"))
    ix = {x: i for i, x in enumerate(c.ids)}
    assert c0.swapped_spk(ix["recA_001"], np.random.RandomState(0))[1] is False  # without the file: alone in its recording
    spk, swapped = c.swapped_spk(ix["recA_001"], np.random.RandomState(0))
    assert swapped and np.allclose(spk, c.spk_of(ix["recB_001"]))
    assert c.swapped_spk(ix["recC_001"], np.random.RandomState(0))[1] is False  # a different speaker is nobody's partner


def test_flat_partner_swap_prefers_a_flatter_clip_of_the_same_speaker_only_when_asked_and_consumes_the_generator_the_same(tmp_path):
    spec = [(f"rec1_{j:03d}", 300, 1, "A") for j in range(4)]  # one speaker, one recording
    cache_dir, ctr_dir = make_data(tmp_path, spec)
    m = dict(np.load(os.path.join(ctr_dir, "s1ds_000_0000.ctr.meta.npz")))
    m["f0_sd_st"] = np.array([5.0, 1.0, 4.9, 5.1], dtype=np.float32)  # clip 1 is the flat one
    np.savez(os.path.join(ctr_dir, "s1ds_000_0000.ctr.meta.npz"), **m)
    c = t2.S2Cache(cache_dir, ctr_dir)
    base = unit(1)

    def spk_of(k):  # one speaker, but a distinct vector per clip so that the chosen partner can be told apart
        v = base + 0.2 * unit(100 + k)
        return (v / np.linalg.norm(v)).astype(np.float32)

    c.spk_of = spk_of
    for i in (0, 2, 3):
        spk, swapped = c.swapped_spk(i, np.random.RandomState(i), flat_prob=1.0, flat_margin=1.5)
        assert swapped and np.array_equal(spk, c.spk_of(1))  # always the flat partner (the only one 1.5 st lower)
    assert c.flat_swaps == 3
    spk, swapped = c.swapped_spk(1, np.random.RandomState(0), flat_prob=1.0)  # the flat clip has no flatter partner: any other
    assert swapped
    seen = {tuple(c.swapped_spk(0, np.random.RandomState(s))[0][:3]) for s in range(30)}  # flat_prob 0: the old behaviour, any of the 3 partners
    assert len(seen) == 3
    n_before = c.flat_swaps
    c.swapped_spk(0, np.random.RandomState(0), flat_prob=0.0)
    assert c.flat_swaps == n_before
    r1, r2 = np.random.RandomState(7), np.random.RandomState(7)
    c.swapped_spk(0, r1, flat_prob=0.5); c.swapped_spk(0, r2, flat_prob=0.5, flat_margin=100.0)  # no flat candidate in the second
    assert r1.rand() == r2.rand()


def test_a_run_with_a_frozen_estimator_trains_only_the_adapter_and_still_learns_the_contour_toy(tmp_path):
    spec = [(f"r{k}_{j:03d}", 300, k, "A") for k in range(4) for j in range(4)]
    cache_dir, ctr_dir = make_data(tmp_path, spec, toy=True)
    cache = t2.S2Cache(cache_dir, ctr_dir)
    torch.manual_seed(0)
    est = CausalConditionalDecoder(in_channels=4 * N, out_channels=N, channels=[16], dropout=0.0, attention_head_dim=8, n_blocks=1, num_mid_blocks=1, num_heads=2, act_fn="gelu")
    model = ContourEstimator(est, mu_channels=N, hidden=8, freeze_backbone=True)
    affine = torch.nn.Linear(192, N).requires_grad_(False)
    before = {k: v.clone() for k, v in model.estimator.state_dict().items()}
    a = args_for(cache_dir, ctr_dir, tmp_path / "o", total_steps=600, bs=8, ctr_drop=0.25, lr=1e-3, proj_lr=3e-3)
    opt = t2.make_optimizer(model, a)
    assert len(opt.param_groups) == 1 and sum(p.numel() for g in opt.param_groups for p in g["params"]) == model.n_added_parameters()
    sampler = t1.HierarchicalSampler(cache.ids, cache.source, cache.train_idx, 0.5, None)
    rows = {"A": cache.train_idx[:6]}
    res = t2.train_loop(model, affine, cache, sampler, a, torch.device("cpu"), log=lambda m: None)
    assert res["finished"] and res["loss_last"] < res["loss_first"]
    for k, v in model.estimator.state_dict().items():
        assert torch.equal(v, before[k]), k  # the backbone is untouched
    ev = t2.evaluate(model, affine, cache, rows, 100, torch.device("cpu"), False)["_mean"]
    assert ev["gain_zero"] > 0.1 and ev["gain_other"] > 0.01, ev  # a frozen random backbone uses the contour less well than a trainable one, but it does use it
