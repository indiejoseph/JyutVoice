"""scripts/train_s3.py (stage S3): the student starts as T2 plus an identity mixer, a super-batch is a function of (seed, index), contour dropout reaches the teacher and the student alike, exact resume,
the loss only trains the student, and the evaluation sees whether a student follows the contour."""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import distill_intmeanflow as dm  # noqa: E402
import train_s1 as t1  # noqa: E402
import train_s2 as t2  # noqa: E402
import train_s3 as t3  # noqa: E402
from jyutvoice.flow import contour as ct  # noqa: E402
from jyutvoice.flow.contour import ContourEstimator  # noqa: E402
from jyutvoice.flow.decoder import CausalConditionalDecoder  # noqa: E402
from test_train_s2 import N, make_data  # noqa: E402

CPU = torch.device("cpu")


def tiny_teacher(proj_std=0.5):
    """A random small ContourEstimator whose contour projection is NOT zero (T2 after training), with the decoder's noise buffer."""
    torch.manual_seed(0)
    est = CausalConditionalDecoder(in_channels=4 * N, out_channels=N, channels=[16], dropout=0.0, attention_head_dim=8, n_blocks=1, num_mid_blocks=1, num_heads=2, act_fn="gelu")
    m = ContourEstimator(est, mu_channels=N)
    torch.nn.init.normal_(m.proj.weight, std=proj_std)
    m.rand_noise = torch.randn(1, N, 400, generator=torch.Generator().manual_seed(3))
    affine = torch.nn.Linear(192, N).requires_grad_(False)
    return m.eval().requires_grad_(False), affine


def args_for(out, **kw):
    a = dict(out=str(out), bs=4, frames=100, lr=1e-3, warmup=5, min_lr_frac=0.1, group_steps=2, native_steps=10, cfg=0.7, w_contour=1.0, ctr_drop=0.25, swap_prob=1.0, swap_min_cos=0.6, swap_min_cos_other=0.7, seed=0,
             amp=False, ckpt_every=0, eval_every=0, log_every=0, total_steps=8, prefetch=0)
    a.update(kw)
    a["ckpt_path"] = os.path.join(a["out"], "ckpt.pt")
    os.makedirs(a["out"], exist_ok=True)
    return type("A", (), a)()


def data(tmp_path):
    spec = [(f"r{k}_{j:03d}", 300, k, "A") for k in range(3) for j in range(3)]
    cache_dir, ctr_dir = make_data(tmp_path, spec)
    cache = t2.S2Cache(cache_dir, ctr_dir)
    return cache, t1.HierarchicalSampler(cache.ids, cache.source, cache.train_idx, 0.5, None)


def test_the_student_starts_as_the_teacher_plus_an_identity_mixer_with_the_same_contour_response():
    teacher, affine = tiny_teacher()
    student = t3.student_from_teacher(teacher)
    assert student.estimator.time_embed_mixer is not None and teacher.estimator.time_embed_mixer is None
    assert torch.equal(student.proj.weight, teacher.proj.weight) and all(p.requires_grad for p in student.parameters()) and not any(p.requires_grad for p in teacher.parameters())
    g = torch.Generator().manual_seed(1)
    z, mu, ctr = torch.randn(2, N, 60, generator=g), torch.randn(2, N, 60, generator=g), torch.randn(2, 3, 60, generator=g)
    mask, c, cond, t = torch.ones(2, 1, 60), affine(torch.randn(2, 192, generator=g)), torch.zeros(2, N, 60), torch.tensor([0.3, 0.6])
    student.eval()
    with torch.no_grad():
        vt = teacher(z, mask, mu, t, c, cond, contour=ctr)
        vs = student(z, mask, mu, t, c, cond, contour=ctr, r=t)  # r == t: the instantaneous velocity
        vs0 = student(z, mask, mu, t, c, cond, contour=torch.zeros_like(ctr), r=t)
    assert torch.allclose(vs, vt, atol=1e-5)
    assert (vs - vs0).abs().max() > 1e-3  # and the contour matters to it


def test_a_superbatch_depends_on_seed_and_index_only_and_a_zeroed_contour_is_a_draw_of_it(tmp_path):
    cache, sampler = data(tmp_path)
    a = args_for(tmp_path / "o", ctr_drop=0.5)
    s1, s2 = t3.make_superbatch(cache, sampler, a, 3), t3.make_superbatch(cache, sampler, a, 3)
    for u, v in zip(s1[:9], s2[:9]):
        assert torch.equal(u, v)
    assert s1[4].shape == (8, 3, 100) and s1[0].shape == (8, N, 100) and set(s1[8].tolist()) <= {0.0, 1.0}
    assert not torch.equal(s1[1], t3.make_superbatch(cache, sampler, a, 4)[1])
    keeps = torch.cat([t3.make_superbatch(cache, sampler, a, k)[8] for k in range(40)])
    assert 0.35 < float(keeps.mean()) < 0.65  # ctr_drop 0.5 keeps about half
    a0 = args_for(tmp_path / "o2", ctr_drop=0.0)
    assert float(t3.make_superbatch(cache, sampler, a0, 0)[8].min()) == 1.0


def test_the_loss_trains_the_student_only_and_a_dropped_contour_is_zero_for_the_teacher_and_the_student(tmp_path):
    cache, sampler = data(tmp_path)
    teacher, affine = tiny_teacher()
    student = t3.student_from_teacher(teacher)
    a = args_for(tmp_path / "o")
    mu, x1, spk, mask, ctr, t, r, z0, keep, groups, order = t3.make_superbatch(cache, sampler, a, 0)
    keep = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    seen = {"teacher": [], "student": []}
    for name, model in (("teacher", teacher), ("student", student)):
        orig = model.forward

        def spy(*args, _o=orig, _n=name, contour=None, **kw):
            seen[_n].append(contour.clone())
            return _o(*args, contour=contour, **kw)

        model.forward = spy
    loss = t3.distill_loss(teacher, student, affine, mu, x1, spk, mask, ctr, t, r, z0, keep, a, CPU)
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0
    for name in ("teacher", "student"):
        for c in seen[name]:
            c = c[:8]  # the teacher's batch is stacked (conditional, unconditional): its first rows are the batch
            assert c[keep == 0].abs().sum() == 0 and c[keep == 1].abs().sum() > 0, name
    assert all(p.grad is None for p in teacher.parameters())
    assert student.proj.weight.grad is not None and student.estimator.time_embed_mixer.weight.grad is not None


def test_contour_guidance_costs_a_third_branch_only_when_the_weight_is_not_one(tmp_path):
    cache, sampler = data(tmp_path)
    teacher, affine = tiny_teacher()
    student = t3.student_from_teacher(teacher)
    sizes = {}
    for w in (1.0, 2.0):
        a = args_for(tmp_path / f"o{w}", w_contour=w)
        mu, x1, spk, mask, ctr, t, r, z0, keep, _, _ = t3.make_superbatch(cache, sampler, a, 0)
        batch = []
        orig = teacher.forward
        teacher.forward = lambda *args, _o=orig, **kw: (batch.append(args[0].shape[0]), _o(*args, **kw))[1]
        t3.distill_loss(teacher, student, affine, mu, x1, spk, mask, ctr, t, r, z0, keep, a, CPU)
        teacher.forward = orig
        sizes[w] = max(batch)
    assert sizes[2.0] == sizes[1.0] // 2 * 3  # 2 -> 3 branches per teacher step


def run(cache, sampler, out, steps, stop_at=None, resume=False):
    teacher, affine = tiny_teacher()
    student = t3.student_from_teacher(teacher)
    a = args_for(out, total_steps=steps)
    state = {"n": 0}

    def stop():
        state["n"] += 1
        return state["n"] > stop_at

    res = t3.train_loop(teacher, student, affine, cache, sampler, a, CPU, resume=resume, should_stop=stop if stop_at is not None else None, log=lambda m: None)
    return student, res


def test_a_stopped_and_resumed_run_ends_with_exactly_the_weights_of_an_uninterrupted_one(tmp_path):
    cache, sampler = data(tmp_path)
    full, res = run(cache, sampler, tmp_path / "full", 8)
    assert res["finished"] and res["step"] == 8 and res["steps_run"] == 8
    part, res = run(cache, sampler, tmp_path / "split", 8, stop_at=2)
    assert res["finished"] is False and res["step"] in (2, 4)  # stops at a super-batch boundary (2 steps each)
    resumed, res2 = run(cache, sampler, tmp_path / "split", 8, resume=True)
    assert res2["finished"] and res2["step"] == 8
    for (n, p), (_, q) in zip(full.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(p, q), n


def test_training_lowers_the_loss_and_the_student_stays_close_to_a_contour_following_teacher(tmp_path):
    cache, sampler = data(tmp_path)
    teacher, affine = tiny_teacher()
    student = t3.student_from_teacher(teacher)
    a = args_for(tmp_path / "o", total_steps=120, lr=2e-3, bs=8)
    res = t3.train_loop(teacher, student, affine, cache, sampler, a, CPU, log=lambda m: None)
    assert res["finished"] and res["loss_last"] < res["loss_first"]
    rows = t3.rows_for(cache, {"A": cache.train_idx[:3]})
    a.noise = teacher.rand_noise
    ev = t3.evaluate(teacher, student, affine, rows, a, CPU)
    assert set(ev) == {"A", "_mean"}
    assert ev["_mean"]["ctr_effect_t"] > 1e-3  # the teacher's output depends on the contour
    assert ev["_mean"]["l1_s1"] < 5 * ev["_mean"]["l1_t5"] + 1.0


def test_the_evaluation_gives_a_student_that_ignores_the_contour_a_ratio_of_zero(tmp_path):
    cache, _ = data(tmp_path)
    teacher, affine = tiny_teacher()
    student = t3.student_from_teacher(teacher)
    a = args_for(tmp_path / "o")
    a.noise = teacher.rand_noise
    rows = t3.rows_for(cache, {"A": cache.train_idx[:3]})
    ev_follow = t3.evaluate(teacher, student, affine, rows, a, CPU)["_mean"]
    assert ev_follow["ctr_effect_ratio"] > 0.2  # the untrained student still carries T2's contour projection
    with torch.no_grad():
        student.proj.weight.zero_()
    ev_ignore = t3.evaluate(teacher, student, affine, rows, a, CPU)["_mean"]
    assert ev_ignore["ctr_effect_s1"] == 0 and ev_ignore["ctr_effect_ratio"] == 0
    assert ev_ignore["ctr_effect_t"] == pytest.approx(ev_follow["ctr_effect_t"])  # the teacher is untouched


def test_a_student_made_from_a_frozen_backbone_adapter_teacher_trains_everything():
    torch.manual_seed(0)
    est = CausalConditionalDecoder(in_channels=4 * N, out_channels=N, channels=[16], dropout=0.2, attention_head_dim=8, n_blocks=1, num_mid_blocks=1, num_heads=2, act_fn="gelu")
    teacher = ContourEstimator(est, mu_channels=N, hidden=4, freeze_backbone=True)
    torch.nn.init.normal_(teacher.proj.weight, std=0.5)
    teacher.eval().requires_grad_(False)
    student = t3.student_from_teacher(teacher)
    student.train()
    assert student.freeze_backbone is False and student.estimator.training and all(p.requires_grad for p in student.parameters())
    assert torch.equal(student.proj.weight, teacher.proj.weight) and student.proj.net[0].weight.requires_grad
    assert teacher.freeze_backbone and not teacher.estimator.training and not any(p.requires_grad for p in teacher.parameters())  # the teacher is untouched


def test_the_student_can_start_from_an_s1_student_and_keeps_the_teachers_contour_adapter(tmp_path):
    teacher, affine = tiny_teacher()
    student = t3.student_from_teacher(teacher)
    s1 = t3.student_from_teacher(teacher)  # stands for the S1 student: the same backbone, a trained (here: random) mixer and tuned weights
    with torch.no_grad():
        for p in s1.estimator.parameters():
            p.add_(0.01 * torch.randn_like(p))
    torch.save(s1.estimator.state_dict(), tmp_path / "student_estimator.pt")
    torch.save(dict(student=s1.estimator.state_dict(), step=5), tmp_path / "ckpt.pt")
    proj_before = student.proj.weight.clone()
    for name in ("student_estimator.pt", "ckpt.pt"):
        fresh = t3.student_from_teacher(teacher)
        t3.init_student_estimator(fresh, str(tmp_path / name))
        for (k, v), (_, w) in zip(fresh.estimator.state_dict().items(), s1.estimator.state_dict().items()):
            assert torch.equal(v, w), k
        assert torch.equal(fresh.proj.weight, proj_before) and not torch.equal(fresh.estimator.time_embed_mixer.weight, student.estimator.time_embed_mixer.weight)
    bad = {k: v for k, v in s1.estimator.state_dict().items() if k != "time_embed_mixer.weight"}  # an estimator without the mixer is not an S1 student
    torch.save(bad, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError):
        t3.init_student_estimator(t3.student_from_teacher(teacher), str(tmp_path / "bad.pt"))
