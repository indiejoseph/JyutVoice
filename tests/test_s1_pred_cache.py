"""Production-style training data for the S1 / S3 students (docs/intmeanflow-decoder-plan.md, "production-mu fine-tune").

The S1 cache holds `mu` from REAL speech tokens; the service feeds the decoder `mu` from the acoustic model (predicted durations, ProsodyCFM, pydips-segmented text).
`scripts/build_s1_pred_cache.py` makes the second kind from (text, x-vector) pairs, `scripts/generate_s1_teacher_mel.py` adds the teacher's own 10-step output as the target
(there is no real mel for text nobody read), and `scripts/train_s1.py` fine-tunes on both with an optional high-band weight. Pure parts only: no ONNX, no GPU.
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_s1_pred_cache as bp  # noqa: E402
import generate_s1_teacher_mel as gt  # noqa: E402
import precompute_s1_cache as pc  # noqa: E402
import train_s1 as t1  # noqa: E402


# ---- sentences ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def test_split_sentences_cuts_at_full_stops_and_drops_short_pieces():
    out = bp.split_sentences("今日天氣好好。你食咗飯未呀？好！", min_chars=4, max_chars=40)
    assert out == ["今日天氣好好。", "你食咗飯未呀？"]  # "好！" is under 4 characters


def test_split_sentences_cuts_a_long_sentence_at_commas_not_mid_word():
    text = "香港天文台預測，明日會有驟雨，市民外出時請帶備雨具，並留意最新嘅天氣資訊。"
    out = bp.split_sentences(text, min_chars=6, max_chars=20)
    assert all(6 <= len(s) <= 20 for s in out)
    assert "".join(out) == text


def test_split_sentences_never_returns_a_piece_longer_than_the_limit():
    out = bp.split_sentences("甲" * 130 + "。", min_chars=6, max_chars=50)
    assert out and all(len(s) <= 50 for s in out)


@pytest.mark.parametrize("text, ok", [
    ("今日天氣好好。", True),
    ("呢間cafe嘅coffee好好飲。", True),
    ("睇下 https://www.weather.gov.hk 嘅資料。", False),
    ("<chain_of_thoughts>諗緊</chain_of_thoughts>", False),
    ("ABCDEFGHIJKLMNOP", False),  # no Chinese at all
    ("1234567890", False),
    ("我哋 `code` 好", False),
])
def test_usable_sentence(text, ok):
    assert bp.usable_sentence(text) is ok


# ---- pairs -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

POOLS = {"news": [f"新聞句子第{i}號，今日有好多消息。" for i in range(400)], "mce": [f"我想買個 phone，第{i}款。" for i in range(200)], "zjg": [f"話說當年第{i}回。" for i in range(100)]}
VOICE_TRAIN = [(f"tr{i}", np.eye(192, dtype=np.float32)[i]) for i in range(10)]
VOICE_EVAL = [(f"ev{i}", np.eye(192, dtype=np.float32)[100 + i]) for i in range(3)]


def make_pairs(**kw):
    args = dict(pools=POOLS, weights={"news": 2, "mce": 1, "zjg": 1}, voices_train=VOICE_TRAIN, voices_eval=VOICE_EVAL, n=300, seed=0, eval_mod=20, onnx_names=("d", "c"), length_scale=(0.95, 1.25))
    args.update(kw)
    return bp.sample_pairs(**args)


def test_pairs_are_deterministic_and_unique():
    a, b = make_pairs(), make_pairs()
    assert [(p["id"], p["text"], p["voice"], p["onnx"], p["length_scale"]) for p in a] == [(p["id"], p["text"], p["voice"], p["onnx"], p["length_scale"]) for p in b]
    assert len({p["id"] for p in a}) == len(a)
    assert len({p["text"] for p in a}) == len(a)  # a text is used once


def test_eval_texts_are_never_training_texts_and_eval_pairs_use_eval_voices():
    pairs = make_pairs()
    ev = [p for p in pairs if p["is_eval"]]
    tr = [p for p in pairs if not p["is_eval"]]
    assert ev and tr
    assert not ({p["text"] for p in ev} & {p["text"] for p in tr})
    assert all(p["voice"].startswith("ev") for p in ev) and all(p["voice"].startswith("tr") for p in tr)
    assert all(bp.text_is_eval(p["text"], 20) for p in ev) and not any(bp.text_is_eval(p["text"], 20) for p in tr)


def test_pairs_follow_the_pool_weights_and_label_the_source():
    pairs = make_pairs(n=360)
    counts = {s: sum(1 for p in pairs if p["source"] == s) for s in ("pred_news", "pred_mce", "pred_zjg")}
    assert sum(counts.values()) == len(pairs)
    assert counts["pred_news"] > counts["pred_mce"] > 0 and counts["pred_zjg"] > 0
    assert 0.35 < counts["pred_news"] / len(pairs) < 0.65  # weight 2 of 4


def test_pairs_vary_length_scale_inside_the_range_and_use_both_acoustic_models():
    pairs = make_pairs()
    ls = [p["length_scale"] for p in pairs]
    assert min(ls) >= 0.95 and max(ls) <= 1.25 and max(ls) - min(ls) > 0.1
    assert {p["onnx"] for p in pairs} == {"d", "c"}


def test_a_small_pool_gives_fewer_pairs_not_an_error():
    pairs = make_pairs(pools={"news": ["今日天氣好好。", "你食咗飯未呀？"]}, weights={"news": 1}, n=50, eval_mod=0)
    assert len(pairs) == 2


# ---- part writer: explicit eval flag, speaker lookup -------------------------------------------------------------------------------------------------------------------------------

def rows(n, flags=None):
    out = []
    for i in range(n):
        out.append(dict(mel=np.full((5 + i, 80), i, np.float16), mu=np.full((5 + i, 80), -i, np.float16), spk=np.eye(192, dtype=np.float32)[i], id=f"c{i}", source="pred_news", duration=1.0, lang="yue",
                        **({"is_eval": flags[i]} if flags is not None else {})))
    return out


def test_write_part_uses_an_explicit_eval_flag_when_the_row_has_one(tmp_path):
    pc.write_part(str(tmp_path / "p_000"), rows(4, flags=[True, False, False, True]), eval_mod=50)
    cache = pc.S1Cache(str(tmp_path))
    assert [cache.ids[i] for i in cache.eval_idx] == ["c0", "c3"] and [cache.ids[i] for i in cache.train_idx] == ["c1", "c2"]


def test_write_part_without_flags_still_hashes_the_id(tmp_path):
    pc.write_part(str(tmp_path / "p_000"), rows(6), eval_mod=3)
    cache = pc.S1Cache(str(tmp_path))
    assert sorted(cache.ids[i] for i in cache.eval_idx) == sorted(f"c{i}" for i in range(6) if pc.is_eval(f"c{i}", 3))


def test_cache_spk_returns_the_vector_without_reading_the_arrays(tmp_path):
    pc.write_part(str(tmp_path / "p_000"), rows(3), eval_mod=0)
    cache = pc.S1Cache(str(tmp_path))
    assert np.allclose(cache.spk(2), np.eye(192, dtype=np.float32)[2])
    assert not cache._open  # nothing was mapped


# ---- stage 1 parts (mu only) and stage 2 (teacher mel) ------------------------------------------------------------------------------------------------------------------------------

def test_stage1_part_roundtrip(tmp_path):
    items = [dict(id="a", source="pred_news", text="甲乙丙丁戊己。", spk=np.eye(192, dtype=np.float32)[0], mu=np.ones((7, 80), np.float16), is_eval=False, onnx="d", length_scale=1.1, prepared="甲乙丙 丁戊己 。"),
             dict(id="b", source="pred_mce", text="我 phone", spk=np.eye(192, dtype=np.float32)[1], mu=np.full((3, 80), 2, np.float16), is_eval=True, onnx="c", length_scale=1.0, prepared="我 phone")]
    bp.write_stage1(str(tmp_path / "s1_000"), items)
    got = bp.read_stage1(str(tmp_path / "s1_000"))
    assert [g["id"] for g in got] == ["a", "b"] and [g["mu"].shape for g in got] == [(7, 80), (3, 80)]
    assert got[1]["is_eval"] is True and got[0]["text"] == "甲乙丙丁戊己。" and got[1]["onnx"] == "c"
    assert np.allclose(got[1]["spk"], np.eye(192, dtype=np.float32)[1])


def test_fill_part_adds_the_teachers_output_as_mel_and_keeps_everything_else(tmp_path):
    items = [dict(id=f"x{i}", source="pred_news", text="t", spk=np.eye(192, dtype=np.float32)[i], mu=np.full((6 + i, 80), i, np.float16), is_eval=bool(i % 2), onnx="d", length_scale=1.1, prepared="t") for i in range(3)]
    bp.write_stage1(str(tmp_path / "stage_000"), items)
    seen = []

    def teacher(mu, spk):  # (80, T) float32, (192,) -> (80, T): the teacher's own output
        seen.append((mu.shape, float(spk.sum())))
        return mu * 2 + 1

    assert gt.fill_part(str(tmp_path / "stage_000"), str(tmp_path / "pred_000"), teacher) is True
    assert gt.fill_part(str(tmp_path / "stage_000"), str(tmp_path / "pred_000"), teacher) is False  # already done: skipped
    assert len(seen) == 3
    cache = pc.S1Cache(str(tmp_path), prefix="pred_")
    assert cache.n_clips == 3 and [cache.index[i][2] for i in range(3)] == [6, 7, 8]
    mu, mel, spk, cid = cache.clip(1)
    assert cid == "x1" and np.allclose(mu, 1) and np.allclose(mel, 3) and mu.shape == (80, 7)
    assert [cache.ids[i] for i in cache.eval_idx] == ["x1"]


# ---- training: init from the S1 student, high-band weight --------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 4, 7])
def test_shards_partition_the_stage_parts_without_overlap(n):
    parts = [f"stage_{i:04d}" for i in range(59)]
    shards = [gt.select_shard(parts, f"{k}/{n}") for k in range(n)]
    assert sorted(p for sh in shards for p in sh) == parts
    assert all(len(set(a) & set(b)) == 0 for i, a in enumerate(shards) for b in shards[i + 1 :])


@pytest.mark.parametrize("spec", ["4/4", "-1/4", "0/0"])
def test_a_shard_outside_the_range_is_refused(spec):
    with pytest.raises(ValueError):
        gt.select_shard(["a", "b"], spec)


def test_channel_weights_default_is_flat_and_alpha_boosts_the_4_to_8_khz_bins():
    assert torch.equal(t1.channel_weights(0.0), torch.ones(80))
    w = t1.channel_weights(2.0)
    assert torch.equal(w[:62], torch.ones(62)) and torch.equal(w[62:], torch.full((18,), 3.0))


def test_weighted_loss_equals_the_plain_loss_at_alpha_zero_and_weights_the_band():
    torch.manual_seed(0)
    pred, target = torch.randn(2, 80, 10), torch.randn(2, 80, 10)
    mask = torch.ones(2, 1, 10)
    mask[1, :, 6:] = 0
    plain = (((pred - target) ** 2 * mask).sum() / (mask.sum() * pred.shape[1]))
    assert torch.allclose(t1.masked_velocity_loss(pred, target, mask, t1.channel_weights(0.0)), plain)
    err = torch.zeros(2, 80, 10)
    err[:, 70, :] = 1.0  # error only in a high-band bin
    low = torch.zeros(2, 80, 10)
    low[:, 10, :] = 1.0  # the same error in a low-band bin
    w = t1.channel_weights(3.0)
    assert t1.masked_velocity_loss(err, torch.zeros_like(err), mask, w) > 3.5 * t1.masked_velocity_loss(low, torch.zeros_like(low), mask, w)


def test_load_init_student_is_strict_and_returns_the_number_of_tensors(tmp_path):
    est = torch.nn.Linear(3, 3)
    torch.save(torch.nn.Linear(3, 3).state_dict(), tmp_path / "w.pt")
    assert t1.load_init_student(est, str(tmp_path / "w.pt")) == 2
    torch.save({"weight": torch.zeros(3, 3)}, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError):
        t1.load_init_student(est, str(tmp_path / "bad.pt"))


# ---- inputs written where the data is (Genkai), read where the production front end is (the image) --------------------------------------------------------------------------------------------

def test_inputs_roundtrip_pools_and_voices(tmp_path):
    pools = {"news": ["今日天氣好好。", "你食咗飯未呀？"], "mce": ["我想買個 phone。"]}
    bp.save_inputs(str(tmp_path), pools, VOICE_TRAIN[:3], VOICE_EVAL[:2])
    p2, vt, ve = bp.load_inputs(str(tmp_path))
    assert p2 == pools
    assert [v for v, _ in vt] == ["tr0", "tr1", "tr2"] and [v for v, _ in ve] == ["ev0", "ev1"]
    assert np.allclose(vt[1][1], VOICE_TRAIN[1][1]) and vt[1][1].dtype == np.float32


def test_cap_pool_keeps_a_deterministic_subset_and_leaves_small_pools_alone():
    texts = [f"句子{i}。" for i in range(100)]
    a, b = bp.cap_pool(texts, 30, seed=1), bp.cap_pool(texts, 30, seed=1)
    assert a == b and len(a) == 30 and set(a) <= set(texts) and bp.cap_pool(texts, 30, seed=2) != a
    assert bp.cap_pool(texts[:10], 30, seed=1) == texts[:10]


# ---- batch mix: a share of the draws from the production-style sources -------------------------------------------------------------------------------------------------------------------------

def test_prefix_share_rescales_the_two_groups_and_keeps_the_proportions_inside_each():
    sources = ["cv", "zjg", "pred_news", "pred_mce"]
    p = np.array([0.4, 0.4, 0.15, 0.05])
    q = t1.prefix_share(sources, p, "pred_", 0.5)
    assert np.isclose(q.sum(), 1.0) and np.isclose(q[2] + q[3], 0.5) and np.isclose(q[0] + q[1], 0.5)
    assert np.isclose(q[2] / q[3], 3.0) and np.isclose(q[0] / q[1], 1.0)


def test_prefix_share_is_a_no_op_without_a_matching_source_or_without_a_share():
    p = np.array([0.7, 0.3])
    assert np.allclose(t1.prefix_share(["a", "b"], p, "pred_", 0.5), p)
    assert np.allclose(t1.prefix_share(["a", "pred_b"], p, "pred_", None), p)
    assert np.allclose(t1.prefix_share(["pred_a", "pred_b"], p, "pred_", 0.5), p)  # every source matches: nothing to balance


def test_rotate_jobs_starts_in_the_middle_and_keeps_every_job():
    jobs = list(range(10))
    assert bp.rotate_jobs(jobs, 0) == jobs
    assert bp.rotate_jobs(jobs, 6) == [6, 7, 8, 9, 0, 1, 2, 3, 4, 5]
    assert bp.rotate_jobs(jobs, 25) == jobs  # past the end: unchanged
    assert bp.rotate_jobs([], 3) == []


def test_limit_pydips_threads_changes_only_the_default_thread_count():
    class FakeBert:
        def cut_batch(self, batch, output=None, normalize=True, n_threads=8):
            return n_threads

    assert FakeBert().cut_batch(["x"]) == 8
    assert bp.limit_pydips_threads(FakeBert, 1) is True
    assert FakeBert().cut_batch(["x"]) == 1 and FakeBert().cut_batch(["x"], n_threads=3) == 3  # an explicit count still wins
    assert bp.limit_pydips_threads(type("Other", (), {"cut_batch": lambda self, b, n_threads=2: n_threads}), 1) is True


def test_limit_pydips_threads_leaves_a_class_without_that_default_alone():
    class NoDefault:
        def cut_batch(self, batch):
            return 0

    assert bp.limit_pydips_threads(NoDefault, 1) is False
