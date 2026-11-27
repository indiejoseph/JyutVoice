"""S1 distillation cache (scripts/precompute_s1_cache.py): rows of the training shards (24 kHz audio, flow-encoder frames `decoder_h`, x-vector) become memory-mappable fp16 mel / mu arrays,
so the trainer streams random crops instead of holding decoded clips in RAM. Row filters, the mel/mu length rule (the shorter of the two), the speaker vector (L2-normalised), the deterministic
eval split and the crop read-back are checked with a fake mel function (no audio stack needed)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import precompute_s1_cache as pc  # noqa: E402


def fake_mel(audio):
    """(80, T) with T = len // 480, each frame a distinct constant so a crop can be recognised."""
    t = len(audio) // 480
    return (np.arange(t, dtype=np.float32)[None, :] + np.arange(80, dtype=np.float32)[:, None] * 0.01)


def row(rid, frames, mu_frames=None, spk=True, n_mu=True):
    mu_frames = frames if mu_frames is None else mu_frames
    return dict(id=rid, audio=np.zeros(frames * 480, dtype=np.float32), decoder_h=(np.full((mu_frames, 80), 0.5, np.float32) + np.arange(mu_frames, dtype=np.float32)[:, None]) if n_mu else None,
                spk_emb=(np.arange(192, dtype=np.float32) + 1.0) if spk else None, duration=frames / 50, source="t", lang="yue")


def test_arrays_use_the_shorter_of_mel_and_mu_and_are_fp16_with_a_unit_speaker_vector():
    out = pc.row_to_arrays(row("a", 300, mu_frames=290), 250, fake_mel)
    assert out["mel"].shape == (290, 80) and out["mu"].shape == (290, 80)
    assert out["mel"].dtype == np.float16 and out["mu"].dtype == np.float16 and out["spk"].dtype == np.float32
    assert abs(float(np.linalg.norm(out["spk"])) - 1.0) < 1e-5
    out2 = pc.row_to_arrays(row("b", 280, mu_frames=300), 250, fake_mel)
    assert out2["mel"].shape[0] == 280


@pytest.mark.parametrize("kw", [dict(frames=200), dict(frames=300, spk=False), dict(frames=300, n_mu=False)])
def test_rows_that_cannot_give_a_crop_or_lack_a_field_are_skipped(kw):
    assert pc.row_to_arrays(row("x", **kw), 250, fake_mel) is None


def test_eval_split_is_deterministic_and_about_the_requested_share():
    ids = [f"clip_{i:05d}" for i in range(5000)]
    flags = [pc.is_eval(i, 50) for i in ids]
    assert flags == [pc.is_eval(i, 50) for i in ids]
    assert 0.01 < sum(flags) / len(flags) < 0.04
    assert not any(pc.is_eval(i, 0) for i in ids)  # 0 = no eval rows


def test_part_round_trip_crops_match_what_was_stored(tmp_path):
    rows = [pc.row_to_arrays(row(f"c{i}", 300 + 40 * i), 250, fake_mel) | dict(id=f"c{i}", source="s", duration=6.0 + i, lang="yue") for i in range(3)]
    pc.write_part(str(tmp_path / "p0"), rows, eval_mod=0)
    pc.write_part(str(tmp_path / "p1"), rows[:1], eval_mod=0)
    cache = pc.S1Cache(str(tmp_path))
    assert cache.n_clips == 4 and cache.total_frames == 300 + 340 + 380 + 300
    mu, mel, spk, cid = cache.clip(2)
    assert mu.shape == (80, 380) and mel.shape == (80, 380) and cid == "c2"
    rng = np.random.RandomState(0)
    mu_c, mel_c, spk_c, cid_c = cache.crop(2, 250, rng)
    assert mu_c.shape == (80, 250) and mel_c.shape == (80, 250) and spk_c.shape == (192,)
    start = int(round(mel_c[0, 0] / 1.0))  # fake mel frame k holds the value k (+0.01 per bin)
    np.testing.assert_allclose(mel_c[0], np.arange(start, start + 250, dtype=np.float32), atol=0.2)  # fp16 rounding at these magnitudes
    np.testing.assert_allclose(mu_c[0], mu[0, start : start + 250])
    assert cache.crop(0, 300, rng)[0].shape == (80, 300)  # a clip exactly as long as the crop


def test_existing_parts_are_not_rewritten(tmp_path):
    rows = [pc.row_to_arrays(row("c0", 300), 250, fake_mel)]
    rows[0].update(id="c0", source="s", duration=6.0, lang="yue")
    assert pc.write_part(str(tmp_path / "p0"), rows, eval_mod=0) is True
    mtime = os.path.getmtime(str(tmp_path / "p0.meta.npz"))
    assert pc.write_part(str(tmp_path / "p0"), rows, eval_mod=0) is False
    assert os.path.getmtime(str(tmp_path / "p0.meta.npz")) == mtime


def test_eval_and_train_indices_partition_the_clips(tmp_path):
    ids = [f"clip_{i:04d}" for i in range(300)]
    rows = []
    for i in ids:
        r = pc.row_to_arrays(row(i, 260), 250, fake_mel); r.update(id=i, source="s", duration=5.2, lang="yue"); rows.append(r)
    pc.write_part(str(tmp_path / "p0"), rows, eval_mod=50)
    cache = pc.S1Cache(str(tmp_path))
    tr, ev = cache.train_idx, cache.eval_idx
    assert sorted(tr + ev) == list(range(300)) and set(tr).isdisjoint(ev) and 1 <= len(ev) < 30
    assert all(pc.is_eval(cache.clip(j)[3], 50) for j in ev)


def test_arrow_fallback_reads_shards_that_the_installed_datasets_cannot_load(tmp_path):
    """Shards written by a newer `datasets` carry a feature type ('List') an older install rejects: the rows are read from the Arrow stream directly (audio bytes decoded to 24 kHz)."""
    import io

    import pyarrow as pa
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.sin(np.arange(4800) / 10).astype(np.float32), 24000, format="WAV")
    t = pa.table({"id": ["a", "b"], "audio": [{"bytes": buf.getvalue(), "path": None}] * 2, "decoder_h": [[[0.5] * 80] * 10, [[1.5] * 80] * 10], "spk_emb": [[0.1] * 192] * 2,
                  "duration": [0.2, 0.2], "source": ["mce", "mce"], "lang": ["yue", "en"]})
    d = tmp_path / "shard_000"
    d.mkdir()
    with pa.OSFile(str(d / "data-00000-of-00001.arrow"), "wb") as f, pa.ipc.new_stream(f, t.schema) as w:
        w.write_table(t)
    rows = list(pc._arrow_rows(str(d)))
    assert [r["id"] for r in rows] == ["a", "b"] and [r["lang"] for r in rows] == ["yue", "en"]
    assert rows[0]["audio"].shape == (4800,) and rows[0]["audio"].dtype == np.float32
    assert np.asarray(rows[1]["decoder_h"]).shape == (10, 80) and float(rows[1]["decoder_h"][0][0]) == 1.5 and len(rows[0]["spk_emb"]) == 192


def _three_clip_cache(tmp_path):
    rows = []
    for i in range(3):
        r = pc.row_to_arrays(row(f"c{i}", 300 + 40 * i), 250, fake_mel); r.update(id=f"c{i}", source="s", duration=6.0 + i, lang="yue"); rows.append(r)
    pc.write_part(str(tmp_path / "p0"), rows, eval_mod=0)


def test_excluded_ids_are_left_out_of_every_view_and_later_clips_still_read_the_right_frames(tmp_path):
    _three_clip_cache(tmp_path)
    cache = pc.S1Cache(str(tmp_path), exclude={"c0"})
    assert cache.ids == ["c1", "c2"] and cache.n_clips == 2 and cache.total_frames == 340 + 380 and cache.excluded == 1
    assert cache.train_idx == [0, 1] and cache.eval_idx == []
    mu, mel, spk, cid = cache.clip(0)  # c1 sits behind the excluded c0 in the part's arrays
    assert cid == "c1" and mu.shape == (80, 340)
    np.testing.assert_allclose(mu[0], np.full(340, 0.5, np.float32) + np.arange(340, dtype=np.float32))


def test_exclude_list_file_in_the_cache_directory_is_used_by_default(tmp_path):
    _three_clip_cache(tmp_path)
    (tmp_path / "exclude_ids.txt").write_text("c1\n\nnot_in_cache\n")
    cache = pc.S1Cache(str(tmp_path))
    assert cache.ids == ["c0", "c2"] and cache.excluded == 1
    assert pc.S1Cache(str(tmp_path), exclude=set()).ids == ["c0", "c1", "c2"]  # an explicit empty set switches the file off


def test_open_memory_maps_are_bounded_so_a_cache_of_hundreds_of_parts_does_not_run_out_of_file_descriptors(tmp_path):
    """Every open memmap holds a file descriptor; 440 parts x 2 arrays broke a 1024 limit (OSError 24) when the cache was only being summarised."""
    for k in range(12):
        rows = []
        for i in range(2):
            r = pc.row_to_arrays(row(f"p{k}c{i}", 260 + 10 * k), 250, fake_mel); r.update(id=f"p{k}c{i}", source="s", duration=5.2, lang="yue"); rows.append(r)
        pc.write_part(str(tmp_path / f"part{k:02d}"), rows, eval_mod=0)
    cache = pc.S1Cache(str(tmp_path), max_open=3)
    assert cache.n_clips == 24 and len(cache.parts) == 12 and len(cache._open) == 0  # nothing is mapped until a clip is read
    rng = np.random.RandomState(1)
    for i in list(range(24)) + list(range(23, -1, -1)):
        mu, mel, spk, cid = cache.crop(i, 250, rng)
        assert cid == f"p{i // 2}c{i % 2}" and mu.shape == (80, 250)
        assert len(cache._open) <= 3
    mu, mel, spk, cid = cache.clip(5)  # a part that was closed and mapped again still gives the same frames
    assert cid == "p2c1" and mu.shape == (80, 280)
    np.testing.assert_allclose(mu[0], np.full(280, 0.5, np.float32) + np.arange(280, dtype=np.float32))
