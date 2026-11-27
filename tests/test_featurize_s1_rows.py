"""scripts/featurize_s1_rows.py: rows of the JyutVoice dataset parquet (16 kHz FLAC bytes, no decoder_h / spk_emb) become S1-cache rows. The decode gives 16 kHz (for the tokenizer / speaker model)
and 24 kHz (for the mel) from the same clip; clips over 30 s are cut for both; a row whose features fail is skipped, not fatal; the part layout is that of precompute_s1_cache."""
import io
import os
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import featurize_s1_rows as fr  # noqa: E402
import precompute_s1_cache as pc  # noqa: E402


def flac(seconds, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(np.arange(int(seconds * sr)) / 7.0)).astype(np.float32), sr, format="FLAC")
    return buf.getvalue()


def fake_mel(a24):
    return np.zeros((80, len(a24) // 480), dtype=np.float32)


def fake_featurize(a16):
    n = len(a16) // 640  # 25 Hz tokens
    return np.full((2 * n, 80), 0.25, dtype=np.float32), np.ones(192, dtype=np.float32)


def test_decode_gives_16k_and_24k_of_the_same_length_in_seconds():
    a16, a24 = fr.decode_clip(flac(2.0))
    assert abs(len(a16) - 32000) <= 1 and abs(len(a24) - 48000) <= 2 and a16.dtype == np.float32 and a24.dtype == np.float32
    b16, b24 = fr.decode_clip(flac(1.0, sr=24000))  # a source at another rate is brought to 16 kHz first
    assert abs(len(b16) - 16000) <= 1 and abs(len(b24) - 24000) <= 2


def test_rows_become_cache_rows_and_short_or_failing_rows_are_skipped():
    rows = [dict(id="ok", audio={"bytes": flac(6.0)}, source="cv", duration=6.0, lang="yue"), dict(id="short", audio={"bytes": flac(2.0)}, source="cv", duration=2.0, lang="yue"),
            dict(id="boom", audio={"bytes": b"not audio"}, source="cv", duration=1.0, lang="yue")]
    out, n_err = fr.process_rows(rows, fake_featurize, fake_mel, 250)
    assert [r["id"] for r in out] == ["ok"] and n_err == 1
    assert out[0]["mel"].shape[0] == out[0]["mu"].shape[0] >= 250 and out[0]["source"] == "cv" and out[0]["lang"] == "yue"
    assert abs(float(np.linalg.norm(out[0]["spk"])) - 1.0) < 1e-5


def test_long_clips_are_cut_to_30_seconds_for_both_rates():
    seen = {}

    def feat(a16):
        seen["n16"] = len(a16)
        return fake_featurize(a16)

    out, _ = fr.process_rows([dict(id="long", audio={"bytes": flac(34.0)}, source="cv", duration=34.0, lang="yue")], feat, fake_mel, 250)
    assert seen["n16"] == 30 * 16000 and out[0]["mel"].shape[0] <= 1500


def test_parts_written_for_a_row_group_can_be_read_back_with_the_cache(tmp_path):
    out, _ = fr.process_rows([dict(id=f"c{i}", audio={"bytes": flac(6.0)}, source="cv", duration=6.0, lang="yue") for i in range(3)], fake_featurize, fake_mel, 250)
    assert pc.write_part(str(tmp_path / "cv_0000"), out, eval_mod=0)
    assert pc.S1Cache(str(tmp_path)).n_clips == 3


# ---- Genkai's speech-dataset-final: Ogg Opus bytes that libsndfile may not decode, `seg_id` / raw `audio` bytes, a subset of ids, units shared by several jobs ----------------------------

def test_decode_falls_back_to_ffmpeg_when_soundfile_cannot_read_the_bytes(monkeypatch):
    """On Genkai the venv's libsndfile has no Opus: the bytes are piped through ffmpeg (16 kHz mono float) instead."""
    import shutil

    import pytest

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    calls = {"n": 0}
    real_read = sf.read

    def refuse(*a, **k):
        calls["n"] += 1
        raise RuntimeError("Format not recognised.")

    monkeypatch.setattr(fr.sf if hasattr(fr, "sf") else sf, "read", refuse)
    a16, a24 = fr.decode_clip(flac(2.0))
    monkeypatch.setattr(sf, "read", real_read)
    assert calls["n"] >= 1 and abs(len(a16) - 32000) <= 400 and abs(len(a24) - 48000) <= 600 and a16.dtype == np.float32 and float(np.abs(a16).max()) > 0.1


def test_undecodable_bytes_still_fail_so_the_row_is_counted_not_silently_empty():
    import pytest

    with pytest.raises(Exception):
        fr.decode_clip(b"not audio at all")


def _write_shard(path, ids, raw_audio=True, row_group_size=2):
    import pyarrow as pa
    import pyarrow.parquet as pq

    audio = [flac(6.0) for _ in ids] if raw_audio else [{"bytes": flac(6.0), "path": None} for _ in ids]
    pq.write_table(pa.table({"seg_id": ids, "audio": audio, "dur_s": [6.0] * len(ids), "src": ["esl"] * len(ids), "text": ["x"] * len(ids)}), path, row_group_size=row_group_size)


def test_units_are_one_per_file_and_row_group_and_rows_are_renamed(tmp_path):
    _write_shard(str(tmp_path / "a.parquet"), ["a0", "a1", "a2"])
    _write_shard(str(tmp_path / "b.parquet"), ["b0", "b1"])
    units = fr.list_units(str(tmp_path / "*.parquet"))
    assert [(os.path.basename(p), g) for p, g in units] == [("a.parquet", 0), ("a.parquet", 1), ("b.parquet", 0)]
    rows = fr.read_unit(units[0][0], units[0][1], id_col="seg_id", audio_col="audio", source_col="src", duration_col="dur_s", lang="yue", select=None)
    assert [r["id"] for r in rows] == ["a0", "a1"] and rows[0]["source"] == "esl" and rows[0]["duration"] == 6.0 and rows[0]["lang"] == "yue" and isinstance(rows[0]["audio"]["bytes"], bytes)


def test_read_unit_keeps_only_selected_ids_and_accepts_struct_audio(tmp_path):
    _write_shard(str(tmp_path / "a.parquet"), ["a0", "a1", "a2", "a3"], raw_audio=False)
    rows = fr.read_unit(str(tmp_path / "a.parquet"), 0, id_col="seg_id", audio_col="audio", source_col="src", duration_col="dur_s", lang="yue", select={"a1"})
    assert [r["id"] for r in rows] == ["a1"] and isinstance(rows[0]["audio"]["bytes"], bytes)
    assert fr.read_unit(str(tmp_path / "a.parquet"), 1, id_col="seg_id", audio_col="audio", source_col="src", duration_col="dur_s", lang="yue", select={"a1"}) == []  # nothing selected in that group


def test_claims_let_several_jobs_share_one_output_directory(tmp_path):
    assert fr.claim(str(tmp_path), "unit_0001") is True
    assert fr.claim(str(tmp_path), "unit_0001") is False  # another job already took it
    assert fr.claim(str(tmp_path), "unit_0002") is True
    assert fr.claim(None, "unit_0001") is True  # no claim directory: every job is for the caller


def test_stale_claims_are_removed_only_when_their_part_is_missing(tmp_path):
    out, claims = tmp_path / "out", tmp_path / "claims"
    out.mkdir()
    for u in ("n_000_0000", "n_000_0001", "other_000_0000"):
        assert fr.claim(str(claims), u)
    (out / "n_000_0000.meta.npz").write_bytes(b"x")  # finished
    assert fr.clear_stale_claims(str(claims), str(out), "n_") == 1  # n_000_0001 died; other_ is another set's
    assert sorted(os.listdir(claims)) == ["n_000_0000", "other_000_0000"]
    assert fr.clear_stale_claims(str(tmp_path / "none"), str(out)) == 0
