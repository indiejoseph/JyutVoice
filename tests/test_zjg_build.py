"""Rows from the zoengjyutgaai storytelling corpus (jyutvoice/data/zjg_build.py): which clips are kept, how the 48 kHz opus is decoded, and the row a clip becomes.

The row has the layout `TextMelDataModule` reads (like the MCE rows) plus the per-frame `silence` flags (so no separate pass is needed) and the episode of the clip.
The model-backed tests need pretrained_models/ (CAMPPlus, S3 tokenizer, flow encoder) and the silence probe; they skip without them.
Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_zjg_build.py`.
"""
import io
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")
from jyutvoice.data import zjg_build as zb  # noqa: E402

PRETRAINED = os.path.join(ROOT, "pretrained_models")
PROBE = os.path.expanduser("~/teacher/silence_probe.npz")
HAVE_MODELS = all(os.path.exists(os.path.join(PRETRAINED, f)) for f in ("campplus.onnx", "speech_tokenizer_v2.onnx", "flow_encoder.pt")) and os.path.exists(PROBE)


def opus_bytes(seconds=1.0, freq=440.0, sr=48000, amp=0.5, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    x = np.stack([x] * channels, axis=1) if channels > 1 else x
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="OGG", subtype="OPUS")
    return buf.getvalue()


def speechlike(seconds, seed=0):
    """Noise in syllable-sized bursts with gaps: enough for the tokenizer and encoder to give frames, not speech."""
    rng = np.random.default_rng(seed)
    sr = 48000
    x = rng.normal(0, 0.05, int(seconds * sr))
    env = (np.sin(2 * np.pi * 3.0 * np.arange(len(x)) / sr) > 0).astype(np.float32)
    return (x * env).astype(np.float32), sr


def wav_opus(x, sr):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="OGG", subtype="OPUS")
    return buf.getvalue()


# ----------------------------------------------------------------------------------------------------------------------------- which clips


def test_keep_clip_bounds_are_inclusive():
    assert zb.keep_clip(5.0, 5.0, 25.0) and zb.keep_clip(25.0, 5.0, 25.0) and zb.keep_clip(12.3, 5.0, 25.0)
    assert not zb.keep_clip(4.99, 5.0, 25.0) and not zb.keep_clip(25.01, 5.0, 25.0)


@pytest.mark.parametrize("bad", [None, float("nan"), -1.0])
def test_keep_clip_rejects_missing_durations(bad):
    assert not zb.keep_clip(bad, 5.0, 25.0)


def test_defaults_are_the_users_filter():
    assert (zb.MIN_DUR, zb.MAX_DUR) == (5.0, 25.0)


def test_valid_text_accepts_chinese_with_full_width_marks_only():
    assert zb.valid_text("毛澤東同志，在患病後經過多方精心治療，於一九七六年九月九日逝世。")
    assert zb.valid_text("你係咪？唔係！好，、；：")
    for bad in ["", "   ", "hello 你好", "你好 世界", "你好3個", "你好,世界", "ＡＢ"]:
        assert not zb.valid_text(bad), bad


def clip(i, dur=8.0, text="我哋去街。", episode=1, shard=0, row=None):
    return {"id": f"zjg_{i:05d}", "shard": shard, "row": i if row is None else row, "episode": episode, "duration": dur, "text": text}


def test_plan_turns_keeps_good_clips_segments_and_counts_the_rest():
    clips = [clip(0, 8.0, "我哋去街。"), clip(1, 3.0), clip(2, 30.0), clip(3, 9.0, "hello"), clip(4, 9.0, ""), clip(5, 5.0, "佢走咗。", episode=7)]
    turns, stats = zb.plan_turns(clips, segment=lambda t: " ".join(t[i : i + 2] for i in range(0, len(t), 2)))
    assert [t["id"] for t in turns] == ["zjg_00000", "zjg_00005"]
    assert turns[0]["text"] == "我哋 去街 。" and turns[1]["text"] == "佢走 咗。" and turns[1]["episode"] == 7
    assert stats == {"clips": 6, "duration": 2, "empty": 1, "invalid_text": 1, "kept": 2}


def test_plan_turns_normalises_before_judging_and_segmenting():
    turns, stats = zb.plan_turns([clip(0, 8.0, "你好　世界。")], segment=lambda t: t, normalize=lambda t: t.replace("　", ""))
    assert turns[0]["text"] == "你好世界。" and stats["kept"] == 1


def test_plan_turns_drops_a_text_that_segments_to_nothing():
    turns, stats = zb.plan_turns([clip(0, 8.0, "。")], segment=lambda t: "")
    assert turns == [] and stats["empty"] == 1


def test_plan_turns_carries_everything_the_build_needs():
    turns, _ = zb.plan_turns([clip(3, 8.5, "我哋去街。", episode=4, shard=2, row=17)], segment=lambda t: t)
    assert turns[0] == {"id": "zjg_00003", "shard": 2, "row": 17, "episode": 4, "text": "我哋去街。", "duration": 8.5}


def test_plan_tasks_chunk_consecutive_rows_of_one_shard():
    turns = [{"id": f"a{i}", "shard": 0 if i < 5 else 1, "row": i} for i in range(8)]
    tasks = zb.plan_tasks(turns, ["f0.parquet", "f1.parquet"], rows_per_shard=3)
    assert tasks == [
        {"parquet": "f0.parquet", "ids": ["a0", "a1", "a2"]},
        {"parquet": "f0.parquet", "ids": ["a3", "a4"]},
        {"parquet": "f1.parquet", "ids": ["a5", "a6", "a7"]},
    ]


def test_plan_tasks_sort_the_turns_first():
    turns = [{"id": "b0", "shard": 1, "row": 0}, {"id": "a2", "shard": 0, "row": 2}, {"id": "a0", "shard": 0, "row": 0}, {"id": "a1", "shard": 0, "row": 1}]
    tasks = zb.plan_tasks(turns, ["f0.parquet", "f1.parquet"], rows_per_shard=10)
    assert tasks == [{"parquet": "f0.parquet", "ids": ["a0", "a1", "a2"]}, {"parquet": "f1.parquet", "ids": ["b0"]}]


# ----------------------------------------------------------------------------------------------------------------------------- decoding


def test_decode_clip_gives_16k_and_24k_int16_of_the_same_length_in_seconds():
    x16, x24 = zb.decode_clip(opus_bytes(1.0))
    assert x16.dtype == np.int16 and x24.dtype == np.int16
    assert abs(len(x16) - 16000) <= 2 and abs(len(x24) - 24000) <= 3


def test_decode_clip_keeps_the_pitch_and_level():
    x16, x24 = zb.decode_clip(opus_bytes(1.0, freq=440.0, amp=0.5))
    for x, sr in ((x16, 16000), (x24, 24000)):
        spec = np.abs(np.fft.rfft(x.astype(np.float32)))
        assert abs(np.argmax(spec) * sr / len(x) - 440.0) < 5.0
        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        assert abs(rms - 0.5 / np.sqrt(2) * 32767) < 0.1 * 0.5 / np.sqrt(2) * 32767  # the codec overshoots a sharp-onset sine at the peaks, so compare the RMS level


def test_decode_clip_mixes_stereo_to_mono():
    x16, x24 = zb.decode_clip(opus_bytes(0.5, channels=2))
    assert x16.ndim == 1 and x24.ndim == 1 and abs(len(x16) - 8000) <= 2


def test_decode_clip_averages_the_channels():
    n = 48000
    t = np.arange(n) / 48000
    left = (0.8 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, np.stack([left, np.zeros(n, dtype=np.float32)], axis=1), 48000, format="WAV", subtype="PCM_16")
    x16, _ = zb.decode_clip(buf.getvalue())
    rms = float(np.sqrt(np.mean(x16.astype(np.float64) ** 2)))
    assert abs(rms - 0.5 * 0.8 / np.sqrt(2) * 32767) < 0.05 * 0.8 / np.sqrt(2) * 32767  # half the left channel, not all of it


def test_decode_clip_saturates_instead_of_wrapping():
    t = np.arange(16000) / 16000
    buf = io.BytesIO()
    sf.write(buf, (1.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), 16000, format="WAV", subtype="FLOAT")
    x16, x24 = zb.decode_clip(buf.getvalue())
    for x in (x16, x24):
        assert x.max() == 32767 and x.min() == -32768
        assert np.all(np.sign(x[(x != 0)][:100].astype(int)) == np.sign(np.sin(2 * np.pi * 200 * np.arange(len(x))[(x != 0)][:100] / (16000 if x is x16 else 24000))))  # no sign flips from wrapping


def test_decode_clip_takes_a_16k_wav_as_it_is():
    buf = io.BytesIO()
    x = (0.3 * np.sin(2 * np.pi * 300 * np.arange(16000) / 16000)).astype(np.float32)
    sf.write(buf, x, 16000, format="WAV", subtype="PCM_16")
    x16, x24 = zb.decode_clip(buf.getvalue())
    assert len(x16) == 16000 and abs(len(x24) - 24000) <= 2
    np.testing.assert_allclose(x16 / 32768.0, x, atol=1e-3)


def test_decode_clip_rejects_garbage_with_a_clear_error():
    with pytest.raises(ValueError):
        zb.decode_clip(b"not audio at all")


# ----------------------------------------------------------------------------------------------------------------------------- the row


@pytest.fixture(scope="module")
def worker():
    if not HAVE_MODELS:
        pytest.skip("pretrained_models/ or the silence probe is not here")
    zb.init_worker(PRETRAINED, PROBE)
    return zb


def test_make_row_has_the_training_layout(worker):
    x, sr = speechlike(6.0)
    turn = {"id": "zjg_00001", "text": "我哋 去街 。", "episode": 12}
    row = worker.make_row(turn, wav_opus(x, sr))
    assert not isinstance(row, str), row
    h = np.asarray(row["decoder_h"])
    n_tokens = h.shape[0] // 2
    assert h.ndim == 2 and h.shape[1] == 80 and h.shape[0] == 2 * n_tokens and np.isfinite(h).all()
    assert len(row["silence"]) == h.shape[0] and np.asarray(row["silence"]).dtype == np.uint8 and set(np.unique(row["silence"])) <= {0, 1}
    assert len(row["spk_emb"]) == 192
    audio = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
    assert audio[1] == 24000 and len(audio[0]) == n_tokens * 960
    assert (row["id"], row["lang"], row["text"], row["source"], row["episode"], row["text_valid"]) == ("zjg_00001", "yue", "我哋 去街 。", "zjg", 12, True)
    assert abs(row["duration"] - len(audio[0]) / 24000) < 1e-3
    from jyutvoice.utils.silence_probe import SilenceProbe

    np.testing.assert_array_equal(row["silence"], SilenceProbe.load(PROBE).mask(h).astype(np.uint8))
    _, x24 = worker.decode_clip(wav_opus(x, sr))
    k = min(len(x24), len(audio[0])) - 1000  # the stored audio is the clip itself at 24 kHz, not zeros: compare all but the tail the token grid may cut or pad
    np.testing.assert_array_equal(audio[0][:k], x24[:k])


def test_make_row_keys_match_the_features(worker):
    x, sr = speechlike(5.5)
    row = worker.make_row({"id": "a", "text": "我哋 去街 。", "episode": 1}, wav_opus(x, sr))
    assert set(row) == set(worker.features())


def test_make_row_says_why_a_clip_cannot_be_built(worker):
    out = worker.make_row({"id": "a", "text": "我哋", "episode": 1}, b"junk")
    assert isinstance(out, str) and out


def test_make_row_refuses_a_clip_longer_than_the_tokenizer_takes(worker):
    x, sr = speechlike(31.0)
    out = worker.make_row({"id": "a", "text": "我哋", "episode": 1}, wav_opus(x, sr))
    assert out == "longer than 30 s"


def test_make_row_says_so_when_there_are_no_speech_tokens(worker, monkeypatch):
    import torch

    monkeypatch.setattr(worker._W["ff"], "extract_speech_token", lambda audio, session: (torch.zeros(1, 0, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)))
    x, sr = speechlike(5.5)
    assert worker.make_row({"id": "a", "text": "我哋", "episode": 1}, wav_opus(x, sr)) == "no speech tokens"


def test_build_shard_writes_a_loadable_resumable_shard(worker, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    datasets = pytest.importorskip("datasets")
    clips = [speechlike(5.5, seed=s) for s in range(3)]
    table = pa.table({"audio": [{"bytes": wav_opus(x, sr), "path": f"{i}.opus"} for i, (x, sr) in enumerate(clips)]})
    path = str(tmp_path / "part.parquet")
    pq.write_table(table, path)
    turns = {0: {"id": "zjg_a", "text": "我哋 去街 。", "episode": 1}, 2: {"id": "zjg_c", "text": "佢 走咗 。", "episode": 2}}
    task = (7, path, turns, str(tmp_path), 0)
    task_id, n, failures, _ = worker.build_shard(task)
    assert (task_id, n, failures) == (7, 2, {})
    ds = datasets.load_from_disk(str(tmp_path / "shards" / "shard_007"))
    assert ds["id"] == ["zjg_a", "zjg_c"] and ds["episode"] == [1, 2] and set(ds.column_names) == set(worker.features())
    assert worker.build_shard(task)[1] == -1  # already built: skipped


# ----------------------------------------------------------------------------------------------------------------------------- the script's normaliser choice


def load_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_zjg_dataset", os.path.join(ROOT, "scripts", "build_zjg_dataset.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_normaliser_falls_back_to_opencc_when_wetextprocessing_is_missing(monkeypatch):
    """normalize_text only warns and returns its input without WeTextProcessing, so the script has to ask get_normalizer, not try the call."""
    pytest.importorskip("opencc")
    import jyutvoice.text.text_processor as tp

    monkeypatch.setattr(tp, "get_normalizer", lambda kind, simple_to_traditional=False: None)
    fn, name = load_script().make_normalizer("auto")
    assert name == "opencc_s2hk" and fn("说话") == "説話" and fn("你好，我喺度。") == "你好，我喺度。"  # s2hk writes the Hong Kong form 説 and leaves Traditional text alone


def test_normaliser_uses_the_text_processor_when_it_is_there(monkeypatch):
    import jyutvoice.text.text_processor as tp

    monkeypatch.setattr(tp, "get_normalizer", lambda kind, simple_to_traditional=False: object())
    monkeypatch.setattr(tp, "normalize_text", lambda text, lang="yue", simple_to_traditional=False: text + "!")
    fn, name = load_script().make_normalizer("auto")
    assert name == "text_processor" and fn("你好") == "你好!"


def test_a_required_text_processor_that_is_missing_is_an_error(monkeypatch):
    import jyutvoice.text.text_processor as tp

    monkeypatch.setattr(tp, "get_normalizer", lambda kind, simple_to_traditional=False: None)
    with pytest.raises(RuntimeError):
        load_script().make_normalizer("text_processor")
