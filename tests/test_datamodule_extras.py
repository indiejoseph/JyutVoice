"""`TextMelDataset.return_extras`: what the semantic cache builder needs next to the training tensors (the 24 kHz audio, g2p's word2ph, the raw text and phone label).

Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_datamodule_extras.py`.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

pytest.importorskip("pycantonese")
try:
    import jyutvoice.data.text_mel_datamodule as dm
except Exception as e:  # noqa: BLE001
    pytest.skip(f"datamodule imports unavailable: {e!r}", allow_module_level=True)

TEXT = "我 哋 去 食 飯 。"


def make_dataset(tmp_path, with_audio=True, sr=24000):
    audio = (0.1 * np.sin(2 * np.pi * 200 * np.arange(20 * 480) / sr)).astype(np.float32)
    row = {"id": "r0", "text": TEXT, "lang": "yue", "phone": None, "spk_emb": [0.1] * 192, "decoder_h": np.zeros((20, 80)).tolist()}
    if with_audio:
        row["audio"] = {"array": audio, "sampling_rate": sr, "path": None}
    ds = dm.TextMelDataset([row], add_blank=True, n_fft=1920, n_mels=80, sample_rate=24000, hop_length=480, win_length=1920, f_min=0, f_max=8000, tmp_dir=str(tmp_path))
    return ds, audio


def test_extras_are_absent_by_default(tmp_path):
    ds, _ = make_dataset(tmp_path)
    assert ds[0].get("extras") is None
    assert "extras" not in dm.TextMelBatchCollate()([ds[0], ds[0]])


def test_extras_carry_audio_word2ph_text_label_and_id_when_asked(tmp_path):
    ds, audio = make_dataset(tmp_path)
    ds.return_extras = True
    item = ds[0]
    ex = item["extras"]
    assert ex["id"] == "r0" and ex["text"] == TEXT and ex["lang"] == "yue" and ex["phone"] is None
    assert ex["audio"].dtype == np.float32 and np.allclose(ex["audio"], audio)
    assert sum(ex["word2ph"]) * 2 + 1 == item["x"].shape[-1]  # the blank-interspersed phone sequence the word2ph describes
    batch = dm.TextMelBatchCollate()([item, ds[0]])
    assert len(batch["extras"]) == 2 and batch["extras"][1]["id"] == "r0"


def test_audio_is_resampled_to_the_model_rate(tmp_path):
    ds, audio = make_dataset(tmp_path, sr=48000)
    ds.return_extras = True
    ex = ds[0]["extras"]
    assert ex["audio"].dtype == np.float32 and abs(len(ex["audio"]) - len(audio) // 2) <= 2


def test_rows_without_audio_have_none(tmp_path):
    ds, _ = make_dataset(tmp_path, with_audio=False)
    ds.return_extras = True
    assert ds[0]["extras"]["audio"] is None


def test_an_audio_transform_runs_inside_the_dataset_with_the_frame_count(tmp_path):
    ds, audio = make_dataset(tmp_path)
    ds.return_extras = True
    seen = {}

    def transform(a, n_frames):
        seen["n"], seen["len"] = n_frames, len(a)
        return {"frames": n_frames}

    ds.audio_transform = transform
    assert ds[0]["extras"]["audio"] == {"frames": 20}  # decoder_h has 20 frames
    assert seen == {"n": 20, "len": len(audio)}
