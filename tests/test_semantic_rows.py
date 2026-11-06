"""Cache rows for the semantic stream: the fields added to a prosody-cache row, the unit vocabulary, the per-unit training targets and the batches built from them.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_semantic_rows.py
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from jyutvoice.models.semantic import HEADS  # noqa: E402
from jyutvoice.prosody import semantic_rows as sr  # noqa: E402

HOP = 480
PUNCT = list(",.!?")
# "你好,": pads, 你 (n ei), 好 (h ou), "," -> word2ph [1, 2, 2, 1, 1]: 7 phone positions; with blanks 2 * 7 + 1 = 15
W2P = [1, 2, 2, 1, 1]
UNITS_TEXT = "你好,"


def base_row(n_pos=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    dur = torch.tensor([4, 10, 10, 10, 10, 10, 6], dtype=torch.int16)[:n_pos]
    ty = int(dur.sum())
    return {"x": torch.randn(n_pos, 192, generator=g).half(), "mu": torch.randn(n_pos, 80, generator=g).half(), "dur": dur, "h": torch.randn(ty, 80, generator=g).half(),
            "spk": torch.randn(192, generator=g), "ids": torch.tensor([1, 10, 11, 12, 13, 14, 2], dtype=torch.int16)}  # fmt: skip


def speech(n_frames, level=0.1, f=200.0, sr_=24000):
    t = np.arange(n_frames * HOP) / sr_
    return (level * np.sin(2 * np.pi * f * t)).astype(np.float32)


def fake_f0(audio, sr_=24000):
    return np.full(len(audio) // HOP + 1, 200.0)


def make(audio=True, labels=None, word2ph=W2P, **kw):
    row = base_row()
    ty = row["h"].shape[0]
    return sr.add_semantic_fields(
        row, text="你好，", lang="yue", norm_text=UNITS_TEXT, word2ph=word2ph, tone=torch.tensor([0, 1, 1, 2, 2, 2, 0]),
        audio=speech(ty) if audio else None, labels=labels, punct=PUNCT, f0_fn=fake_f0, **kw,
    )  # fmt: skip


def test_row_gets_text_units_and_token_maps():
    r = make()
    assert r["units"] == ["", "你", "好", ",", ""] and r["norm"] == UNITS_TEXT and r["text"] == "你好，" and r["lang"] == "yue"
    assert r["w2p"].tolist() == W2P
    assert r["tone"].dtype == torch.int8 and r["tone"].tolist() == [0, 1, 1, 2, 2, 2, 0]
    assert r["uop"].tolist() == [0, 1, 1, 2, 2, 3, 4] and r["uop"].dtype == torch.int16


def test_row_keeps_the_original_fields_untouched():
    base = base_row()
    r = make()
    for k in ("x", "mu", "dur", "h", "spk", "ids"):
        assert torch.equal(r[k], base[k])


def test_audio_adds_token_statistics_that_cover_every_frame():
    r = make()
    raw = r["raw"]
    assert set(raw) == {"e_sum", "ns", "f_sum", "nv", "nsil", "npause"}
    assert int(raw["ns"].sum() + raw["nsil"].sum()) == r["h"].shape[0]
    assert r["summary"]["loud_db"] == pytest.approx(10 * np.log10(0.1**2 / 2), abs=0.2)
    assert r["summary"]["f0_median_hz"] == pytest.approx(200.0)


def test_a_row_without_audio_has_no_raw_statistics():
    r = make(audio=False)
    assert r["raw"] is None and r["summary"] is None


def test_labels_are_stored_per_unit_with_nan_for_unlabelled_units():
    lab = np.full((5, 3), np.nan, dtype=np.float32)
    lab[1] = [0.5, 0.5, 0.0]
    lab[2] = [0.7, 0.6, 0.4]
    r = make(labels=lab)
    assert r["labels"].shape == (5, 3) and torch.isnan(r["labels"][0]).all() and r["labels"][2].float().tolist() == pytest.approx([0.7, 0.6, 0.4], abs=1e-3)


def test_labels_of_the_wrong_length_are_rejected():
    with pytest.raises(ValueError):
        make(labels=np.zeros((4, 3), dtype=np.float32))


def test_unit_count_must_match_word2ph():
    with pytest.raises(AssertionError):
        make(word2ph=[1, 2, 2, 1])


def test_blank_interspersed_rows_map_positions_to_units():
    row = base_row()
    row2 = {**row, "dur": torch.ones(15, dtype=torch.int16) * 3, "ids": torch.zeros(15, dtype=torch.int16), "h": torch.randn(45, 80).half(), "x": torch.randn(15, 192).half(), "mu": torch.randn(15, 80).half()}
    r = sr.add_semantic_fields(row2, text="你好，", lang="yue", norm_text=UNITS_TEXT, word2ph=W2P, tone=torch.zeros(15, dtype=torch.long), audio=None, labels=None, punct=PUNCT)
    assert r["uop"].shape == (15,) and r["uop"][0] == 0 and r["uop"][-1] == 4 and (r["uop"][1:] >= r["uop"][:-1]).all()


def test_vocab_counts_units_and_reserves_special_ids():
    rows = [{"units": ["", "你", "好", "你", "_", "Hello", ""]}, {"units": ["", "你", "Hello", "rare", ""]}]
    v = sr.build_vocab(rows, min_count=2)
    assert v["<pad>"] == 0 and v["<unk>"] == 1 and v["_"] == 2 and v["<edge>"] == 3
    assert "你" in v and "hello" in v and "好" not in v and "rare" not in v  # English words are lower-cased; singletons dropped
    ids = sr.encode_units(["", "你", "好", "_", "HELLO", "rare", ""], v)
    assert ids.tolist() == [3, v["你"], 1, 2, v["hello"], 1, 3]


def labelled_rows(n=6):
    rows = []
    for i in range(n):
        lab = np.full((5, 3), np.nan, dtype=np.float32)
        lab[1:4] = [[0.1 * i, 0.5, 0.0], [0.2, 0.4 + 0.05 * i, 0.1], [0.0, 0.3, 0.9]]
        r = make(labels=lab)
        rows.append(r)
    return rows


def test_targets_have_one_value_and_one_mask_bit_per_unit_and_head():
    rows = labelled_rows()
    base = sr.fit_all(rows)
    sr.attach_targets(rows, base)
    r = rows[0]
    assert r["tgt"].shape == (5, len(HEADS)) and r["tmask"].shape == (5, len(HEADS)) and r["tmask"].dtype == torch.bool
    names = list(HEADS)
    assert r["tmask"][:, names.index("valence")].tolist() == [False, True, True, True, False]  # LLM labels only where given (pads have none)
    assert r["tmask"][:, names.index("pause")].all()  # a pause value exists for every unit
    assert torch.isfinite(r["tgt"]).all()


def test_targets_are_standardised_with_the_fitted_mean_and_std():
    rows = labelled_rows(8)
    base = sr.fit_all(rows)
    sr.attach_targets(rows, base)
    names = list(HEADS)
    val = torch.cat([r["tgt"][:, names.index("valence")][r["tmask"][:, names.index("valence")]] for r in rows])
    assert abs(float(val.mean())) < 1e-4 and float(val.std(unbiased=False)) == pytest.approx(1.0, abs=1e-3)
    back = sr.denormalise(rows[0]["tgt"], base["norm"])
    assert back[1, names.index("valence")] == pytest.approx(float(rows[0]["labels"][1, 0]), abs=2e-3)


def test_rows_without_audio_keep_only_label_targets():
    rows = labelled_rows(4)
    plain = make(audio=False, labels=rows[0]["labels"].float().numpy())
    base = sr.fit_all(rows)
    sr.attach_targets([plain], base)
    names = list(HEADS)
    assert not plain["tmask"][:, names.index("energy")].any() and plain["tmask"][:, names.index("valence")].any()


def test_batch_pads_units_and_maps_tokens_to_their_units():
    rows = labelled_rows(2)
    base = sr.fit_all(rows)
    sr.attach_targets(rows, base)
    vocab = sr.build_vocab(rows, min_count=1)
    long_row = make(labels=None)
    long_row["units"] = long_row["units"] + ["好"]  # a row with one more unit than the others
    long_row["w2p"] = torch.cat([long_row["w2p"], torch.tensor([1], dtype=torch.int16)])
    b = sr.make_semantic_batch([rows[0], rows[1]], vocab, "cpu")
    assert b["unit_ids"].shape == (2, 5) and b["unit_mask"].all() and b["unit_of_tok"].shape == (2, 7)
    assert b["unit_of_tok"][0].tolist() == rows[0]["uop"].tolist()
    assert b["target"].shape == (2, 5, len(HEADS)) and b["target_mask"].shape == (2, 5, len(HEADS))
    sr.attach_targets([long_row], base)
    b2 = sr.make_semantic_batch([rows[0], long_row], vocab, "cpu")
    assert b2["unit_ids"].shape == (2, 6) and b2["unit_mask"][0].tolist() == [True] * 5 + [False] and b2["unit_mask"][1].all()
    assert not b2["target_mask"][0, 5].any()  # padding units carry no target


def test_shuffle_gives_every_row_another_rows_semantics_at_its_own_length():
    sem = torch.zeros(3, 2, 6)
    sem[0], sem[1], sem[2] = 1.0, 2.0, 3.0
    lengths = torch.tensor([6, 4, 5])
    out = sr.shuffle_sem_frames(sem, lengths)
    assert out.shape == sem.shape
    assert torch.allclose(out[0, :, :6], torch.full((2, 6), 2.0))  # row 0 gets row 1's, stretched to 6 frames
    assert torch.allclose(out[1, :, :4], torch.full((2, 4), 3.0)) and torch.allclose(out[2, :, :5], torch.full((2, 5), 1.0))
    assert (out[1, :, 4:] == 0).all()  # beyond the row's own length: zero


def test_shuffle_of_a_single_row_changes_nothing():
    sem = torch.randn(1, 2, 6)
    assert torch.equal(sr.shuffle_sem_frames(sem, torch.tensor([6])), sem)


def test_frame_features_have_one_energy_and_one_pitch_value_per_frame():
    audio = speech(30)
    e_db, hz = sr.frame_features(audio, 30, fake_f0)
    assert e_db.shape == (30,) and hz.shape == (30,) and hz[0] == 200.0
    e_db2, hz2 = sr.frame_features(audio, 33, fake_f0)  # a decoder with more frames than the audio has: padded
    assert e_db2.shape == (33,) and hz2.shape == (33,) and hz2[-1] == 0.0


def test_precomputed_frames_give_the_same_row_as_the_audio():
    row_a = make()
    ty = row_a["h"].shape[0]
    frames = sr.frame_features(speech(ty), ty, fake_f0)
    row_b = sr.add_semantic_fields(base_row(), text="你好，", lang="yue", norm_text=UNITS_TEXT, word2ph=W2P, tone=torch.tensor([0, 1, 1, 2, 2, 2, 0]), audio=None, frames=frames, labels=None, punct=PUNCT)
    for k in row_a["raw"]:
        assert torch.equal(row_a["raw"][k], row_b["raw"][k])
    assert row_a["summary"] == row_b["summary"]


def test_pads_separators_and_marks_have_no_speech_targets_but_do_have_a_pause_target():
    rows = []
    for i in range(4):
        r = base_row()
        r.update(units=["", "好", "_", "Zoom", ",", ""], w2p=torch.tensor([1, 2, 1, 1, 1, 1], dtype=torch.int16), uop=torch.tensor([0, 1, 1, 2, 3, 4, 5], dtype=torch.int16), tone=torch.tensor([0, 1, 1, 0, 0, 0, 0], dtype=torch.int8))
        ty = r["h"].shape[0]
        r["raw"] = hm_stats(ty, r)
        rows.append(r)
    fit = sr.fit_all(rows)
    sr.attach_targets(rows, fit)
    m = rows[0]["tmask"]
    names = list(HEADS)
    speech = [names.index(n) for n in ("energy", "pitch", "stretch")]
    for unit in (0, 2, 4, 5):  # pad, separator, mark, pad
        assert not m[unit, speech].any(), rows[0]["units"][unit]
    assert m[:, names.index("pause")].all()


def hm_stats(ty, r):
    from jyutvoice.prosody import heatmap as hm

    s = hm.token_stats(np.full(ty, -20.0), np.zeros(ty), r["dur"], 30.0)
    s.pop("ref_db")
    return s


def test_the_pause_target_is_log_one_plus_the_silent_frames():
    rows = []
    for i in range(3):
        r = base_row()
        r.update(units=["", "好", "好", ",", ""], w2p=torch.tensor([1, 2, 2, 1, 1], dtype=torch.int16), uop=torch.tensor([0, 1, 1, 2, 2, 3, 4], dtype=torch.int16), tone=torch.zeros(7, dtype=torch.int8))
        ty = r["h"].shape[0]
        e = np.full(ty, -20.0)
        e[-16:] = -90.0  # the last 16 frames (320 ms) are silent: they belong to the last positions
        from jyutvoice.prosody import heatmap as hm

        s = hm.token_stats(e, np.zeros(ty), r["dur"], 30.0)
        s.pop("ref_db")
        r["raw"] = s
        rows.append(r)
    fit = sr.fit_all(rows)
    sr.attach_targets(rows, fit)
    nat = sr.denormalise(rows[0]["tgt"], fit["norm"])
    frames = rows[0]["raw"]["npause"].double()
    last_units = rows[0]["uop"].long()
    per_unit = torch.zeros(5, dtype=torch.double).index_add_(0, last_units, frames)
    k = list(HEADS).index("pause")
    assert torch.allclose(nat[:, k].double(), torch.log1p(per_unit), atol=1e-4)
    assert float(per_unit.max()) >= 10


def test_a_channel_without_any_target_keeps_a_neutral_standardisation():
    rows = [make() for _ in range(3)]  # no labels: valence / arousal / emphasis have no target at all
    fit = sr.fit_all(rows)
    names = list(HEADS)
    for n in ("valence", "arousal", "emphasis"):
        assert float(fit["norm"]["mean"][names.index(n)]) == 0.0 and float(fit["norm"]["std"][names.index(n)]) == 1.0


def test_batch_marks_the_units_that_are_speech():
    rows = labelled_rows(1)
    rows[0]["units"] = ["", "好", "_", "Zoom", ",", ""]
    rows[0]["w2p"] = torch.tensor([1, 2, 1, 1, 1, 1], dtype=torch.int16)
    rows[0]["uop"] = torch.tensor([0, 1, 1, 2, 3, 4, 5], dtype=torch.int16)
    rows[0]["tgt"], rows[0]["tmask"] = torch.zeros(6, len(HEADS)), torch.zeros(6, len(HEADS), dtype=torch.bool)
    b = sr.make_semantic_batch(rows, {"<pad>": 0, "<unk>": 1, "_": 2, "<edge>": 3}, "cpu")
    assert b["speech_mask"][0].tolist() == [False, True, False, True, False, False]
