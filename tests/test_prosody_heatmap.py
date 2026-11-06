"""Per-unit prosody targets measured from real speech: frame energy, pitch, token statistics, the phone/tone baselines that are taken out, unit aggregation.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_prosody_heatmap.py
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from jyutvoice.prosody import heatmap as hm  # noqa: E402

HOP = 480


def tone(amp, n_frames, f=200.0, sr=24000):
    t = np.arange(n_frames * HOP) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_frame_energy_of_a_sine_is_its_rms_in_db():
    e = hm.frame_energy_db(tone(0.1, 20), 20)
    assert e.shape == (20,)
    assert np.allclose(e, 20 * math.log10(0.1 / math.sqrt(2)), atol=0.1)


def test_frame_energy_pads_with_the_last_frame_and_trims_extra_audio():
    audio = tone(0.1, 10)
    assert hm.frame_energy_db(audio, 13).shape == (13,)
    assert np.allclose(hm.frame_energy_db(audio, 13)[10:], hm.frame_energy_db(audio, 13)[9])
    assert hm.frame_energy_db(audio, 6).shape == (6,)


def test_digital_silence_sits_at_the_floor_not_minus_infinity():
    e = hm.frame_energy_db(np.zeros(HOP * 5, dtype=np.float32), 5)
    assert np.isfinite(e).all() and e.max() < -90


def test_semitones_are_relative_to_the_utterance_median_with_unvoiced_as_nan():
    hz = np.array([0, 200, 200, 400, 0, 100, 200], dtype=np.float64)
    st, med = hm.semitones(hz)
    assert med == pytest.approx(200.0)
    assert np.isnan(st[0]) and np.isnan(st[4])
    assert st[1] == pytest.approx(0.0) and st[3] == pytest.approx(12.0) and st[5] == pytest.approx(-12.0)


def test_semitones_clip_octave_errors():
    st, _ = hm.semitones(np.array([200.0, 200.0, 200.0, 1600.0]), clip=12.0)
    assert st[3] == pytest.approx(12.0)


def test_semitones_of_a_clip_with_too_little_voicing_are_all_nan():
    st, med = hm.semitones(np.array([0, 0, 200.0, 0]), min_voiced=5)
    assert np.isnan(st).all() and np.isnan(med)


def stats_for(e_db, st, dur):
    return hm.token_stats(np.asarray(e_db, dtype=np.float64), np.asarray(st, dtype=np.float64), torch.tensor(dur), margin_db=30.0)


def test_token_stats_energy_is_relative_to_the_median_speech_level():
    # 3 tokens of 4 frames at -20, -14, -20 dB: the median speech level is -20, so the middle token is +6
    e = [-20] * 4 + [-14] * 4 + [-20] * 4
    s = stats_for(e, [0.0] * 12, [4, 4, 4])
    assert s["ns"].tolist() == [4, 4, 4]
    mean = (s["e_sum"] / s["ns"]).tolist()
    assert mean == pytest.approx([0.0, 6.0, 0.0])
    assert s["ref_db"] == pytest.approx(-20.0)


def test_token_stats_count_silent_frames_apart_from_speech_frames():
    e = [-20] * 4 + [-80] * 6 + [-20] * 2
    s = stats_for(e, [0.0] * 12, [4, 6, 2])
    assert s["ns"].tolist() == [4, 0, 2] and s["nsil"].tolist() == [0, 6, 0]
    assert s["e_sum"][1] == 0  # a pause token has no energy statistic


def test_a_pause_is_a_silent_run_long_enough_not_a_stop_closure():
    e = [-20] * 6 + [-80] * 2 + [-20] * 6 + [-80] * 8 + [-20] * 4
    s = stats_for(e, np.zeros(26), [6, 2, 6, 8, 4])
    assert s["nsil"].tolist() == [0, 2, 0, 8, 0]  # every non-speech frame
    assert s["npause"].tolist() == [0, 0, 0, 8, 0]  # only the run of 8 frames (160 ms) is a pause; the 2-frame dip is a closure


def test_a_silent_run_that_spans_tokens_counts_for_each_in_its_own_frames():
    e = [-20] * 4 + [-80] * 3 + [-80] * 3 + [-20] * 4
    s = stats_for(e, np.zeros(14), [4, 3, 3, 4])
    assert s["npause"].tolist() == [0, 3, 3, 0]  # the run is 6 frames long, so both halves are pause, each in its own token


def test_token_stats_pitch_uses_only_voiced_frames():
    st = [np.nan, 3.0, 3.0, np.nan, 0.0, 0.0]
    s = stats_for([-20] * 6, st, [3, 3])
    assert s["nv"].tolist() == [2, 2] and (s["f_sum"] / s["nv"]).tolist() == pytest.approx([3.0, 0.0])


def test_token_stats_require_the_durations_to_cover_the_frames():
    with pytest.raises(AssertionError):
        stats_for([-20] * 5, [0.0] * 5, [2, 2])


def make_row(ids, tones, dur, e_per_token, st_per_token):
    """A cached row whose frames carry the given per-token energy (dB re ref) and semitones."""
    e, st = [], []
    for d, ev, sv in zip(dur, e_per_token, st_per_token):
        e += [-20.0 + ev] * d
        st += [sv] * d
    s = hm.token_stats(np.array(e), np.array(st), torch.tensor(dur), margin_db=30.0)
    return {"ids": torch.tensor(ids), "tone": torch.tensor(tones), "dur": torch.tensor(dur), **s}


CARRIER = 9  # a long token at the utterance's median level: keeps the reference level where the test wants it


def test_baselines_are_the_mean_per_phone_and_per_tone_with_shrinkage_toward_zero():
    rows = [make_row([CARRIER, 5, 6, 5], [0, 1, 1, 4], [60, 30, 30, 30], [0.0, 4.0, 0.0, 4.0], [0.0, 2.0, 2.0, -2.0]) for _ in range(40)]
    b = hm.fit_baselines(rows, n_symbols=10, n_tones=8, shrink_frames=1.0)
    assert b.energy[5] == pytest.approx(4.0 * 60 * 40 / (60 * 40 + 1.0), rel=1e-3)
    assert abs(b.energy[6]) < 0.1 and abs(b.energy[CARRIER]) < 0.1
    assert b.pitch[1] == pytest.approx(2.0 * 60 * 40 / (60 * 40 + 1.0), rel=1e-3) or b.pitch[1] > 1.9
    assert b.pitch[4] < -1.9
    assert b.energy[0] == 0.0  # an unseen symbol keeps a neutral baseline
    assert b.duration[5] == pytest.approx(30.0)
    assert b.duration[0] == pytest.approx(float(sum([60, 30, 30, 30]) / 4))  # unseen: the mean token length


def test_fit_with_heavy_shrinkage_stays_near_zero_for_rare_symbols():
    rows = [make_row([CARRIER, 7], [0, 1], [40, 4], [0.0, 10.0], [0.0, 5.0])]
    b = hm.fit_baselines(rows, n_symbols=10, n_tones=8, shrink_frames=200.0)
    assert 0 < b.energy[7] < 0.5 and 0 < b.pitch[1] < 0.5


def test_unit_targets_remove_what_the_phone_and_the_tone_explain():
    # phone 5 is habitually +4 dB; in the test row its second occurrence is +10, i.e. 6 dB louder than its habit
    train = [make_row([CARRIER, 5, 6, 5], [0, 1, 1, 1], [60, 20, 20, 20], [0.0, 4.0, 0.0, 4.0], [0.0] * 4) for _ in range(60)]
    b = hm.fit_baselines(train, n_symbols=10, n_tones=8, shrink_frames=1.0)
    row = make_row([CARRIER, 5, 6, 5], [0, 1, 1, 1], [60, 20, 20, 20], [0.0, 4.0, 0.0, 10.0], [0.0] * 4)
    t = hm.unit_targets(row, torch.tensor([0, 1, 2, 3]), 4, b)
    assert t["energy"][1] == pytest.approx(0.0, abs=0.2) and t["energy"][2] == pytest.approx(0.0, abs=0.2)
    assert t["energy"][3] == pytest.approx(6.0, abs=0.3)
    assert t["mask_energy"].tolist() == [True, True, True, True]


def test_unit_targets_aggregate_the_positions_of_a_unit_weighted_by_frames():
    b = hm.Baselines.neutral(10, 8)
    row = make_row([5, 6], [1, 1], [10, 30], [8.0, 0.0], [4.0, 0.0])
    t = hm.unit_targets(row, torch.tensor([0, 0]), 1, b)  # both positions are one unit
    assert t["energy"][0] == pytest.approx(2.0)  # (8*10 + 0*30) / 40
    assert t["pitch"][0] == pytest.approx(1.0)


def test_unit_targets_stretch_is_relative_to_the_utterance_pace():
    b = hm.Baselines.neutral(10, 8)
    b.duration[5] = 10.0
    # every unit is the same phone, expected 10 frames; unit 2 takes twice as long, the others 10 and 11
    row = make_row([5, 5, 5], [1, 1, 1], [10, 20, 11], [0.0] * 3, [0.0] * 3)
    t = hm.unit_targets(row, torch.tensor([0, 1, 2]), 3, b)
    assert t["stretch"][1] > 0.5 and abs(t["stretch"][0]) < 0.2
    assert t["rate"] == pytest.approx(math.log(11 / 10), abs=0.03)  # the median unit sets the utterance pace


def test_unit_targets_report_pauses_in_frames_and_mask_the_speech_targets_of_a_pause_unit():
    b = hm.Baselines.neutral(10, 8)
    e = [-20] * 6 + [-80] * 8 + [-20] * 6
    row = {**{"ids": torch.tensor([5, 3, 5]), "tone": torch.tensor([1, 0, 1]), "dur": torch.tensor([6, 8, 6])}, **hm.token_stats(np.array(e, dtype=float), np.zeros(20), torch.tensor([6, 8, 6]), 30.0)}
    t = hm.unit_targets(row, torch.tensor([0, 1, 2]), 3, b)
    assert t["pause"].tolist() == [0, 8, 0]  # frames of silent runs of 100 ms or more
    assert t["mask_energy"].tolist() == [True, False, True] and t["mask_stretch"].tolist() == [True, False, True]


def test_unit_targets_pitch_mask_needs_enough_voiced_frames():
    b = hm.Baselines.neutral(10, 8)
    st = [np.nan] * 9 + [1.0] + [0.0] * 10
    row = make_row([5, 6], [1, 1], [10, 10], [0.0, 0.0], [0.0, 0.0])
    row.update(hm.token_stats(np.full(20, -20.0), np.array(st), torch.tensor([10, 10]), 30.0))
    t = hm.unit_targets(row, torch.tensor([0, 1]), 2, b, min_voiced=3)
    assert t["mask_pitch"].tolist() == [False, True]


def test_f0_of_a_pure_tone_is_recovered_at_the_frame_rate():
    pytest.importorskip("pyworld")
    hz = hm.extract_f0(tone(0.3, 100, f=200.0), 24000)
    assert abs(len(hz) - 100) <= 2
    voiced = hz[hz > 0]
    assert len(voiced) > 80 and np.median(voiced) == pytest.approx(200.0, rel=0.03)


def test_row_summary_has_speaker_free_global_style_numbers():
    st = np.concatenate([np.full(20, 0.0), np.full(20, 6.0), np.full(20, -6.0)])
    hz = 200.0 * 2 ** (st / 12)
    s = hm.row_summary(np.full(60, -20.0), hz)
    assert s["loud_db"] == pytest.approx(-20.0) and s["f0_median_hz"] == pytest.approx(200.0)
    assert s["pitch_range_st"] == pytest.approx(12.0, abs=1.5)  # 90th - 10th percentile of the semitone track


def test_voiced_frames_must_also_be_speech_frames():
    e = [-20] * 4 + [-90] * 4
    st = [1.0] * 8  # the pitch tracker claims a pitch in the silent half too
    s = stats_for(e, st, [4, 4])
    assert s["nv"].tolist() == [4, 0] and s["f_sum"].tolist() == [4.0, 0.0]


def test_a_silent_run_of_exactly_the_minimum_length_is_a_pause():
    e = [-20] * 4 + [-90] * 5 + [-20] * 4
    s = stats_for(e, np.zeros(13), [4, 5, 4])
    assert s["npause"].tolist() == [0, 5, 0]
    e = [-20] * 4 + [-90] * 4 + [-20] * 4
    assert stats_for(e, np.zeros(12), [4, 4, 4])["npause"].tolist() == [0, 0, 0]


def test_unit_targets_remove_what_the_tone_explains_in_pitch():
    train = [make_row([CARRIER, 5, 6, 5], [0, 1, 1, 1], [60, 20, 20, 20], [0.0] * 4, [0.0, 2.0, 2.0, 2.0]) for _ in range(60)]
    b = hm.fit_baselines(train, n_symbols=10, n_tones=8, shrink_frames=1.0)
    row = make_row([CARRIER, 5, 6, 5], [0, 1, 1, 1], [60, 20, 20, 20], [0.0] * 4, [0.0, 2.0, 2.0, 5.0])
    t = hm.unit_targets(row, torch.tensor([0, 1, 2, 3]), 4, b)
    assert t["pitch"][1] == pytest.approx(0.0, abs=0.1) and t["pitch"][3] == pytest.approx(3.0, abs=0.1)


def test_stretch_is_log_of_frames_over_the_phones_usual_frames_minus_the_utterance_pace():
    b = hm.Baselines.neutral(10, 8)
    b.duration[5] = 8.0
    row = make_row([5, 5, 5], [1, 1, 1], [8, 16, 10], [0.0] * 3, [0.0] * 3)
    t = hm.unit_targets(row, torch.tensor([0, 1, 2]), 3, b)
    raw = [math.log(8 / 8), math.log(16 / 8), math.log(10 / 8)]
    rate = sorted(raw)[1]  # the median
    assert t["rate"] == pytest.approx(rate, abs=1e-5)
    assert t["stretch"].tolist() == pytest.approx([r - rate for r in raw], abs=1e-5)


def test_targets_need_at_least_two_speech_frames_and_three_voiced_ones():
    b = hm.Baselines.neutral(10, 8)
    e = [-20] * 2 + [-90] * 6 + [-20] * 3 + [-90] * 5
    st = [0.5, 0.5] + [np.nan] * 6 + [0.5] * 3 + [np.nan] * 5
    row = {"ids": torch.tensor([5, 5]), "tone": torch.tensor([1, 1]), "dur": torch.tensor([8, 8]), **hm.token_stats(np.array(e, dtype=float), np.array(st), torch.tensor([8, 8]), 30.0)}
    t = hm.unit_targets(row, torch.tensor([0, 1]), 2, b)
    assert row["ns"].tolist() == [2, 3] and row["nv"].tolist() == [2, 3]
    assert t["mask_energy"].tolist() == [True, True]  # 2 speech frames is enough
    assert t["mask_pitch"].tolist() == [False, True]  # 2 voiced frames is not, 3 is
