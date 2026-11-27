"""Contour channels for S2 (scripts/build_s2_contours.py): model-free tests with a stub F0 tracker."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import build_s2_contours as bc  # noqa: E402

HOP = 480


def audio_with_levels(levels_db, hop=HOP, seed=0):
    """A noise signal whose frame energy follows `levels_db` (mean-square power per 20 ms frame)."""
    rng = np.random.RandomState(seed)
    return np.concatenate([rng.randn(hop) * math.sqrt(10 ** (db / 10)) for db in levels_db])


def stub_f0(hz):
    return lambda audio: np.asarray(hz, dtype=np.float64)


def test_f0_is_relative_to_the_median_voiced_f0_and_unvoiced_frames_are_zero():
    n = 100
    hz = np.zeros(n); hz[10:90] = 200.0; hz[50:70] = 400.0  # median of the voiced frames is 200
    audio = audio_with_levels(np.full(n, -30.0))
    c, stats = bc.contour_channels(audio, n, f0_fn=stub_f0(hz))
    assert c.shape == (n, 3)
    assert np.allclose(c[10:50, 0], 0.0) and np.allclose(c[50:70, 0], 12.0)  # one octave up = 12 st, also the clip limit
    assert np.all(c[:10, :2] == 0) and np.all(c[90:, :2] == 0)
    assert np.array_equal(c[:, 1], (hz > 0).astype(np.float32))
    assert stats["voiced_frames"] == 80 and abs(stats["f0_median_hz"] - 200.0) < 1e-6 and stats["f0_sd_st"] > 0


def test_octave_errors_are_clipped_to_12_semitones_both_ways():
    n = 60
    hz = np.full(n, 200.0); hz[5] = 3000.0; hz[6] = 40.0
    c, _ = bc.contour_channels(audio_with_levels(np.full(n, -30.0)), n, f0_fn=stub_f0(hz))
    assert c[5, 0] == 12.0 and c[6, 0] == -12.0


def test_energy_is_relative_to_the_voiced_median_and_clipped_to_20_db():
    n = 60
    hz = np.zeros(n); hz[10:50] = 150.0
    levels = np.full(n, -30.0); levels[10:50] = -20.0; levels[20] = 20.0; levels[30] = -80.0; levels[55] = -35.0  # a 40 dB peak, a 60 dB dip inside, a quiet unvoiced frame
    c, _ = bc.contour_channels(audio_with_levels(levels), n, f0_fn=stub_f0(hz))
    assert abs(float(np.median(c[10:50, 2]))) < 0.5  # the voiced median is the reference
    assert c[20, 2] == bc.E_CLIP_DB and c[30, 2] == -bc.E_CLIP_DB
    assert -bc.E_CLIP_DB <= c[:, 2].min() and c[:, 2].max() <= bc.E_CLIP_DB
    assert c[55, 2] < -10  # unvoiced frames keep their (relative) energy


def test_too_few_voiced_frames_give_no_pitch_channels_but_a_real_energy_channel():
    n = 80
    hz = np.zeros(n); hz[:5] = 200.0
    levels = np.full(n, -30.0); levels[40:60] = -10.0
    c, stats = bc.contour_channels(audio_with_levels(levels), n, f0_fn=stub_f0(hz))
    assert np.all(c[:, :2] == 0) and stats["voiced_frames"] == 5 and math.isnan(stats["f0_median_hz"])
    assert c[:, 2].max() > 5  # the loud stretch is still visible relative to the speech median


def test_a_tracker_with_fewer_or_more_frames_than_the_cache_is_padded_or_cut():
    n = 50
    audio = audio_with_levels(np.full(n, -30.0))
    short, _ = bc.contour_channels(audio, n, f0_fn=stub_f0(np.full(40, 200.0)))
    long, _ = bc.contour_channels(audio, n, f0_fn=stub_f0(np.full(60, 200.0)))
    assert short.shape == long.shape == (n, 3)
    assert short[:40, 1].all() and not short[40:, 1].any() and long[:, 1].all()


def test_a_part_round_trips_with_the_cache_layout_and_marks_a_failed_clip(tmp_path):
    a = np.random.RandomState(0).randn(30, 3).astype(np.float32)
    b = np.random.RandomState(1).randn(20, 3).astype(np.float32)
    stats = dict(voiced_frames=12, f0_median_hz=180.0, f0_sd_st=2.5, energy_sd_db=3.0)
    prefix = str(tmp_path / "p_000_0001")
    bc.write_part_contours(prefix, [(a, stats), (np.zeros((25, 3), np.float32), None), (b, stats)])
    assert bc.Contours.exists(prefix)
    arr = bc.Contours.load_map(prefix)
    assert arr.shape == (75, 3) and arr.dtype == np.float16
    assert np.allclose(arr[:30], a, atol=1e-2) and np.all(arr[30:55] == 0) and np.allclose(arr[55:], b, atol=1e-2)
    m = bc.Contours.load_meta(prefix)
    assert list(m["ok"]) == [1, 0, 1] and list(m["lens"]) == [30, 25, 20] and m["voiced_frames"][1] == 0 and math.isnan(m["f0_median_hz"][1])
    assert not os.path.exists(prefix + ".ctr.tmp.npy") and not os.path.exists(prefix + ".ctr.meta.tmp.npz")


def test_part_layout_reads_lens_and_ids_from_the_cache_meta(tmp_path):
    prefix = str(tmp_path / "q_000_0000")
    np.savez(prefix + ".meta.npz", lens=np.array([7, 9], dtype=np.int32), ids=np.array(["a_1", "a_2"], dtype=object))
    assert bc.part_layout(prefix) == ([7, 9], ["a_1", "a_2"])


def test_the_pitch_is_tracked_from_half_a_frame_in_so_its_frames_sit_on_the_mel_frame_centres():
    seen = {}

    def f0_fn(audio):
        seen["n"] = len(audio)
        return np.full(60, 200.0)

    n = 60
    audio = audio_with_levels(np.full(n, -30.0))
    bc.contour_channels(audio, n, f0_fn=f0_fn)
    assert seen["n"] == len(audio) - HOP // 2
