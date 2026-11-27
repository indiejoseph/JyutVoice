"""scripts/eval_s2_pitch.py: the model-free metrics of the S2 pitch gate."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import eval_s2_pitch as ep  # noqa: E402


def contour(n=200, amp=4.0, seed=0):
    rng = np.random.RandomState(seed)
    rel = amp * np.sin(np.arange(n) / 9.0) + rng.randn(n) * 0.2
    voiced = np.ones(n); voiced[:20] = 0
    return np.where(voiced > 0, rel, 0.0), voiced


def test_a_flattened_copy_has_the_matching_sd_ratio_and_a_perfect_correlation():
    src, v = contour()
    m = ep.pitch_follow_metrics(0.5 * src, v, src, v)
    assert m["sd_ratio"] == pytest.approx(0.5, abs=1e-6) and m["corr"] == pytest.approx(1.0, abs=1e-6)
    assert m["rmse"] > 0.5  # half the amplitude is a real error in semitones
    same = ep.pitch_follow_metrics(src, v, src, v)
    assert same["sd_ratio"] == pytest.approx(1.0) and same["rmse"] == pytest.approx(0.0, abs=1e-9)


def test_a_flat_output_has_no_correlation_and_unvoiced_frames_are_ignored():
    src, v = contour()
    flat = np.zeros_like(src)
    m = ep.pitch_follow_metrics(flat, v, src, v)
    assert m["sd_ratio"] == pytest.approx(0.0, abs=1e-9) and math.isnan(m["corr"])
    out = src.copy(); out[:20] = 99.0  # garbage on frames the source calls unvoiced: not counted
    m2 = ep.pitch_follow_metrics(out, np.concatenate([np.zeros(20), np.ones(180)]), src, v)
    assert m2["sd_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_too_few_voiced_frames_give_nan_instead_of_a_number():
    src, v = contour()
    out_v = np.zeros_like(v); out_v[:5] = 1
    m = ep.pitch_follow_metrics(src, out_v, src, v)
    assert math.isnan(m["sd_out"]) and math.isnan(m["sd_ratio"]) and math.isnan(m["corr"])


def test_register_error_is_in_semitones_with_the_sign_of_the_shift():
    assert ep.register_error_st(400.0, 200.0) == pytest.approx(12.0)
    assert ep.register_error_st(100.0, 200.0) == pytest.approx(-12.0)
    assert ep.register_error_st(220.0, 220.0) == pytest.approx(0.0)
    assert math.isnan(ep.register_error_st(float("nan"), 200.0))


def rows_for(ratios, regs, cond="s2"):
    return [dict(cond=cond, voice=v, sd_ratio=r, register_shift_st=g) for v, (r, g) in {"flat": (ratios[0], regs[0]), "lively": (ratios[1], regs[1])}.items()]


def test_the_pitch_gate_needs_the_ratio_and_the_register_on_every_voice():
    ok = ep.gate_pitch(rows_for((0.9, 1.0), (0.2, -0.3)), "s2")
    assert all(p for _, _, p in ok.values())
    low = ep.gate_pitch(rows_for((0.7, 1.0), (0.2, 0.0)), "s2")
    assert [v for v, (_, _, p) in low.items() if not p] == ["flat"]
    drift = ep.gate_pitch(rows_for((0.9, 1.0), (1.8, 0.0)), "s2")  # follows the contour but drags the register of one voice by 1.8 st
    assert [v for v, (_, _, p) in drift.items() if not p] == ["flat"] or [v for v, (_, _, p) in drift.items() if not p] == ["lively"]
    assert ep.gate_pitch(rows_for((0.9, 1.0), (0.2, 0.0)), "other") == {}


def test_the_register_shift_is_measured_against_the_unconditioned_render_of_the_same_clip_and_voice():
    rows = [dict(cond="orig", voice="v", clip="c1", median_hz=200.0), dict(cond="s2", voice="v", clip="c1", median_hz=400.0),
            dict(cond="orig", voice="v", clip="c2", median_hz=100.0), dict(cond="s2", voice="v", clip="c2", median_hz=100.0), dict(cond="s2", voice="v", clip="c3", median_hz=100.0)]
    ep.add_register_shift(rows)
    by = {(r["cond"], r["clip"]): r["register_shift_st"] for r in rows}
    assert by[("s2", "c1")] == pytest.approx(12.0) and by[("s2", "c2")] == pytest.approx(0.0) and by[("orig", "c1")] == pytest.approx(0.0)
    assert math.isnan(by[("s2", "c3")])  # no unconditioned partner


def test_tilt_and_level_matched_difference_ignore_a_pure_level_offset():
    rng = np.random.RandomState(0)
    mel = rng.randn(80, 50)
    assert ep.matched_l1(mel, mel - 0.7) == pytest.approx(0.0, abs=1e-12)  # a level offset alone is no difference
    assert ep.tilt_db(mel - 0.7) == pytest.approx(ep.tilt_db(mel))  # and does not change the tilt
    dark = mel.copy(); dark[62:] -= 0.5  # the 4-8 kHz bins 0.5 log units (4.3 dB) lower
    assert ep.tilt_db(dark) - ep.tilt_db(mel) == pytest.approx(-0.5 * 8.686, abs=1e-6)
    assert ep.matched_l1(mel, dark) > 0.05
