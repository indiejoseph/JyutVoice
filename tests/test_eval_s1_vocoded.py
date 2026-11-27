"""scripts/eval_s1_vocoded.py: the model-free metrics and the gate verdicts of the plan's section 3 (the renders themselves need the ONNX models and are run by hand).
The 4-8 kHz band starts at mel bin 62 (the first S1 training evaluations sliced the time axis instead of the bins: this is checked here with a known offset)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import eval_s1_vocoded as ev  # noqa: E402


def test_band_difference_uses_the_mel_bins_from_62_up_and_the_shorter_clip():
    ref = np.zeros((1, 80, 100))
    mel = ref.copy()
    mel[:, 62:, :] += 0.1  # brighter above 4 kHz only
    assert ev.band_diff_db(mel, ref) == pytest.approx(0.8686, abs=1e-3)
    assert ev.band_diff_db(mel, ref, first_bin=0) == pytest.approx(0.8686 * 18 / 80, abs=1e-3)
    assert ev.band_diff_db(mel[0, :, :70], ref[0]) == pytest.approx(0.8686, abs=1e-3)  # unequal lengths, 2-D input
    low = ref.copy()
    low[:, :62, :] += 0.5  # louder below 4 kHz: the 4-8 kHz gate does not see it
    assert ev.band_diff_db(low, ref) == 0


def test_level_clipping_and_edge_measures():
    sr = 24000
    t = np.arange(sr) / sr
    y = 0.1 * np.sin(2 * np.pi * 200 * t)
    assert ev.speech_level_db(y) == pytest.approx(20 * np.log10(0.1 / np.sqrt(2)), abs=0.15)  # the samples near the zero crossings are below the floor and left out
    padded = np.concatenate([np.zeros(sr), y, np.zeros(sr)])
    assert ev.speech_level_db(padded) == pytest.approx(ev.speech_level_db(y), abs=0.05)  # pauses do not count
    assert ev.clip_fraction(np.array([0.0, 0.99, -1.0, 0.5])) == 0.5
    first, last = ev.edge_levels_db(np.concatenate([y, np.zeros(sr)]), sr)
    assert first > -30 and last < -100


def test_character_error_rate_ignores_punctuation_and_case():
    assert ev.char_error_rate("你好，世界！", "你好世界") == 0
    assert ev.char_error_rate("你好世界", "你好世果") == pytest.approx(0.25)
    assert ev.char_error_rate("Zoom 好", "zoom好") == 0
    assert ev.char_error_rate("", "x") == 1.0


def make_rows(shift_cer=0.0, hf4=0.0, hf4_bad_voice=None, mos=0.0, sim_drop=0.0, level=0.0, t_student=0.3, n=8):
    rows = []
    for v in ("va", "vb"):
        for sid in range(n):
            base = dict(voice=v, sid=sid, cer=0.05 + 0.01 * (sid % 3), sim=0.60, dnsmos=3.0 + 0.01 * sid, rms_db=-20.0, clip=0.0, hf4_db=0.0, t_decoder=1.0)
            rows.append(dict(base, cond="cfm10"))
            rows.append(dict(base, cond="cfm5", sim=0.59, t_decoder=0.5))
            rows.append(dict(base, cond="s1_1@t", cer=base["cer"] + shift_cer / 100, sim=0.60 - sim_drop, dnsmos=base["dnsmos"] + mos, rms_db=-20.0 + level,
                             hf4_db=(hf4_bad_voice[1] if hf4_bad_voice and v == hf4_bad_voice[0] else hf4), t_decoder=t_student))
    return rows


def test_a_student_equal_to_the_teacher_passes_every_gate():
    verdicts = ev.gate_verdicts(make_rows(), "s1_1@t")
    assert len(verdicts) == 6 and all(ok for _, ok in verdicts.values()), verdicts
    assert verdicts["speed: decoder time ratio vs cfm10 (this machine)"][0] == pytest.approx(1 / 0.3)


@pytest.mark.parametrize("kw,failing", [
    (dict(shift_cer=0.5), "intelligibility"),
    (dict(mos=-0.5), "quality"),
    (dict(hf4_bad_voice=("vb", 1.5)), "brightness"),
    (dict(hf4_bad_voice=("vb", -1.5)), "brightness"),
    (dict(sim_drop=0.05), "timbre"),
    (dict(level=1.0), "level"),
    (dict(t_student=0.8), "speed"),
])
def test_each_gate_fails_on_its_own_defect_and_only_that_one(kw, failing):
    verdicts = ev.gate_verdicts(make_rows(**kw), "s1_1@t")
    failed = [name.split(":")[0] for name, (_, ok) in verdicts.items() if not ok]
    assert failed == [failing], verdicts


def test_the_quality_gate_is_a_non_inferiority_margin_not_a_test_against_zero():
    ok_small = ev.gate_verdicts(make_rows(mos=-0.03), "s1_1@t")  # a real but tiny loss of 0.03 DNSMOS must not fail the student
    assert all(ok for _, ok in ok_small.values()), ok_small
    bad = ev.gate_verdicts(make_rows(mos=-0.07), "s1_1@t")
    assert [n.split(":")[0] for n, (_, ok) in bad.items() if not ok] == ["quality"]
    assert ev.gate_verdicts(make_rows(mos=+0.2), "s1_1@t")  # better than the teacher passes


def test_brightness_is_judged_on_the_worst_voice_not_the_pooled_mean():
    verdicts = ev.gate_verdicts(make_rows(hf4_bad_voice=("vb", 1.5)), "s1_1@t")  # pooled mean 0.75 dB would pass; voice vb at 1.5 dB must not
    value, ok = verdicts["brightness: worst voice, 4-8 kHz log-mel vs cfm10 (dB)"]
    assert value == pytest.approx(1.5) and not ok


def test_paired_differences_only_use_rows_with_a_partner():
    rows = [dict(cond="cfm10", voice="a", sid=0, cer=0.1), dict(cond="s", voice="a", sid=0, cer=0.3), dict(cond="s", voice="a", sid=1, cer=0.9), dict(cond="s", voice="b", sid=0, cer=None)]
    assert ev.paired(rows, "s", "cfm10", "cer") == pytest.approx([0.2])


def test_an_s2_state_is_read_as_estimator_weights_from_any_of_its_three_forms(tmp_path):
    import torch

    est = {"a.weight": torch.ones(2), "b.weight": torch.zeros(2)}
    torch.save(est, tmp_path / "plain.pt")
    wrapped = {"estimator." + k: v for k, v in est.items()} | {"proj.weight": torch.ones(1)}
    torch.save(wrapped, tmp_path / "state.pt")
    torch.save(dict(model=wrapped, step=3), tmp_path / "ckpt.pt")
    for name in ("plain.pt", "state.pt", "ckpt.pt"):
        sd = ev.load_s2_estimator_state(str(tmp_path / name))
        assert set(sd) == set(est) and all(torch.equal(sd[k], est[k]) for k in est), name
