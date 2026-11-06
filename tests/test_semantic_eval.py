"""Checks of a trained semantic stream: correlation of the heads with the measured prosody, and whether turning a unit's control channel moves what is generated.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_semantic_eval.py
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from jyutvoice.models.semantic import HEADS  # noqa: E402
from jyutvoice.prosody import semantic_eval as se  # noqa: E402
from jyutvoice.prosody import semantic_rows as sr  # noqa: E402
from jyutvoice.prosody.semantic_train import SemanticStream  # noqa: E402
import eval_semantic_prosody as ev  # noqa: E402
import test_semantic_train as tst  # noqa: E402
import train_prosody_cfm as tp  # noqa: E402


def test_pearson_of_a_line_and_of_noise():
    x = torch.arange(20.0)
    assert se.pearson(x, 3 * x + 1) == pytest.approx(1.0) and se.pearson(x, -x) == pytest.approx(-1.0)
    assert abs(se.pearson(torch.randn(2000), torch.randn(2000))) < 0.1


def test_pearson_is_nan_without_enough_points_or_variance():
    assert np.isnan(se.pearson(torch.ones(5), torch.arange(5.0))) and np.isnan(se.pearson(torch.tensor([1.0]), torch.tensor([2.0])))


def test_head_correlations_use_only_labelled_entries():
    pred = torch.zeros(1, 6, len(HEADS))
    target = torch.zeros(1, 6, len(HEADS))
    mask = torch.zeros(1, 6, len(HEADS), dtype=torch.bool)
    pred[0, :, 0] = torch.arange(6.0)
    target[0, :, 0] = torch.arange(6.0) * 2
    mask[0, :, 0] = True
    pred[0, :, 1] = torch.arange(6.0)
    target[0, :, 1] = torch.tensor([5.0, 0, 3, 1, 4, 2])  # unrelated to the prediction ...
    mask[0, :, 1] = True
    pred[0, 5, 2], target[0, 5, 2] = 100.0, -100.0  # ... and an outlier that is masked out
    out = se.head_correlations(pred, target, mask)
    assert out["energy"]["r"] == pytest.approx(1.0) and out["energy"]["n"] == 6
    assert abs(out["pitch"]["r"]) < 0.5
    assert out["stretch"]["n"] == 0 and np.isnan(out["stretch"]["r"])


def test_calibration_counts_rows_where_more_control_gives_more_output():
    # rows x shifts (-1, 0, +1): proxy of the generated frames of the controlled unit
    proxy = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 2.5], [3.0, 2.0, 1.0], [1.0, 3.0, 2.0]])
    c = se.calibration(proxy, shifts=[-1.0, 0.0, 1.0])
    assert c["increasing"] == pytest.approx(0.5)  # rows 0 and 1 rise with the shift, row 2 falls, row 3 is not monotonic
    assert c["slope"] == pytest.approx((1.0 + 0.75 - 1.0 + 0.5) / 4.0)
    assert c["n"] == 4


def test_calibration_slope_is_the_mean_least_squares_slope_per_shift_unit():
    proxy = torch.tensor([[0.0, 1.0, 2.0], [0.0, 2.0, 4.0]])
    assert se.calibration(proxy, shifts=[-1.0, 0.0, 1.0])["slope"] == pytest.approx(1.5)


def test_ctrl_shift_moves_the_predicted_control_of_the_chosen_unit_only():
    rows = tst.sem_rows(2)
    fitted, vocab = tst.prepare(rows, 2)
    stream = tst.ctrl_stream(vocab, fitted)
    stream.enc.eval()
    b = tp.make_batch(rows, "cpu")
    base, _ = stream.condition(rows, b, "cpu", mode="real")
    shift = torch.zeros(2, max(len(r["units"]) for r in rows), 2)
    shift[0, 2, 0] = 1.5  # energy of unit 2 of row 0
    moved, _ = stream.condition(rows, b, "cpu", mode="real", ctrl_shift=shift)
    d = stream.enc.d_model + stream.enc.style_dim
    diff = (moved - base)[:, d:]
    r = rows[0]
    frames_of_unit2 = torch.cat([torch.full((int(r["dur"][t]),), bool(int(r["uop"][t]) == 2)) for t in range(len(r["uop"]))])
    assert torch.allclose(diff[0, 0, : len(frames_of_unit2)][frames_of_unit2], torch.tensor(1.5))
    assert (diff[0, 0, : len(frames_of_unit2)][~frames_of_unit2] == 0).all() and (diff[:, 1:] == 0).all() and (diff[1] == 0).all()
    assert (moved - base)[:, :d].abs().max() == 0  # the semantic and style vectors are untouched


def test_evaluate_runs_on_a_trained_checkpoint_and_reports_every_part(tmp_path, monkeypatch):
    cache = tst.tiny_cache(tmp_path)
    out = str(tmp_path / "out")
    tst.run_main(monkeypatch, "--cache", cache, "--out-dir", out, "--epochs", "2", "--device", "cpu", "--hidden", "32", "--blocks", "2", "--kernel", "3", "--batch-size", "8",
                 "--semantic", "--ctrl", "--sem-d-model", "16", "--sem-layers", "1", "--sem-heads", "2", "--sem-ff", "32", "--sem-style-dim", "4", "--eval-every", "100",
                 "--vocab-min-count", "1")  # fmt: skip
    res = ev.evaluate(os.path.join(out, "prosody_cfm_best.pt"), cache, device="cpu", max_rows=6, calib_rows=4, steps=3)
    assert set(res["val"]) == {"real", "shuffle", "none", "oracle"} and all(np.isfinite(v) for v in res["val"].values())
    assert set(res["heads"]) == set(HEADS) and res["calibration"]["energy"]["n"] > 0
    json.dumps(res)  # plain numbers: it is printed and stored as JSON


def test_evaluate_without_control_skips_calibration(tmp_path, monkeypatch):
    cache = tst.tiny_cache(tmp_path)
    out = str(tmp_path / "out")
    tst.run_main(monkeypatch, "--cache", cache, "--out-dir", out, "--epochs", "1", "--device", "cpu", "--hidden", "32", "--blocks", "2", "--kernel", "3", "--batch-size", "8",
                 "--semantic", "--sem-d-model", "16", "--sem-layers", "1", "--sem-heads", "2", "--sem-ff", "32", "--sem-style-dim", "4", "--eval-every", "100", "--vocab-min-count", "1")  # fmt: skip
    res = ev.evaluate(os.path.join(out, "prosody_cfm_best.pt"), cache, device="cpu", max_rows=6)
    assert res["calibration"] is None and set(res["val"]) == {"real", "shuffle", "none"}


def loudness_rows(n, seed):
    """Rows where every unit is spoken at a random loudness (-6, 0 or +6 dB) and the real features of its frames are larger the louder it is: the one thing that
    explains the shift is the loudness, which the cache builder measures from the audio."""
    import random as _random

    rng = _random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(n):
        body = [rng.choice(tst.CHARS) for _ in range(rng.randint(3, 6))]
        w2p = [1] + [rng.randint(1, 3) for _ in body] + [1]
        units = [""] + body + [""]
        T = sum(w2p)
        dur = torch.randint(3, 6, (T,), generator=g).to(torch.int16)
        ids = torch.randint(1, 9, (T,), generator=g).to(torch.int16)
        uop = torch.repeat_interleave(torch.arange(len(w2p)), torch.tensor(w2p))
        level = {i: rng.choice([-6.0, 0.0, 6.0]) for i in range(len(units))}
        db = torch.tensor([level[int(u)] for u in uop]).repeat_interleave(dur.long())
        mu = ids.float()[:, None].expand(T, 80) * 0.1
        h = mu.repeat_interleave(dur.long(), dim=0) + 0.05 * torch.randn(int(dur.sum()), 80, generator=g)
        h[:, :40] += (2.0 + db / 6.0 * 1.5)[:, None]  # always positive: mean |h| rises with the loudness
        ty = int(dur.sum())
        amp = (0.1 * 10 ** (db / 20.0)).numpy()
        audio = (np.repeat(amp, tst.HOP) * np.sin(2 * np.pi * 200 * np.arange(ty * tst.HOP) / 24000)).astype(np.float32)
        row = {"x": (ids.float()[:, None].expand(T, 192) * 0.1).half(), "mu": mu.half(), "dur": dur, "h": h.half(), "spk": torch.randn(192, generator=g), "ids": ids}
        sr.add_semantic_fields(row, text="".join(body), lang="yue", norm_text="".join(body), word2ph=w2p, tone=torch.randint(0, 5, (T,), generator=g), audio=audio, labels=None,
                               punct=list(",.!?"), f0_fn=tst.fake_f0, margin_db=60.0)  # fmt: skip
        rows.append(row)
    return rows


def test_turning_the_energy_control_of_a_unit_moves_what_is_generated_in_the_right_direction():
    import random

    rows = loudness_rows(120, seed=3)
    train, valid = rows[:100], rows[100:]
    fitted, vocab = tst.prepare(rows, 100)
    torch.manual_seed(0)
    stream = tst.ctrl_stream(vocab, fitted)
    model = tst.small_cfm(stream)
    opt = torch.optim.AdamW(list(model.parameters()) + list(stream.enc.parameters()), lr=2e-3)
    rng = random.Random(0)
    model.train()
    stream.enc.train()
    for _ in range(20):
        for g in tp.length_batches(train, 16, True, rng):
            rs = [train[i] for i in g]
            b = tp.make_batch(rs, "cpu")
            sem_y, aux = stream.condition(rs, b, "cpu", mode="oracle", ctrl_dropout=0.2)
            loss = model.compute_loss(decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"], y_mask=b["y_mask"], y_lengths=b["y_lengths"], g=b["spk"], sem_y=sem_y) + 0.1 * aux
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    stream.enc.eval()
    cal = ev.calibration_scores(model, stream, valid, "cpu", shift=1.0, steps=6, seed=0, min_frames=5)
    assert cal["energy"]["n"] >= 8
    assert cal["energy"]["slope"] > 0.05 and cal["energy"]["increasing"] > 0.7, cal  # louder control, larger generated features
    assert cal["energy"]["effect"] > 2 * cal["pitch"]["effect"], cal  # and it is the energy channel that does it, not the pitch one (no pitch effect was planted)
