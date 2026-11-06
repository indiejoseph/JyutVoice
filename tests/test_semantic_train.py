"""The semantic stream inside ProsodyCFM training: conditioning built from a batch, the real / shuffled / none comparison, the trainer's --semantic path, and a planted
effect that only a model reading the text can learn.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_semantic_train.py
"""
import json
import os
import random
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import train_prosody_cfm as tp  # noqa: E402
from jyutvoice.models.prosody_cfm import ProsodyCFM  # noqa: E402
from jyutvoice.models.semantic import HEADS, SemanticEncoder  # noqa: E402
from jyutvoice.prosody import semantic_rows as sr  # noqa: E402
from jyutvoice.prosody.semantic_train import SemanticStream  # noqa: E402

HOP = 480
CHARS = ["好", "高", "興", "唔", "嬲", "食", "飯"]
ANGRY = "嬲"


def fake_f0(audio, sr_=24000):
    return np.full(len(audio) // HOP + 1, 200.0)


def sem_rows(n=24, seed=0, planted=True):
    """Rows of random units (a few characters), random phone counts and durations. With `planted`, the real features of the frames of an ANGRY unit are shifted: nothing
    in the phone-side inputs says so, only the text does."""
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(n):
        body = [rng.choice(CHARS) for _ in range(rng.randint(3, 6))]
        w2p = [1] + [rng.randint(1, 3) for _ in body] + [1]
        units = [""] + body + [""]
        T = sum(w2p)
        dur = torch.randint(2, 5, (T,), generator=g).to(torch.int16)
        ids = torch.randint(1, 9, (T,), generator=g).to(torch.int16)
        mu = ids.float()[:, None].expand(T, 80) * 0.1 + 0.05 * torch.randn(T, 80, generator=g)  # a function of the phone id: all the phone-side inputs know
        x = ids.float()[:, None].expand(T, 192) * 0.1 + 0.05 * torch.randn(T, 192, generator=g)
        h = mu.repeat_interleave(dur.long(), dim=0) + 0.1 * torch.randn(int(dur.sum()), 80, generator=g)
        uop = torch.repeat_interleave(torch.arange(len(w2p)), torch.tensor(w2p))
        if planted:
            angry_tok = torch.tensor([units[int(u)] == ANGRY for u in uop])
            frame_angry = angry_tok.repeat_interleave(dur.long())
            h[frame_angry, :40] += 3.0
        row = {"x": x.half(), "mu": mu.half(), "dur": dur, "h": h.half(), "spk": torch.randn(192, generator=g), "ids": ids}
        ty = int(dur.sum())
        audio = (0.1 * np.sin(2 * np.pi * 200 * np.arange(ty * HOP) / 24000)).astype(np.float32)
        lab = np.full((len(units), 3), np.nan, dtype=np.float32)
        for i, u in enumerate(units):
            if u:
                lab[i] = [-0.9 if u == ANGRY else 0.3, 0.9 if u == ANGRY else 0.3, 0.0]
        sr.add_semantic_fields(row, text="".join(body), lang="yue", norm_text="".join(body), word2ph=w2p, tone=torch.randint(0, 5, (T,), generator=g), audio=audio,
                               labels=lab, punct=list(",.!?"), f0_fn=fake_f0)  # fmt: skip
        rows.append(row)
    return rows


def prepare(rows, train_n):
    fitted = sr.fit_all(rows[:train_n])
    vocab = sr.build_vocab(rows[:train_n], min_count=1)
    sr.attach_targets(rows, fitted)
    return fitted, vocab


def small_stream(vocab, fitted, **kw):
    enc = SemanticEncoder(vocab_size=len(vocab), d_model=32, n_layers=2, n_heads=4, d_ff=64, style_dim=8, p_dropout=0.0)
    return SemanticStream(enc, vocab, fitted, aux_weights=[1.0] * len(HEADS), **kw)


def small_cfm(stream, seed=0):
    torch.manual_seed(seed)
    return ProsodyCFM(in_channels=80, text_channels=192, hidden_channels=48, n_blocks=2, kernel_size=5, spk_embed_dim=192, cfg_dropout=0.0, p_dropout=0.0, sem_dim=stream.sem_dim, sem_dropout=0.1)


def test_condition_gives_frame_level_vectors_masked_to_the_row_length_and_an_aux_loss():
    rows = sem_rows(4)
    fitted, vocab = prepare(rows, 4)
    stream = small_stream(vocab, fitted)
    b = tp.make_batch(rows, "cpu")
    sem_y, aux = stream.condition(rows, b, "cpu")
    assert sem_y.shape == (4, stream.sem_dim, b["h"].shape[-1]) and stream.sem_dim == 32 + 8
    for i, r in enumerate(rows):
        assert (sem_y[i, :, r["h"].shape[0] :] == 0).all()
    assert aux.dim() == 0 and float(aux) > 0


def test_modes_none_and_shuffle():
    rows = sem_rows(4)
    fitted, vocab = prepare(rows, 4)
    stream = small_stream(vocab, fitted)
    b = tp.make_batch(rows, "cpu")
    real, _ = stream.condition(rows, b, "cpu")
    none, _ = stream.condition(rows, b, "cpu", mode="none")
    shuf, _ = stream.condition(rows, b, "cpu", mode="shuffle")
    assert none is None and shuf.shape == real.shape and not torch.allclose(shuf, real)
    with pytest.raises(ValueError):
        stream.condition(rows, b, "cpu", mode="bogus")


def test_the_stream_round_trips_through_its_state():
    rows = sem_rows(4)
    fitted, vocab = prepare(rows, 4)
    stream = small_stream(vocab, fitted)
    state = stream.state()
    again = SemanticStream.from_state(state)
    assert again.vocab == vocab and again.sem_dim == stream.sem_dim
    b = tp.make_batch(rows, "cpu")
    stream.enc.eval(), again.enc.eval()
    a, _ = stream.condition(rows, b, "cpu")
    c, _ = again.condition(rows, b, "cpu")
    assert torch.allclose(a, c, atol=1e-6)
    assert torch.allclose(again.fitted["norm"]["std"], fitted["norm"]["std"]) and torch.equal(again.fitted["baselines"].energy, fitted["baselines"].energy)


def test_val_loss_reports_each_conditioning_mode():
    rows = sem_rows(8)
    fitted, vocab = prepare(rows, 8)
    stream = small_stream(vocab, fitted)
    model = small_cfm(stream)
    out = {m: tp.val_loss(model, rows, "cpu", sem=stream, sem_mode=m, draws=1) for m in ("real", "shuffle", "none")}
    assert all(np.isfinite(v) and v > 0 for v in out.values())
    assert out["real"] == pytest.approx(out["none"], rel=1e-5)  # a fresh model has zero film weights: conditioning changes nothing yet


def test_a_planted_effect_that_only_the_text_explains_is_learned_with_the_semantic_stream():
    rows = sem_rows(96, seed=1)
    train, valid = rows[:80], rows[80:]
    fitted, vocab = prepare(rows, 80)
    results = {}
    for name in ("baseline", "semantic"):
        torch.manual_seed(0)
        stream = small_stream(vocab, fitted)
        model = small_cfm(stream)
        params = list(model.parameters()) + (list(stream.enc.parameters()) if name == "semantic" else [])
        opt = torch.optim.AdamW(params, lr=2e-3)
        rng = random.Random(0)
        model.train()
        stream.enc.train()
        for _ in range(12):
            for g in tp.length_batches(train, 16, True, rng):
                rs = [train[i] for i in g]
                b = tp.make_batch(rs, "cpu")
                sem_y, aux = stream.condition(rs, b, "cpu", mode="real" if name == "semantic" else "none")
                loss = model.compute_loss(decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"], y_mask=b["y_mask"], y_lengths=b["y_lengths"], g=b["spk"], sem_y=sem_y)
                if name == "semantic":
                    loss = loss + 0.1 * aux
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        stream.enc.eval()
        results[name] = {m: tp.val_loss(model, valid, "cpu", sem=stream, sem_mode=m, draws=4) for m in ("real", "shuffle", "none")}
    base, sem = results["baseline"]["none"], results["semantic"]
    assert sem["real"] < base * 0.97, (sem, base)  # reading the text helps on held-out rows
    assert sem["shuffle"] > sem["real"] * 1.02, sem  # and it is the right sentence that helps, not just having extra input


def tiny_cache(tmp_path, planted=True):
    rows = sem_rows(30, seed=2, planted=planted)
    p = str(tmp_path / "cache.pt")
    torch.save({"train": rows[:24], "valid": rows[24:], "meta": {"semantic": True}}, p)
    return p


def run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["train_prosody_cfm.py", *argv])
    tp.main()


def test_trainer_semantic_path_writes_a_checkpoint_with_the_stream(tmp_path, monkeypatch):
    cache = tiny_cache(tmp_path)
    out = str(tmp_path / "out")
    run_main(monkeypatch, "--cache", cache, "--out-dir", out, "--epochs", "2", "--device", "cpu", "--hidden", "32", "--blocks", "2", "--kernel", "3", "--batch-size", "8",
             "--semantic", "--sem-d-model", "16", "--sem-layers", "1", "--sem-heads", "2", "--sem-ff", "32", "--sem-style-dim", "4", "--eval-every", "100", "--vocab-min-count", "1")  # fmt: skip
    ck = torch.load(os.path.join(out, "prosody_cfm_best.pt"), map_location="cpu", weights_only=False)
    assert ck["model_config"]["sem_dim"] == 20 and "sem_film.weight" in ck["ema"]
    sem = ck["semantic"]
    assert sem["config"]["d_model"] == 16 and sem["config"]["style_dim"] == 4 and list(sem["heads"]) == list(HEADS) and "encoder" in sem and "vocab" in sem
    assert set(sem["fitted"]["norm"]) == {"mean", "std"} and set(sem["fitted"]["baselines"]) == {"energy", "pitch", "duration"}
    run = json.load(open(os.path.join(out, "run.json")))
    assert run["epochs_run"] == 2


def test_trainer_without_semantic_is_unchanged_and_has_no_stream(tmp_path, monkeypatch):
    cache = tiny_cache(tmp_path)
    out = str(tmp_path / "out")
    run_main(monkeypatch, "--cache", cache, "--out-dir", out, "--epochs", "1", "--device", "cpu", "--hidden", "32", "--blocks", "2", "--kernel", "3", "--batch-size", "8", "--eval-every", "100")
    ck = torch.load(os.path.join(out, "prosody_cfm_best.pt"), map_location="cpu", weights_only=False)
    assert "semantic" not in ck and ck["model_config"].get("sem_dim", 0) == 0
    assert not any(k.startswith("sem_film") for k in ck["ema"])


def test_warm_start_loads_a_baseline_checkpoint_and_adds_the_film(tmp_path, monkeypatch):
    cache = tiny_cache(tmp_path)
    base_out, sem_out = str(tmp_path / "base"), str(tmp_path / "sem")
    common = ["--cache", cache, "--device", "cpu", "--hidden", "32", "--blocks", "2", "--kernel", "3", "--batch-size", "8", "--eval-every", "100"]
    run_main(monkeypatch, *common, "--out-dir", base_out, "--epochs", "1")
    run_main(monkeypatch, *common, "--out-dir", sem_out, "--epochs", "1", "--semantic", "--sem-d-model", "16", "--sem-layers", "1", "--sem-heads", "2", "--sem-ff", "32",
             "--sem-style-dim", "4", "--vocab-min-count", "1", "--init-from", os.path.join(base_out, "prosody_cfm_best.pt"), "--lr", "0")  # fmt: skip
    base = torch.load(os.path.join(base_out, "prosody_cfm_best.pt"), map_location="cpu", weights_only=False)["ema"]
    sem = torch.load(os.path.join(sem_out, "prosody_cfm_last.pt"), map_location="cpu", weights_only=False)["ema"]
    for k, v in base.items():  # lr 0: nothing moved, so the EMA of the warm start is the warm start
        assert torch.allclose(v.float(), sem[k].float(), atol=1e-5), k
    assert float(sem["sem_film.weight"].abs().sum()) == 0.0


# ---- control channels ----


def ctrl_stream(vocab, fitted):
    enc = SemanticEncoder(vocab_size=len(vocab), d_model=32, n_layers=2, n_heads=4, d_ff=64, style_dim=8, p_dropout=0.0)
    return SemanticStream(enc, vocab, fitted, aux_weights=[1.0] * len(HEADS), use_ctrl=True)


def ctrl_part(sem_y, stream):
    return sem_y[:, stream.enc.d_model + stream.enc.style_dim :]


def test_control_channels_add_four_conditioning_channels():
    rows = sem_rows(4)
    fitted, vocab = prepare(rows, 4)
    assert ctrl_stream(vocab, fitted).sem_dim == small_stream(vocab, fitted).sem_dim + 4


def first_token_with(r, name):
    """(token, frame, unit) of the first token whose unit has a measured target for `name`."""
    k = list(HEADS).index(name)
    tok = next(t for t in range(len(r["uop"])) if r["tmask"][int(r["uop"][t]), k])
    return tok, int(r["dur"][:tok].sum()), int(r["uop"][tok])


def test_oracle_control_is_the_measured_energy_and_pitch_of_the_unit_with_known_flags():
    rows = sem_rows(3)
    fitted, vocab = prepare(rows, 3)
    stream = ctrl_stream(vocab, fitted)
    b = tp.make_batch(rows, "cpu")
    sem_y, _ = stream.condition(rows, b, "cpu", mode="oracle")
    c = ctrl_part(sem_y, stream)
    assert c.shape == (3, 4, b["h"].shape[-1])
    r = rows[0]
    names = list(HEADS)
    _, frame, u = first_token_with(r, "energy")
    assert float(c[0, 0, frame]) == pytest.approx(float(r["tgt"][u, names.index("energy")]), abs=1e-5) and float(c[0, 2, frame]) == 1.0
    assert float(c[0, 3, frame]) == float(r["tmask"][u, names.index("pitch")])  # the pitch flag says whether a pitch was measured
    assert float(c[0, 1, frame]) == pytest.approx(float(r["tgt"][u, names.index("pitch")]), abs=1e-5)
    assert c[0, 2, 0] == 0.0 and c[0, 0, 0] == 0.0  # the leading pad has no energy target


def test_predicted_control_comes_from_the_heads_and_marks_speech_units_known():
    rows = sem_rows(3)
    fitted, vocab = prepare(rows, 3)
    stream = ctrl_stream(vocab, fitted)
    stream.enc.eval()
    b = tp.make_batch(rows, "cpu")
    sem_y, _ = stream.condition(rows, b, "cpu", mode="real")
    sb = sr.make_semantic_batch(rows, vocab, "cpu")
    heads = stream.enc(sb["unit_ids"], sb["unit_mask"])["heads"]
    c = ctrl_part(sem_y, stream)
    r = rows[0]
    tok = next(t for t in range(len(r["uop"])) if r["units"][int(r["uop"][t])] not in ("", "_"))
    frame, u = int(r["dur"][:tok].sum()), int(r["uop"][tok])
    assert float(c[0, 0, frame]) == pytest.approx(float(heads[0, u, 0]), abs=1e-5) and float(c[0, 1, frame]) == pytest.approx(float(heads[0, u, 1]), abs=1e-5)
    assert c[0, 2, frame] == 1.0 and c[0, 3, frame] == 1.0
    assert c[0, 2, 0] == 0.0 and c[0, 0, 0] == 0.0  # the leading pad is not a speech unit: unknown


def test_predicted_control_carries_no_gradient_back_to_the_heads():
    rows = sem_rows(2)
    fitted, vocab = prepare(rows, 2)
    stream = ctrl_stream(vocab, fitted)
    b = tp.make_batch(rows, "cpu")
    sem_y, _ = stream.condition(rows, b, "cpu", mode="real")
    ctrl_part(sem_y, stream).sum().backward()
    assert all(p.grad is None for p in stream.enc.heads.parameters())  # control is an input; the heads are trained by the aux loss alone
    sem_y, _ = stream.condition(rows, b, "cpu", mode="real")
    sem_y[:, : stream.enc.d_model].sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in stream.enc.embed.parameters())  # the unit vectors still train the encoder


def test_control_dropout_blanks_the_channels_of_dropped_rows():
    rows = sem_rows(6)
    fitted, vocab = prepare(rows, 6)
    stream = ctrl_stream(vocab, fitted)
    b = tp.make_batch(rows, "cpu")
    sem_y, _ = stream.condition(rows, b, "cpu", mode="oracle", ctrl_dropout=1.0)
    assert (ctrl_part(sem_y, stream) == 0).all() and (sem_y[:, : stream.enc.d_model] != 0).any()
    sem_y, _ = stream.condition(rows, b, "cpu", mode="oracle", ctrl_dropout=0.0)
    assert (ctrl_part(sem_y, stream) != 0).any()


def test_without_control_the_oracle_mode_is_the_real_mode():
    rows = sem_rows(3)
    fitted, vocab = prepare(rows, 3)
    stream = small_stream(vocab, fitted)
    stream.enc.eval()
    b = tp.make_batch(rows, "cpu")
    a, _ = stream.condition(rows, b, "cpu", mode="oracle")
    c, _ = stream.condition(rows, b, "cpu", mode="real")
    assert torch.equal(a, c)


def test_state_remembers_whether_control_channels_are_used():
    rows = sem_rows(3)
    fitted, vocab = prepare(rows, 3)
    again = SemanticStream.from_state(ctrl_stream(vocab, fitted).state())
    assert again.use_ctrl and again.sem_dim == 32 + 8 + 4
    old_style = small_stream(vocab, fitted).state()
    old_style.pop("use_ctrl", None)
    assert not SemanticStream.from_state(old_style).use_ctrl  # a checkpoint from before the option


def test_trainer_with_control_writes_a_checkpoint_that_remembers_it(tmp_path, monkeypatch):
    cache = tiny_cache(tmp_path)
    out = str(tmp_path / "out")
    run_main(monkeypatch, "--cache", cache, "--out-dir", out, "--epochs", "2", "--device", "cpu", "--hidden", "32", "--blocks", "2", "--kernel", "3", "--batch-size", "8",
             "--semantic", "--ctrl", "--ctrl-dropout", "0.3", "--sem-d-model", "16", "--sem-layers", "1", "--sem-heads", "2", "--sem-ff", "32", "--sem-style-dim", "4",
             "--eval-every", "100", "--vocab-min-count", "1")  # fmt: skip
    ck = torch.load(os.path.join(out, "prosody_cfm_best.pt"), map_location="cpu", weights_only=False)
    assert ck["semantic"]["use_ctrl"] is True and ck["model_config"]["sem_dim"] == 16 + 4 + 4


def test_the_planted_effect_is_also_learned_with_measured_control():
    rows = sem_rows(96, seed=1)
    train, valid = rows[:80], rows[80:]
    fitted, vocab = prepare(rows, 80)
    torch.manual_seed(0)
    stream = ctrl_stream(vocab, fitted)
    model = small_cfm(stream)
    opt = torch.optim.AdamW(list(model.parameters()) + list(stream.enc.parameters()), lr=2e-3)
    rng = random.Random(0)
    model.train()
    stream.enc.train()
    for _ in range(12):
        for g in tp.length_batches(train, 16, True, rng):
            rs = [train[i] for i in g]
            b = tp.make_batch(rs, "cpu")
            sem_y, aux = stream.condition(rs, b, "cpu", mode="oracle", ctrl_dropout=0.3)
            loss = model.compute_loss(decoder_h=b["h"], mu_y=b["mu_y"], h_text_y=b["h_text_y"], attn=b["attn"], y_mask=b["y_mask"], y_lengths=b["y_lengths"], g=b["spk"], sem_y=sem_y) + 0.1 * aux
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    stream.enc.eval()
    v = {m: tp.val_loss(model, valid, "cpu", sem=stream, sem_mode=m, draws=4) for m in ("real", "oracle", "none", "shuffle")}
    assert v["real"] < v["none"] * 0.97 and v["shuffle"] > v["real"] * 1.02, v
    assert np.isfinite(v["oracle"])
