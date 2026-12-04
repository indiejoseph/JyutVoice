"""The HTTP API (api/): text splitting, WAV helpers, the reference-clip handling of the service (base64, data URI, file://, the cache of voices), and the endpoints with a
stub in place of the models (no weights are needed; `docker/` runs the real thing)."""
import base64
import io
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("hyperpyyaml")
pytest.importorskip("torchaudio")
from fastapi.testclient import TestClient

import api.main as api_main
from api.audio import apply_level, decode_audio, level_gain, speech_rms, tensor_to_pcm16_bytes, wav_bytes_from_pcm, wav_header
from api.config import APIConfig
from api.models import SpeechRequest
from api.service import Chunk, PromptCacheMiss, SpeechPlan, TTSService, _split_prepared
from api.text_split import sentences, split_text

KEY = "unit-test-key-0123456789"


# ---- text splitting ---------------------------------------------------------------------------------------------------------------------------------------


def test_sentences_end_at_marks_and_keep_closers():
    assert sentences("你好。我係Joseph！今日好嗎？") == ["你好。", "我係Joseph！", "今日好嗎？"]
    assert sentences("佢話「好啊。」然後走咗。") == ["佢話「好啊。」", "然後走咗。"]
    assert sentences("真係咩…？好。") == ["真係咩…？", "好。"]
    assert sentences("一\n二\n") == ["一\n", "二\n"]


def test_full_stop_needs_space_or_end_and_no_digit_before():
    assert sentences("It is 3.5 degrees. Fine.") == ["It is 3.5 degrees. ", "Fine."]
    assert sentences("visit google.com now") == ["visit google.com now"]
    assert sentences("1. one 2. two") == ["1. one 2. two"]  # list numbers are not sentence ends


def test_split_text_packs_sentences_up_to_the_limit():
    text = "甲乙丙丁戊。" * 10  # 6 characters per sentence
    chunks = split_text(text, 20)
    assert all(len(c) <= 20 for c in chunks)
    assert "".join(chunks) == text and len(chunks) == 4  # three sentences (18 characters) per chunk
    assert split_text("好。", 100) == ["好。"]
    assert split_text("   \n ", 100) == []


def test_long_sentence_is_cut_at_commas_then_spaces_then_anywhere():
    clauses = "呢個係一段好長嘅句子，" * 8
    chunks = split_text(clauses, 30)
    assert all(len(c) <= 30 for c in chunks) and "".join(chunks) == clauses
    assert all(c.endswith("，") for c in chunks)
    words = " ".join(["hello"] * 30)
    chunks = split_text(words, 25)
    assert all(len(c) <= 25 for c in chunks) and " ".join(chunks).split() == words.split()
    chunks = split_text("a" * 100, 30)
    assert [len(c) for c in chunks] == [30, 30, 30, 10]


# ---- audio helpers ----------------------------------------------------------------------------------------------------------------------------------------


def test_wav_header_exact_and_placeholder():
    pcm = b"\x01\x00" * 100
    wav = wav_bytes_from_pcm(pcm)
    riff, size, wave, fmt, fmt_len, tag, ch, sr, byte_rate, align, bits, data, data_len = struct.unpack("<4sI4s4sIHHIIHH4sI", wav[:44])
    assert (riff, wave, fmt, data) == (b"RIFF", b"WAVE", b"fmt ", b"data")
    assert (tag, ch, sr, byte_rate, align, bits) == (1, 1, 24000, 48000, 2, 16)
    assert data_len == 200 and size == 36 + 200 and len(wav) == 244
    open_ended = wav_header(None)
    assert len(open_ended) == 44 and struct.unpack("<I", open_ended[4:8])[0] == 0xFFFFFFFF and struct.unpack("<I", open_ended[40:44])[0] == 0xFFFFFFFF


def test_pcm16_rounds_clips_and_has_two_bytes_per_sample():
    pcm = tensor_to_pcm16_bytes(torch.tensor([[0.0, 0.25, -0.25, 2.0, -2.0]]))
    assert struct.unpack("<5h", pcm) == (0, 8192, -8192, 32767, -32767)  # rounded, not truncated (8191.75)


def sine(amplitude, seconds=1.0, sr=24000, hz=220):
    t = torch.arange(int(seconds * sr)) / sr
    return (amplitude * torch.sin(2 * math.pi * hz * t)).unsqueeze(0)


def dbfs(linear):
    return 20 * math.log10(linear)


def test_speech_rms_ignores_pauses_and_the_noise_floor():
    torch.manual_seed(0)
    speech = sine(0.3)
    padded = torch.cat([torch.zeros(1, 24000), speech, torch.zeros(1, 48000), 0.0005 * torch.randn(1, 24000)], dim=1)  # the noise is 52 dB under the speech
    assert speech_rms(speech) == pytest.approx(0.3 / math.sqrt(2), rel=0.01)
    assert speech_rms(padded) == pytest.approx(speech_rms(speech), rel=0.02)


def test_speech_rms_counts_quiet_speech_down_to_40_db_under_the_loudest_frame_and_nothing_below():
    loud, soft, faint = sine(0.3), sine(0.01), sine(0.001)  # 29.5 dB and 49.5 dB under the loud one
    power = lambda *parts: float(torch.cat(parts, dim=1).pow(2).mean())  # noqa: E731
    assert speech_rms(torch.cat([loud, soft], dim=1)) == pytest.approx(math.sqrt(power(loud, soft)), rel=0.01)
    assert speech_rms(torch.cat([loud, faint], dim=1)) == pytest.approx(math.sqrt(power(loud)), rel=0.01)


def test_speech_rms_of_silence_is_zero_and_a_clip_shorter_than_a_frame_still_counts():
    assert speech_rms(torch.zeros(1, 24000)) == 0.0
    assert speech_rms(torch.zeros(1, 100)) == 0.0
    assert speech_rms(torch.zeros(1, 0)) == 0.0
    assert speech_rms(sine(0.3, seconds=0.01, hz=500)) == pytest.approx(0.3 / math.sqrt(2), rel=0.02)  # 240 samples, half a frame, whole periods


def test_level_gain_brings_speech_to_the_target_whatever_it_started_at():
    for amplitude in (0.05, 0.3, 1.2):
        wav = sine(amplitude)
        assert dbfs(speech_rms(wav * level_gain(wav, -20.0))) == pytest.approx(-20.0, abs=0.05)
    assert dbfs(speech_rms(sine(0.3) * level_gain(sine(0.3), -14.0))) == pytest.approx(-14.0, abs=0.05)
    assert level_gain(torch.zeros(1, 24000), -20.0) == 1.0  # nothing to level: no inf or nan


def test_apply_level_lowers_the_gain_rather_than_clip():
    spiky = sine(0.1)
    spiky[0, 5000] = 0.9
    out = apply_level(spiky, 5.0)  # 5 x 0.9 would be 4.5
    assert out.abs().max() == pytest.approx(0.99, abs=1e-6)
    assert torch.allclose(out, spiky * (0.99 / 0.9), atol=1e-6)  # the whole chunk is scaled, nothing is flat-topped
    assert torch.allclose(apply_level(sine(0.1), 2.0), sine(0.1) * 2.0, atol=1e-6)  # below the ceiling the gain is exactly the one asked for


def sine_wav(seconds=1.0, sr=16000):
    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * sr)) / sr)).astype("float32"), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_decode_audio_wav_and_junk():
    wav, sr = decode_audio(sine_wav(1.0, 16000))
    assert sr == 16000 and wav.shape == (1, 16000) and wav.dtype == torch.float32
    with pytest.raises(ValueError, match="not an audio file"):
        decode_audio(b"this is not audio")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_decode_audio_m4a_through_ffmpeg(tmp_path):
    src, dst = tmp_path / "a.wav", tmp_path / "a.m4a"
    src.write_bytes(sine_wav(1.0, 16000))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), str(dst)], check=True)  # the index (moov) is at the end: not readable from a pipe
    wav, sr = decode_audio(dst.read_bytes())
    assert abs(wav.shape[1] / sr - 1.0) < 0.1 and wav.abs().max() > 0.1


# ---- the service: reference clip and cache of voices -------------------------------------------------------------------------------------------------------


def make_service(tmp_path=None, **cfg):
    svc = TTSService.__new__(TTSService)  # no models: only the parts that deal with the request
    import tempfile
    cfg.setdefault("prompt_cache_dir", str(tmp_path) if tmp_path is not None else tempfile.mkdtemp(prefix="jyutvoice-prompts-"))
    svc.cfg = APIConfig(**cfg)
    svc._cache = OrderedDict()
    svc._cache_lock = threading.Lock()
    svc._lock = threading.Lock()
    svc.fast_decoder = None  # the distilled few-step decoder (FLOW_STUDENT): absent unless a test sets one
    svc.contour_decoder = svc.contour_head = None  # the experimental contour decoder (CONTOUR_HEAD / CONTOUR_STUDENT): absent unless a test sets one
    svc.calls = []

    def speaker(payload):
        svc.calls.append(payload)
        return torch.full((1, 192), float(len(payload))), torch.zeros(1, 80)

    svc._speaker = speaker
    return svc


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


CLIP = bytes(range(256)) * 4


def test_prompt_audio_as_raw_base64_data_uri_and_wrapped_base64():
    svc = make_service()
    for value in (b64(CLIP), "data:audio/wav;base64," + b64(CLIP), "data:audio/wav;codecs=pcm;base64," + b64(CLIP), base64.encodebytes(CLIP).decode(), b64(CLIP).rstrip("=")):
        assert svc._read_prompt_bytes(value) == CLIP
    urlsafe = base64.urlsafe_b64encode(bytes([251, 255, 254, 250] * 10)).decode()
    assert "-" in urlsafe or "_" in urlsafe
    assert svc._read_prompt_bytes(urlsafe) == bytes([251, 255, 254, 250] * 10)


@pytest.mark.parametrize("value", ["not base64 at all!!", "ab$cd", "", "   ", "data:audio/wav;base64,"])
def test_invalid_base64_is_a_value_error(value):
    with pytest.raises(ValueError):
        make_service()._read_prompt_bytes(value)


def test_prompt_size_limit():
    svc = make_service(max_prompt_bytes=1000)
    assert svc._read_prompt_bytes(b64(b"x" * 900)) == b"x" * 900
    with pytest.raises(ValueError, match="larger"):
        svc._read_prompt_bytes(b64(b"x" * 2000))


def test_file_uri_only_under_the_configured_root(tmp_path):
    root = tmp_path / "prompts"
    root.mkdir()
    (root / "a.wav").write_bytes(CLIP)
    outside = tmp_path / "secret.wav"
    outside.write_bytes(b"secret")
    (root / "link.wav").symlink_to(outside)

    assert "not enabled" in str(pytest.raises(ValueError, make_service()._read_prompt_bytes, f"file://{root}/a.wav").value)
    svc = make_service(prompt_audio_root=str(root))
    assert svc._read_prompt_bytes(f"file://{root}/a.wav") == CLIP
    for bad in (f"file://{outside}", f"file://{root}/../secret.wav", f"file://{root}/link.wav", f"file://{root}-evil/a.wav"):
        with pytest.raises(ValueError, match="outside"):
            svc._read_prompt_bytes(bad)
    with pytest.raises(ValueError, match="does not exist"):
        svc._read_prompt_bytes(f"file://{root}/missing.wav")


def req(**kw):
    kw.setdefault("input", "你好")
    return SpeechRequest(**kw)


def test_voice_cache_by_content_and_by_id():
    svc = make_service()
    key, spk, c = svc._voice(req(prompt_audio=b64(CLIP)))
    assert key.startswith("pc_") and len(key) == 3 + 32
    key2, spk2, _ = svc._voice(req(prompt_audio="data:audio/wav;base64," + b64(CLIP)))  # the same clip in another notation: the same voice
    assert key2 == key and torch.equal(spk, spk2) and len(svc.calls) == 1
    key3, spk3, _ = svc._voice(req(prompt_cache_id=key))
    assert key3 == key and torch.equal(spk, spk3) and len(svc.calls) == 1
    assert svc._voice(req(prompt_audio=b64(CLIP + b"1")))[0] != key and len(svc.calls) == 2


def test_voice_errors():
    svc = make_service()
    with pytest.raises(PromptCacheMiss):
        svc._voice(req(prompt_cache_id="pc_" + "0" * 32))
    with pytest.raises(PromptCacheMiss):  # malformed ids can never name a file
        svc._voice(req(prompt_cache_id="pc_x"))
        svc._voice(req(prompt_cache_id="../../etc/passwd"))
    with pytest.raises(ValueError, match="not both"):
        svc._voice(req(prompt_audio=b64(CLIP), prompt_cache_id="pc_x"))
    with pytest.raises(ValueError, match="required"):
        svc._voice(req())
    assert not issubclass(PromptCacheMiss, ValueError)  # 404, not 400


def test_voice_cache_survives_a_restart(tmp_path):
    first = make_service(tmp_path / "cache")
    key, spk, _ = first._voice(req(prompt_audio=b64(CLIP)))
    assert (tmp_path / "cache" / key).is_file()  # the clip, by content hash
    second = make_service(tmp_path / "cache")  # empty memory, same directory
    key2, spk2, _ = second._voice(req(prompt_cache_id=key))
    assert key2 == key and torch.equal(spk, spk2) and len(second.calls) == 1
    with pytest.raises(PromptCacheMiss):  # deleted file reads as never-sent
        (tmp_path / "cache" / key).unlink()
        make_service(tmp_path / "cache")._voice(req(prompt_cache_id=key))


def test_voice_cache_is_lru():
    svc = make_service(prompt_cache_size=2)
    a, b, c = (svc._voice(req(prompt_audio=b64(bytes([i]) * 64)))[0] for i in range(3))
    with pytest.raises(PromptCacheMiss):
        svc._voice(req(prompt_cache_id=a))
    svc._voice(req(prompt_cache_id=b))  # b is now the most recent: the next new voice evicts c
    d = svc._voice(req(prompt_audio=b64(b"\x09" * 64)))[0]
    svc._voice(req(prompt_cache_id=b))
    svc._voice(req(prompt_cache_id=d))
    with pytest.raises(PromptCacheMiss):
        svc._voice(req(prompt_cache_id=c))


def test_input_length_limit():
    svc = make_service(max_input_chars=10)
    with pytest.raises(ValueError, match="limit"):
        svc.prepare_speech_context(req(input="好" * 11, prompt_audio=b64(CLIP)))


def tokens_of(text):
    import numpy as np

    words = text.split(" ")
    return {"x": np.zeros((1, 2 * len(words) + 1), dtype=np.int64)}


def test_text_that_exceeds_the_encoder_is_cut_at_word_breaks():
    text = " ".join(["我", "喺", "machine learning", "公司", "做", "嘢"] * 4)
    pieces = _split_prepared(text, tokens_of, max_tokens=17)
    assert len(pieces) > 1 and all(t["x"].shape[1] <= 17 for _, t in pieces)
    assert " ".join(p for p, _ in pieces).split(" ") == text.split(" ") and all("machine learning" in p or "machine" not in p for p, _ in pieces)
    assert _split_prepared("我 喺", tokens_of, 17)[0][0] == "我 喺"
    with pytest.raises(ValueError, match="word break"):
        _split_prepared("a" * 40, lambda t: {"x": __import__("numpy").zeros((1, 40))}, 17)
    with pytest.raises(ValueError, match="word break"):
        _split_prepared("machine learning", lambda t: {"x": __import__("numpy").zeros((1, 40))}, 17)  # the only space is inside an English phrase


def test_plan_skips_chunks_without_anything_to_read(monkeypatch):
    import numpy as np

    import api.service as service

    svc = make_service(max_chunk_chars=10)
    svc.acoustic = SimpleNamespace(add_blank=True, max_tokens=100)
    monkeypatch.setattr(service, "prepare_text", lambda text, lang, segmentation, normalize, jyutping=False: text)  # no pydips or WeTextProcessing here
    monkeypatch.setattr(service, "text_tokens", lambda text, lang, add_blank, jyutping=False: {"x": np.zeros((1, 2 * len(text) + 1), dtype=np.int64)})
    settings = {"flow_steps": 10, "length_scale": 1.0, "dp_temperature": 0.3, "dp_pause_temperature": 1.0, "prosody_temperature": 0.5, "use_prosody": True, "seed": 0}
    plan = lambda text: svc._plan_text(text, torch.zeros(1, 192), torch.zeros(1, 80), settings, normalize=True)  # noqa: E731
    assert [c.text for c in plan("你好。我係Joseph。").chunks] == ["你好。", "我係Joseph。"]
    svc.cfg.max_chunk_chars = 3
    assert [c.text for c in plan("你好。 。。 ！！").chunks] == ["你好。"]  # the chunks "。。" and "！！" are marks alone: no speech
    svc.cfg.max_chunk_chars = 10
    for text in ("。。。 ！！", "   ", "…"):
        with pytest.raises(ValueError, match="nothing to read"):
            plan(text)


def leveled_service(monkeypatch, waves):
    """A service whose vocoder gives `waves[seed]` (what HiFT returns with its limiter off), chunk i being drawn with seed i."""
    import api.service as service

    svc = make_service()
    svc.acoustic = svc.decoder = svc.hift = None
    svc.device = torch.device("cpu")
    monkeypatch.setattr(service, "synthesise_wave", lambda *args, seed, **kwargs: (waves[seed], {"frames": 1, "t_acoustic": 0.0, "t_vocoder": 0.0}))
    return svc


def plan_of(chunks, level_dbfs):
    import numpy as np

    return SpeechPlan(
        chunks=[Chunk("x", {"x": np.zeros((1, 3), dtype=np.int64)}) for _ in range(chunks)], spk_embed=torch.zeros(1, 192), c=torch.zeros(1, 80), seed=0, flow_steps=10,
        length_scale=1.0, dp_temperature=0.3, dp_pause_temperature=1.0, prosody_temperature=0.5, use_prosody=True, level_dbfs=level_dbfs,
    )  # fmt: skip


def test_speech_is_levelled_to_the_target_and_never_clips(monkeypatch):
    hot = sine(1.2)  # the vocoder's own output for some voices: 1.2 x full scale (its limiter would have flattened it)
    out = leveled_service(monkeypatch, {0: hot})._synthesise(plan_of(1, -20.0), 0)
    assert dbfs(speech_rms(out)) == pytest.approx(-20.0, abs=0.1) and out.abs().max() <= 0.99


def test_a_silent_chunk_stays_silent(monkeypatch):
    out = leveled_service(monkeypatch, {0: torch.zeros(1, 2400)})._synthesise(plan_of(1, -20.0), 0)
    assert out.shape == (1, 2400) and float(out.abs().max()) == 0.0


def test_one_gain_serves_every_chunk_of_a_request(monkeypatch):
    loud, quiet = sine(1.2), sine(0.05)
    svc = leveled_service(monkeypatch, {0: loud, 1: quiet})
    plan = plan_of(2, -20.0)
    first, second = svc._synthesise(plan, 0), svc._synthesise(plan, 1)
    gain = float(first.abs().max() / loud.abs().max())
    assert second.abs().max() == pytest.approx(float(quiet.abs().max()) * gain, rel=1e-4)  # a quiet chunk stays quieter by the same ratio: no steps between chunks
    assert plan.gain == pytest.approx(gain, rel=1e-4)


def test_a_later_chunk_that_would_pass_the_ceiling_is_lowered_alone(monkeypatch):
    quiet, loud = sine(0.05), sine(1.2)
    svc = leveled_service(monkeypatch, {0: quiet, 1: loud})
    plan = plan_of(2, -20.0)
    svc._synthesise(plan, 0)  # the gain is about 20 dB up
    assert svc._synthesise(plan, 1).abs().max() == pytest.approx(0.99, abs=1e-6)


def test_without_levelling_the_output_is_the_vocoders_own_with_its_old_ceiling(monkeypatch):
    svc = leveled_service(monkeypatch, {0: sine(1.2), 1: sine(0.3)})
    plan = plan_of(2, None)
    assert torch.equal(svc._synthesise(plan, 0), torch.clamp(sine(1.2), -0.99, 0.99))
    assert torch.equal(svc._synthesise(plan, 1), sine(0.3))


def planned(monkeypatch, cfg=None, fast=False, contour=False, **request):
    import numpy as np

    import api.service as service

    svc = make_service(**(cfg or {}))
    svc.fast_decoder = object() if fast else None
    svc.contour_decoder = svc.contour_head = object() if contour else None
    svc.acoustic = SimpleNamespace(add_blank=True, max_tokens=100, has_prosody=True)
    monkeypatch.setattr(service, "prepare_text", lambda text, lang, segmentation, normalize, jyutping=False: text)
    monkeypatch.setattr(service, "text_tokens", lambda text, lang, add_blank, jyutping=False: {"x": np.zeros((1, 2 * len(text) + 1), dtype=np.int64)})
    request.setdefault("input", "你好。")
    return svc.prepare_speech_context(req(prompt_audio=b64(CLIP), **request))["prepared"]


def test_loudness_is_levelled_by_default_and_the_request_and_server_can_switch_it(monkeypatch):
    assert planned(monkeypatch).level_dbfs == -20.0
    assert planned(monkeypatch, normalize_loudness=False).level_dbfs is None
    assert planned(monkeypatch, cfg={"normalize_loudness": False}).level_dbfs is None
    assert planned(monkeypatch, cfg={"normalize_loudness": False}, normalize_loudness=True).level_dbfs == -20.0
    assert planned(monkeypatch, cfg={"output_level_dbfs": -17.5}).level_dbfs == -17.5
    assert planned(monkeypatch, cfg={"output_level_dbfs": -17.5}, normalize_loudness=False).level_dbfs is None


def test_the_pad_edges_are_trimmed_by_default_and_the_request_and_server_can_switch_it(monkeypatch):
    assert planned(monkeypatch).trim_edges is True
    assert planned(monkeypatch, trim_edges=False).trim_edges is False
    assert planned(monkeypatch, cfg={"trim_edges": False}).trim_edges is False
    assert planned(monkeypatch, cfg={"trim_edges": False}, trim_edges=True).trim_edges is True


def test_every_chunk_is_synthesised_with_the_trim_setting_of_the_plan(monkeypatch):
    import api.service as service

    seen = []
    svc = make_service()
    svc.acoustic = svc.decoder = svc.hift = None
    svc.device = torch.device("cpu")
    monkeypatch.setattr(service, "synthesise_wave", lambda *args, seed, **kw: (seen.append(kw["trim_edges"]) or sine(0.3), {"frames": 1, "t_acoustic": 0.0, "t_vocoder": 0.0}))
    for trim in (True, False):
        plan = plan_of(2, None)
        plan.trim_edges = trim
        for i in range(2):
            svc._synthesise(plan, i)
    assert seen == [True, True, False, False]


def test_wav_and_pcm_outputs_and_streaming_order():
    svc = make_service()
    svc._synthesise = lambda plan, i: torch.full((1, 240 * (i + 1)), 0.25)
    plan = plan_of(3, None)
    wav_request, pcm_request = SimpleNamespace(output_format="wav"), SimpleNamespace(output_format="pcm")
    samples = 240 + 480 + 720
    whole = svc.generate_speech_bytes(wav_request, plan)
    assert len(whole) == 44 + 2 * samples and struct.unpack("<I", whole[40:44])[0] == 2 * samples
    assert len(svc.generate_speech_bytes(pcm_request, plan)) == 2 * samples
    parts = list(svc.stream_speech_bytes(wav_request, plan))
    assert parts[0] == wav_header(None) and [len(p) for p in parts[1:]] == [480, 960, 1440]
    assert b"".join(parts[1:]) == whole[44:]
    assert [len(p) for p in svc.stream_speech_bytes(pcm_request, plan)] == [480, 960, 1440]


def test_streaming_ends_quietly_when_a_chunk_fails():
    svc = make_service()

    def synth(plan, i):
        if i == 1:
            raise RuntimeError("boom")
        return torch.zeros(1, 240)

    svc._synthesise = synth
    parts = list(svc.stream_speech_bytes(SimpleNamespace(output_format="pcm"), plan_of(3, None)))
    assert [len(p) for p in parts] == [480]


# ---- the endpoints ----------------------------------------------------------------------------------------------------------------------------------------


class FakeService:
    """Stands in for TTSService: records the requests, answers the way the real one reports errors."""

    def __init__(self):
        self.loaded = True
        self.requests = []

    def is_loaded(self):
        return self.loaded

    def info(self):
        return {"duration_model": "flow", "prosody": True, "fast_decoder": True, "contour_decoder": False, "decoder": "cfm", "cached_prompts": 2}

    def prepare_speech_context(self, request):
        self.requests.append(request)
        if request.input == "unknown voice":
            raise PromptCacheMiss("prompt_cache_id 'pc_x' is not in the cache")
        if request.input == "bad input":
            raise ValueError("input has nothing to read")
        if request.input == "crash":
            raise RuntimeError("model exploded")
        return {"prompt_cache_id": "pc_" + "a" * 32, "prepared": SimpleNamespace(n=2)}

    def to_jyutping(self, request):
        self.requests.append(request)
        if request.input == "bad input":
            raise ValueError("input is too long")
        if request.input == "crash":
            raise RuntimeError("model exploded")
        return {"input": request.input, "normalized_text": "我", "jyutping": "ngo5", "tokens": [{"text": "我", "kind": "zh", "jyutping": "ngo5"}]}

    def generate_speech_bytes(self, request, plan):
        pcm = b"\x00\x01" * 2400
        return wav_bytes_from_pcm(pcm) if request.output_format == "wav" else pcm

    def stream_speech_bytes(self, request, plan):
        if request.output_format == "wav":
            yield wav_header(None)
        yield b"\x00\x01" * 1200
        yield b"\x00\x01" * 1200


@pytest.fixture
def client(monkeypatch):
    fake = FakeService()
    monkeypatch.setattr(api_main, "get_service", lambda: fake)
    monkeypatch.setattr(api_main.config, "api_key", KEY)
    monkeypatch.setattr(api_main.config, "require_api_key", True)
    c = TestClient(api_main.app, raise_server_exceptions=False)  # no `with`: the lifespan would load the models
    c.fake = fake
    return c


# ---- the contour decoder option (experimental) ------------------------------------------------------------------------------------------------------------


def test_decoder_contour_takes_two_steps_by_default_and_the_contour_settings(monkeypatch):
    plan = planned(monkeypatch, contour=True, decoder="contour")
    assert plan.decoder == "contour" and plan.flow_steps == 2 and plan.contour_gain == 1.0 and plan.contour_expressiveness is None
    plan = planned(monkeypatch, contour=True, decoder="contour", flow_steps=1, contour_gain=1.5, contour_expressiveness=5.0)
    assert plan.flow_steps == 1 and plan.contour_gain == 1.5 and plan.contour_expressiveness == 5.0
    for steps in (3, 10):
        with pytest.raises(ValueError, match="1 or 2"):
            planned(monkeypatch, contour=True, decoder="contour", flow_steps=steps)


def test_decoder_contour_is_refused_without_its_weights_with_events_or_without_prosody(monkeypatch):
    with pytest.raises(ValueError, match="CONTOUR_HEAD"):
        planned(monkeypatch, decoder="contour")
    with pytest.raises(ValueError, match="event tags"):
        planned(monkeypatch, contour=True, decoder="contour", input="你好<laugh>。")
    with pytest.raises(ValueError, match="ProsodyCFM"):
        planned(monkeypatch, contour=True, decoder="contour", prosody=False)


def test_the_contour_settings_need_decoder_contour(monkeypatch):
    with pytest.raises(ValueError, match="only apply with decoder=contour"):
        planned(monkeypatch, contour=True, contour_gain=1.5)
    with pytest.raises(ValueError, match="only apply with decoder=contour"):
        planned(monkeypatch, contour=True, decoder="fast", fast=True, contour_expressiveness=4.0)
    plan = planned(monkeypatch, contour=True)  # a server that has the contour weights still serves a plain request with the teacher
    assert plan.decoder == "cfm" and plan.flow_steps == 10


def test_the_contour_request_fields_are_checked_and_reach_the_service(client):
    assert SpeechRequest(input="x").contour_gain is None and SpeechRequest(input="x").contour_expressiveness is None
    body = {**BODY, "decoder": "contour", "contour_gain": 1.5, "contour_expressiveness": 5}
    assert client.post("/v1/audio/speech", json=body, headers=AUTH).status_code == 200
    assert client.fake.requests[-1].decoder == "contour" and client.fake.requests[-1].contour_gain == 1.5
    assert client.post("/v1/audio/speech", json={**BODY, "decoder": "contour", "contour_gain": 9}, headers=AUTH).status_code == 422
    assert client.post("/v1/audio/speech", json={**BODY, "decoder": "contour", "contour_expressiveness": -1}, headers=AUTH).status_code == 422


def test_a_contour_plan_is_synthesised_with_the_contour_decoder_and_the_head(monkeypatch):
    import api.service as service

    seen = []
    svc = make_service()
    svc.acoustic = svc.hift = None
    svc.decoder, svc.fast_decoder, svc.contour_decoder, svc.contour_head = "teacher", "student", "contour student", "head"
    svc.device = torch.device("cpu")
    monkeypatch.setattr(service, "synthesise_wave", lambda acoustic, decoder, *args, seed, n_timesteps, contour=None, **kwargs: (seen.append((decoder, n_timesteps, contour)) or sine(0.1), {"frames": 1, "t_acoustic": 0.0, "t_vocoder": 0.0}))
    p = plan_of(1, None)
    p.decoder, p.flow_steps, p.contour_gain, p.contour_expressiveness = "contour", 2, 1.5, 5.0
    svc._synthesise(p, 0)
    svc._synthesise(plan_of(1, None), 0)
    assert seen == [("contour student", 2, {"head": "head", "gain": 1.5, "expressiveness": 5.0}), ("teacher", 10, None)]


AUTH = {"Authorization": f"Bearer {KEY}"}
BODY = {"input": "你好，我係 Joseph。", "prompt_audio": b64(CLIP)}


def test_root_and_health_need_no_key(client):
    assert client.get("/").json()["status"] == "running"
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "healthy", "model_loaded": True, "device": "cpu", "precision": "fp32", "vocoder_precision": "fp32", "duration_model": "flow", "prosody": True, "fast_decoder": True, "contour_decoder": False, "decoder": "cfm", "compiled_decoder": False,
        "cached_prompts": 2, "version": "1.0.0",
    }  # fmt: skip
    client.fake.loaded = False
    assert client.get("/health").status_code == 503


def test_speech_requires_the_bearer_key(client, monkeypatch):
    assert client.post("/v1/audio/speech", json=BODY).status_code == 401
    assert client.post("/v1/audio/speech", json=BODY, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/v1/audio/speech", json=BODY, headers={"Authorization": KEY}).status_code == 401  # no "Bearer"
    assert client.post("/v1/audio/speech", json=BODY, headers=AUTH).status_code == 200
    assert client.fake.requests and len(client.fake.requests) == 1  # the refused requests never reached the service
    monkeypatch.setattr(api_main.config, "require_api_key", False)
    assert client.post("/v1/audio/speech", json=BODY).status_code == 200


def test_speech_returns_wav_with_headers(client):
    r = client.post("/v1/audio/speech", json=BODY, headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    assert r.content[:4] == b"RIFF" and len(r.content) == 44 + 4800
    assert r.headers["prompt-cache-id"] == "pc_" + "a" * 32 and r.headers["x-tts-model"] == "jyutvoice"
    assert r.headers["content-disposition"] == 'attachment; filename="speech.wav"'
    assert r.headers["x-audio-duration"] == "0.100"
    assert client.fake.requests[0].prompt_audio == BODY["prompt_audio"] and client.fake.requests[0].stream is False


def test_pcm_format_and_response_format_alias(client):
    r = client.post("/v1/audio/speech", json={**BODY, "format": "pcm"}, headers=AUTH)
    assert r.headers["content-type"] == "audio/pcm" and len(r.content) == 4800 and r.headers["x-audio-duration"] == "0.100"
    r = client.post("/v1/audio/speech", json={**BODY, "format": "wav", "response_format": "pcm"}, headers=AUTH)
    assert r.headers["content-type"] == "audio/pcm"
    assert client.post("/v1/audio/speech", json={**BODY, "format": "mp3"}, headers=AUTH).status_code == 422


def test_streaming_response(client):
    r = client.post("/v1/audio/speech", json={**BODY, "stream": True}, headers=AUTH)
    assert r.status_code == 200 and r.headers["prompt-cache-id"].startswith("pc_")
    assert r.content[:44] == wav_header(None) and len(r.content) == 44 + 4800
    r = client.post("/v1/audio/speech", json={**BODY, "stream": True, "format": "pcm"}, headers=AUTH)
    assert len(r.content) == 4800


def test_errors_map_to_status_codes(client):
    post = lambda text: client.post("/v1/audio/speech", json={**BODY, "input": text}, headers=AUTH)  # noqa: E731
    assert post("unknown voice").status_code == 404 and "cache" in post("unknown voice").json()["detail"]
    assert post("bad input").status_code == 400 and post("bad input").json()["detail"] == "input has nothing to read"
    assert post("crash").status_code == 500


def test_request_validation(client):
    post = lambda body: client.post("/v1/audio/speech", json=body, headers=AUTH).status_code  # noqa: E731
    assert post({"prompt_audio": b64(CLIP)}) == 422  # no input
    assert post({**BODY, "input": ""}) == 422
    assert post({**BODY, "speed": 0}) == 422 and post({**BODY, "speed": 9}) == 422 and post({**BODY, "speed": 1.5}) == 200
    assert post({**BODY, "seed": -1}) == 422 and post({**BODY, "seed": 7}) == 200
    assert post({**BODY, "flow_steps": 0}) == 422 and post({**BODY, "flow_steps": 5}) == 200


def test_fields_of_the_soulx_api_are_tolerated(client):
    body = {**BODY, "model": "soulx", "prompt_text": "transcript", "voice": "alloy", "language": "yue", "temperature": 0.6, "top_k": 100, "top_p": 0.9, "repetition_penalty": 1.1,
            "pronunciation_fix": True, "normalize_loudness": True, "chunk_size": 25}  # fmt: skip
    r = client.post("/v1/audio/speech", json=body, headers=AUTH)
    assert r.status_code == 200 and r.headers["x-tts-model"] == "soulx"


def test_normalize_loudness_is_a_real_field_that_reaches_the_service(client):
    assert client.post("/v1/audio/speech", json={**BODY, "normalize_loudness": False}, headers=AUTH).status_code == 200
    assert client.fake.requests[-1].normalize_loudness is False
    assert client.post("/v1/audio/speech", json=BODY, headers=AUTH).status_code == 200
    assert client.fake.requests[-1].normalize_loudness is None  # the server's default applies
    assert client.post("/v1/audio/speech", json={**BODY, "normalize_loudness": "loud"}, headers=AUTH).status_code == 422


def test_trim_edges_is_a_real_field_that_reaches_the_service(client):
    assert client.post("/v1/audio/speech", json={**BODY, "trim_edges": False}, headers=AUTH).status_code == 200
    assert client.fake.requests[-1].trim_edges is False
    assert client.post("/v1/audio/speech", json=BODY, headers=AUTH).status_code == 200
    assert client.fake.requests[-1].trim_edges is None  # the server's default applies
    assert client.post("/v1/audio/speech", json={**BODY, "trim_edges": "yes please"}, headers=AUTH).status_code == 422


def test_prompt_cache_id_request_and_oversized_body(client, monkeypatch):
    r = client.post("/v1/audio/speech", json={"input": "你好", "prompt_cache_id": "pc_" + "a" * 32}, headers=AUTH)
    assert r.status_code == 200 and client.fake.requests[-1].prompt_audio is None
    monkeypatch.setattr(api_main.config, "max_request_bytes", 100)
    r = client.post("/v1/audio/speech", json=BODY, headers=AUTH)
    assert r.status_code == 413 and r.json()["error"] == "RequestEntityTooLarge"


# ---- configuration ----------------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.skipif("LENGTH_SCALE" in os.environ, reason="the default is read from the environment when the module is imported")
def test_the_default_pace_is_the_one_that_matches_the_teachers_for_the_shipped_model():
    """The English-capable sampler renders about 10% short at a length scale of 1.0 (median length ratio 0.90 against the teacher, 4.6 against 4.2 syllables/s);
    1.1 gives 0.99 (docs/training.md)."""
    assert APIConfig().length_scale == 1.1


@pytest.mark.skipif("OUTPUT_LEVEL_DBFS" in os.environ or "NORMALIZE_LOUDNESS" in os.environ, reason="the defaults are read from the environment when the module is imported")
def test_the_default_output_level_is_the_one_the_prompted_demo_renders_have():
    """Without a decoder prompt the vocoder's level swings 12 dB with the voice and clips for some (speech RMS -9.8 ... -21.7 dBFS, peaks to +3.8); the prompted
    renders sit at about -20.5 (docs/decisions-and-known-issues.md)."""
    assert APIConfig().normalize_loudness is True and APIConfig().output_level_dbfs == -20.0


@pytest.mark.parametrize("key", ["", "changeme", "change-me-please", "dev", "test", "my-dev-key"])
def test_weak_or_missing_key_stops_the_server(key):
    with pytest.raises(RuntimeError):
        APIConfig(api_key=key, require_api_key=True).validate_runtime_security()


def test_real_key_or_disabled_auth_is_accepted():
    APIConfig(api_key=KEY, require_api_key=True).validate_runtime_security()
    APIConfig(api_key="", require_api_key=False).validate_runtime_security()


def test_wildcard_cors_with_credentials_is_refused():
    with pytest.raises(ValueError):
        APIConfig(cors_allowed_origins=("*",), cors_allow_credentials=True)


# ---- Jyutping in the input, and the text-to-Jyutping endpoint ----------------------------------------------------------------------------------------------------


def front_end_spy(monkeypatch, **cfg):
    """The front end replaced by recorders of the `jyutping` flag they were called with (`cfg`: settings of the service)."""
    import numpy as np

    import api.service as service

    seen = {"prepare": [], "tokens": []}

    def prepare(text, lang, segmentation, normalize, jyutping=False):
        seen["prepare"].append(jyutping)
        return text

    def tokens(text, lang, add_blank, jyutping=False):
        seen["tokens"].append(jyutping)
        return {"x": np.zeros((1, 2 * len(text) + 1), dtype=np.int64)}

    monkeypatch.setattr(service, "prepare_text", prepare)
    monkeypatch.setattr(service, "text_tokens", tokens)
    svc = make_service(**cfg)
    svc.acoustic = SimpleNamespace(add_blank=True, max_tokens=100)
    settings = {"flow_steps": 10, "length_scale": 1.0, "dp_temperature": 0.3, "dp_pause_temperature": 1.0, "prosody_temperature": 0.5, "use_prosody": True, "seed": 0}
    plan = lambda text, input_type="auto": svc._plan_text(text, torch.zeros(1, 192), torch.zeros(1, 80), settings, True, input_type)  # noqa: E731
    plan.svc = svc  # for tests that set more of the service (the event library)
    return plan, seen


def test_input_type_is_auto_by_default_and_checked():
    assert SpeechRequest(input="nei5 hou2").input_type == "auto"
    for value in ("auto", "text", "jyutping", "ssml"):
        assert SpeechRequest(input="x", input_type=value).input_type == value
    with pytest.raises(ValueError):
        SpeechRequest(input="x", input_type="pinyin")


def test_auto_reads_syllables_and_text_leaves_the_old_behaviour(monkeypatch):
    plan, seen = front_end_spy(monkeypatch)
    plan("我想講 nei5 hou2。")
    assert seen == {"prepare": [True], "tokens": [True]}
    seen["prepare"].clear(), seen["tokens"].clear()
    plan("我想講 nei5 hou2。", "text")
    assert seen == {"prepare": [False], "tokens": [False]}


def test_jyutping_only_input_refuses_anything_else_and_names_it(monkeypatch):
    plan, seen = front_end_spy(monkeypatch)
    plan("nei5 hou2， maa1？", "jyutping")
    assert seen["prepare"] == [True]
    for text, bad in [("nei5 hello", "hello"), ("nei5 你好嗎", "你好嗎"), ("ngo5 3 hou2", "3")]:
        with pytest.raises(ValueError, match=f"jyutping.*{bad}"):
            plan(text, "jyutping")


def test_prepare_speech_context_passes_the_input_type_on(monkeypatch):
    plan, seen = front_end_spy(monkeypatch)
    svc = make_service()
    svc._voice = lambda request: ("pc_x", torch.zeros(1, 192), torch.zeros(1, 80))
    svc.acoustic = SimpleNamespace(add_blank=True, max_tokens=100, has_prosody=True)
    svc.prepare_speech_context(req(input="nei5 hou2", input_type="jyutping", prompt_audio=b64(CLIP)))
    svc.prepare_speech_context(req(input="nei5 hou2", input_type="text", prompt_audio=b64(CLIP)))
    assert seen["prepare"] == [True, False]


def test_to_jyutping_service_prepares_the_text_and_returns_tokens_and_the_line(monkeypatch):
    import api.service as service
    from api.models import JyutpingRequest

    calls = {}
    monkeypatch.setattr(service, "prepare_text", lambda text, lang, segmentation, normalize, jyutping=False: calls.setdefault("prepare", (text, normalize, jyutping)) and "我 喺 Zoom")
    monkeypatch.setattr(service, "text_readings", lambda prepared: [{"text": "我", "kind": "zh", "jyutping": "ngo5"}, {"text": "Zoom", "kind": "en", "jyutping": None}])
    svc = make_service()
    out = svc.to_jyutping(JyutpingRequest(input="我喺Zoom"))
    assert out == {"input": "我喺Zoom", "normalized_text": "我 喺 Zoom", "jyutping": "ngo5 Zoom", "tokens": [{"text": "我", "kind": "zh", "jyutping": "ngo5"}, {"text": "Zoom", "kind": "en", "jyutping": None}]}
    assert calls["prepare"] == ("我喺Zoom", svc.cfg.text_normalize, True)  # normalisation as configured, typed syllables kept
    svc.to_jyutping(JyutpingRequest(input="我", normalize_text=False))
    svc.cfg.max_input_chars = 3
    svc.to_jyutping(JyutpingRequest(input="好" * 3))  # exactly the limit is fine
    with pytest.raises(ValueError, match="limit"):
        svc.to_jyutping(JyutpingRequest(input="好" * 4))


def test_jyutping_endpoint_needs_the_key_and_returns_json(client):
    body = {"input": "我"}
    assert client.post("/v1/text/jyutping", json=body).status_code == 401
    r = client.post("/v1/text/jyutping", json=body, headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
    assert r.json() == {"input": "我", "normalized_text": "我", "jyutping": "ngo5", "tokens": [{"text": "我", "kind": "zh", "jyutping": "ngo5"}]}


def test_jyutping_endpoint_errors_and_validation(client):
    post = lambda body: client.post("/v1/text/jyutping", json=body, headers=AUTH)  # noqa: E731
    assert post({"input": "bad input"}).status_code == 400 and post({"input": "bad input"}).json()["detail"] == "input is too long"
    assert post({"input": "crash"}).status_code == 500
    assert post({}).status_code == 422 and post({"input": ""}).status_code == 422 and post({"input": "我", "normalize_text": "maybe"}).status_code == 422
    assert post({"input": "我", "normalize_text": False}).status_code == 200 and client.fake.requests[-1].normalize_text is False


def test_speech_request_with_input_type_reaches_the_service(client):
    assert client.post("/v1/audio/speech", json={**BODY, "input_type": "jyutping"}, headers=AUTH).status_code == 200
    assert client.fake.requests[-1].input_type == "jyutping"
    assert client.post("/v1/audio/speech", json={**BODY, "input_type": "pinyin"}, headers=AUTH).status_code == 422


# ---- SSML: pauses, rate, volume, pronunciation ------------------------------------------------------------------------------------------------------------

PAUSES = """<speak>
  你好 <break time="1s"/> 這是停頓一秒鐘後的語音。
  <break time="500ms"/> 這是停頓半秒鐘後的語音。
</speak>"""


def silence(ms):
    return b"\x00\x00" * (24 * ms)  # 24 kHz, PCM16: 24 samples of 2 bytes per millisecond


def test_the_pauses_of_an_ssml_input_follow_the_chunk_before_them(monkeypatch):
    plan, seen = front_end_spy(monkeypatch)
    p = plan(PAUSES)
    assert [(c.text, c.pause_ms) for c in p.chunks] == [("你好", 1000), ("這是停頓一秒鐘後的語音。", 500), ("這是停頓半秒鐘後的語音。", 0)]
    assert p.lead_ms == 0
    assert seen["prepare"] == [True, True, True] and seen["tokens"] == [True, True, True]  # the markup itself never reaches the text front end


def test_a_pause_first_is_silence_before_the_speech_and_a_pause_after_marks_only_joins_the_one_before(monkeypatch):
    plan, _ = front_end_spy(monkeypatch)
    p = plan('<speak><break time="2s"/>好<break time="1s"/>。<break time="1s"/>好<break time="500ms"/></speak>')
    assert p.lead_ms == 2000 and [(c.text, c.pause_ms) for c in p.chunks] == [("好", 2000), ("好", 500)]
    p = plan('<speak><break time="2s"/>。<break time="1s"/>好</speak>')  # marks only between two pauses at the start: both are lead silence
    assert p.lead_ms == 3000 and [(c.text, c.pause_ms) for c in p.chunks] == [("好", 0)]


def test_ssml_with_nothing_to_say_is_refused(monkeypatch):
    plan, _ = front_end_spy(monkeypatch)
    for markup in ("<speak/>", '<speak><break time="1s"/></speak>', "<speak>。</speak>"):
        with pytest.raises(ValueError, match="nothing to read"):
            plan(markup)


def test_input_type_decides_whether_markup_is_ssml(monkeypatch):
    import api.service as service

    text_seen = []
    plan, seen = front_end_spy(monkeypatch)
    inner = service.prepare_text
    monkeypatch.setattr(service, "prepare_text", lambda text, lang, segmentation, normalize, jyutping=False: text_seen.append((text, jyutping)) or inner(text, lang, segmentation, normalize, jyutping))
    plan("<speak>你好</speak>")  # auto: a <speak> root is SSML
    plan("<p>你好</p>", "ssml")  # <p> alone is not told from text by auto, ssml says so
    assert text_seen == [("你好", True), ("你好", True)]
    text_seen.clear()
    plan("<p>你好</p>")
    plan("<speak>你好</speak>", "text")  # text: never SSML
    assert text_seen == [("<p>你好</p>", True), ("<speak>你好</speak>", False)]


def test_bad_ssml_is_a_value_error_like_any_other_bad_input(monkeypatch):
    plan, _ = front_end_spy(monkeypatch)
    for markup, message in [("<speak>好", "malformed"), ("<speak><emphasis>好</emphasis></speak>", "emphasis"), ('<phoneme alphabet="pinyin" ph="ni3">你</phoneme>', "pinyin")]:
        with pytest.raises(ValueError, match=message):
            plan(markup)


def test_the_break_limits_are_the_servers(monkeypatch):
    plan, _ = front_end_spy(monkeypatch, max_break_seconds=2, max_total_break_seconds=3)
    with pytest.raises(ValueError, match="longer than 2 s"):
        plan('好<break time="3s"/>好')
    with pytest.raises(ValueError, match="total"):
        plan('好<break time="2s"/>好<break time="2s"/>好')
    assert [c.pause_ms for c in plan('好<break time="2s"/>好<break time="1s"/>好').chunks] == [2000, 1000, 0]


def test_a_phoneme_goes_to_the_front_end_as_typed_jyutping(monkeypatch):
    plan, seen = front_end_spy(monkeypatch)
    p = plan('<speak>你好，<phoneme alphabet="jyutping" ph="zyu3 ji3">注意</phoneme>安全。</speak>', "ssml")
    assert [c.text for c in p.chunks] == ["你好， zyu3 ji3 安全。"] and seen["prepare"] == [True]


def test_prosody_rate_gives_its_chunks_their_own_length_scale(monkeypatch):
    plan, _ = front_end_spy(monkeypatch)  # the settings of the spy: length scale 1.0
    p = plan('<speak>正常。<prosody rate="slow">慢啲。</prosody><prosody rate="x-fast">快啲。</prosody></speak>')
    assert [c.text for c in p.chunks] == ["正常。", "慢啲。", "快啲。"]
    assert [c.length_scale for c in p.chunks] == [None, pytest.approx(1 / 0.75), pytest.approx(1 / 1.5)]
    assert [c.volume_db for c in plan('<speak>好<prosody volume="-6dB">細聲</prosody></speak>').chunks] == [0.0, -6.0]


def test_the_rate_of_the_markup_adds_to_the_speed_of_the_request(monkeypatch):
    base = make_service().cfg.length_scale
    plan = planned(monkeypatch, input='<prosody rate="x-fast">快</prosody>。慢。', speed=2.0)
    assert plan.length_scale == pytest.approx(base / 2.0)
    assert plan.chunks[0].length_scale == pytest.approx(base / 2.0 / 1.5) and plan.chunks[1].length_scale is None
    with pytest.raises(ValueError, match="speed"):  # 4 x 1.5 = 6: more than the 4 a request can ask for
        planned(monkeypatch, input='<prosody rate="x-fast">快</prosody>', speed=4.0)
    with pytest.raises(ValueError, match="speed"):  # 0.4 x 0.5 = 0.2: under the 0.25 a request can ask for
        planned(monkeypatch, input='<prosody rate="x-slow">慢</prosody>', speed=0.4)
    assert planned(monkeypatch, input='<prosody rate="x-slow">慢</prosody>', speed=0.5).chunks[0].length_scale == pytest.approx(base / 0.25)  # exactly 0.25 is allowed


def test_a_chunk_is_synthesised_with_the_length_scale_of_its_own_prosody(monkeypatch):
    import api.service as service

    seen = []
    svc = make_service()
    svc.acoustic = svc.decoder = svc.hift = None
    svc.device = torch.device("cpu")
    monkeypatch.setattr(service, "synthesise_wave", lambda *args, seed, **kw: (seen.append((seed, kw["length_scale"])) or sine(0.3), {"frames": 1, "t_acoustic": 0.0, "t_vocoder": 0.0}))
    plan = plan_of(3, None)
    plan.length_scale, plan.chunks[1].length_scale = 1.1, 1.5
    for i in range(3):
        svc._synthesise(plan, i)
    assert seen == [(0, 1.1), (1, 1.5), (2, 1.1)]  # the seeds still count chunks of speech, so a pause does not change any chunk's voice


def test_prosody_volume_is_applied_after_the_levelling_and_never_clips(monkeypatch):
    svc = leveled_service(monkeypatch, {0: sine(0.5), 1: sine(0.5), 2: sine(1.2)})
    plan = plan_of(3, -20.0)
    plan.chunks[1].volume_db, plan.chunks[2].volume_db = -6.0, 12.0
    plain, soft, loud = (svc._synthesise(plan, i) for i in range(3))
    assert dbfs(speech_rms(plain)) == pytest.approx(-20.0, abs=0.1)
    assert float(soft.abs().max()) == pytest.approx(float(plain.abs().max()) * 10 ** (-6 / 20), rel=1e-4)
    assert float(loud.abs().max()) == pytest.approx(0.99, abs=1e-6)  # +12 dB on the loudest chunk is lowered to the ceiling, not flattened
    first_loud = leveled_service(monkeypatch, {0: sine(0.5)})
    plan = plan_of(1, -20.0)
    plan.chunks[0].volume_db = -6.0
    assert dbfs(speech_rms(first_loud._synthesise(plan, 0))) == pytest.approx(-26.0, abs=0.1)  # the level is taken before the volume, so the first chunk's volume is not undone
    unlevelled = leveled_service(monkeypatch, {0: sine(0.3)})
    plan = plan_of(1, None)
    plan.chunks[0].volume_db = 6.0
    assert float(unlevelled._synthesise(plan, 0).abs().max()) == pytest.approx(0.3 * 10 ** (6 / 20), rel=1e-4)


def test_pauses_are_silence_in_the_whole_response_and_in_the_stream(monkeypatch):
    svc = make_service()
    calls = []
    svc._synthesise = lambda plan, i: calls.append(i) or torch.full((1, 240), 0.25)
    plan = plan_of(2, None)
    plan.lead_ms, plan.chunks[0].pause_ms, plan.chunks[1].pause_ms = 100, 1000, 500
    speech = tensor_to_pcm16_bytes(torch.full((1, 240), 0.25))
    whole = silence(100) + speech + silence(1000) + speech + silence(500)
    pcm, wav = SimpleNamespace(output_format="pcm"), SimpleNamespace(output_format="wav")
    assert svc.generate_speech_bytes(pcm, plan) == whole
    assert svc.generate_speech_bytes(wav, plan) == wav_bytes_from_pcm(whole) and calls == [0, 1, 0, 1]
    assert list(svc.stream_speech_bytes(pcm, plan)) == [silence(100), speech, silence(1000), speech, silence(500)]
    assert list(svc.stream_speech_bytes(wav, plan))[0] == wav_header(None)


def test_to_jyutping_reads_the_speech_of_ssml_and_leaves_pauses_and_rates_out(monkeypatch):
    import api.service as service
    from api.models import JyutpingRequest

    calls = []
    monkeypatch.setattr(service, "prepare_text", lambda text, lang, segmentation, normalize, jyutping=False: calls.append((text, normalize, jyutping)) or text)
    monkeypatch.setattr(service, "text_readings", lambda prepared: [])
    svc = make_service()
    out = svc.to_jyutping(JyutpingRequest(input=PAUSES))
    assert calls == [("你好 這是停頓一秒鐘後的語音。 這是停頓半秒鐘後的語音。", svc.cfg.text_normalize, True)]
    assert out["input"] == PAUSES and out["normalized_text"] == calls[0][0]
    with pytest.raises(ValueError, match="malformed"):
        svc.to_jyutping(JyutpingRequest(input="<speak>好"))


def test_ssml_input_type_reaches_the_service(client):
    assert client.post("/v1/audio/speech", json={**BODY, "input": PAUSES, "input_type": "ssml"}, headers=AUTH).status_code == 200
    assert client.fake.requests[-1].input_type == "ssml" and client.fake.requests[-1].input == PAUSES


# ---- event tags (<laugh> <throat>): the text is cut at the tag, the sound is put into the chunk's features --------------------------------------------------------------------


def test_event_tags_become_events_of_the_neighbouring_chunk(monkeypatch):
    plan, seen = front_end_spy(monkeypatch)
    plan.svc.events = SimpleNamespace(tags=["laugh", "throat"])
    p = plan("你好，<laugh> 我係阿明。<throat>")
    assert [(c.text.strip(), c.events_before, c.events_after) for c in p.chunks] == [("你好，", [], ["laugh"]), ("我係阿明。", [], ["throat"])]
    assert seen["prepare"] == [True, True] and all("<" not in c.text for c in p.chunks)  # the tag never reaches the text front end
    p = plan("<laugh> 你好 <laugh><throat>")  # a tag before any speech goes ahead of the first chunk; several tags keep their order
    assert [(c.text.strip(), c.events_before, c.events_after) for c in p.chunks] == [("你好", ["laugh"], ["laugh", "throat"])]
    assert [(c.events_before, c.events_after) for c in plan("你好。我係阿明。").chunks] == [([], [])]  # no tag: nothing changes


def test_event_tags_without_a_library_or_a_sound_or_speech_are_refused(monkeypatch):
    plan, _ = front_end_spy(monkeypatch)
    with pytest.raises(ValueError, match="<laugh> is not available.*none"):
        plan("你好 <laugh>")  # this server has no event sounds
    plan.svc.events = SimpleNamespace(tags=["laugh"])
    with pytest.raises(ValueError, match="<cough> is not available.*<laugh>"):
        plan("你好 <cough>")
    with pytest.raises(ValueError, match="needs speech"):
        plan("<laugh>")
    assert [c.text.strip() for c in plan("a < b").chunks] == ["a < b"]  # only the five tags are special


# ---- the fast (distilled few-step) decoder option ---------------------------------------------------------------------------------------------------------


def test_the_default_decoder_is_the_cfm_one_and_nothing_changes_for_old_requests(monkeypatch):
    plan = planned(monkeypatch)
    assert plan.decoder == "cfm" and plan.flow_steps == 10
    plan = planned(monkeypatch, fast=True, flow_steps=5)
    assert plan.decoder == "cfm" and plan.flow_steps == 5  # a server that has the student still serves a plain request with the teacher


def test_decoder_fast_takes_one_or_two_steps_and_defaults_to_the_servers_setting(monkeypatch):
    plan = planned(monkeypatch, fast=True, decoder="fast")
    assert plan.decoder == "fast" and plan.flow_steps == 2  # FAST_FLOW_STEPS: 2 steps, the measured margin (1 step: DNSMOS -0.036 with a CI that excludes 0; 2 steps -0.013)
    assert planned(monkeypatch, fast=True, decoder="fast", flow_steps=1).flow_steps == 1
    assert planned(monkeypatch, cfg={"fast_flow_steps": 1}, fast=True, decoder="fast").flow_steps == 1
    for steps in (3, 10):
        with pytest.raises(ValueError, match="1 or 2"):
            planned(monkeypatch, fast=True, decoder="fast", flow_steps=steps)


def test_decoder_fast_without_the_student_weights_is_refused_and_says_why(monkeypatch):
    with pytest.raises(ValueError, match="FLOW_STUDENT"):
        planned(monkeypatch, decoder="fast")


def test_the_server_default_decoder_can_be_the_fast_one_and_a_request_can_go_back(monkeypatch):
    plan = planned(monkeypatch, cfg={"decoder": "fast"}, fast=True)
    assert plan.decoder == "fast" and plan.flow_steps == 2
    plan = planned(monkeypatch, cfg={"decoder": "fast"}, fast=True, decoder="cfm")
    assert plan.decoder == "cfm" and plan.flow_steps == 10  # back to the teacher with the teacher's step count, not the fast one's


def test_the_decoder_and_fast_steps_settings_are_checked():
    assert APIConfig(decoder="cfm").decoder == "cfm" and APIConfig(decoder="fast").decoder == "fast" and APIConfig().fast_flow_steps == 2
    with pytest.raises(ValueError, match="DECODER"):
        APIConfig(decoder="turbo")
    for steps in (0, 3):
        with pytest.raises(ValueError, match="FAST_FLOW_STEPS"):
            APIConfig(fast_flow_steps=steps)


def test_the_request_field_is_cfm_or_fast_and_reaches_the_service(client):
    assert SpeechRequest(input="x").decoder is None  # the server's default applies
    assert client.post("/v1/audio/speech", json={**BODY, "decoder": "fast"}, headers=AUTH).status_code == 200
    assert client.fake.requests[-1].decoder == "fast"
    assert client.post("/v1/audio/speech", json={**BODY, "decoder": "turbo"}, headers=AUTH).status_code == 422


def test_a_fast_plan_is_synthesised_with_the_student_and_a_cfm_plan_with_the_teacher(monkeypatch):
    import api.service as service

    seen = []
    svc = make_service()
    svc.acoustic = svc.hift = None
    svc.decoder, svc.fast_decoder = "teacher", "student"
    svc.device = torch.device("cpu")
    monkeypatch.setattr(service, "synthesise_wave", lambda acoustic, decoder, *args, seed, n_timesteps, **kwargs: (seen.append((decoder, n_timesteps)) or sine(0.1), {"frames": 1, "t_acoustic": 0.0, "t_vocoder": 0.0}))
    fast = plan_of(1, None)
    fast.decoder, fast.flow_steps = "fast", 1
    svc._synthesise(fast, 0)
    svc._synthesise(plan_of(1, None), 0)
    assert seen == [("student", 1), ("teacher", 10)]
