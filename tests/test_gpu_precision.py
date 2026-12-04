"""Device and precision of the API's flow decoder and vocoder: the settings are validated, CUDA is refused where there is none, autocast wraps only what was asked for, the
x-vector stays on the CPU (the ONNX acoustic model takes numpy) while the decoder's conditioning goes to the decoder's device, and what the service levels and sends is
always a float32 CPU tensor. No weights and no GPU are needed (the `meta` device stands in for one)."""
import os
import sys
import threading
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

pytest.importorskip("fastapi")
pytest.importorskip("hyperpyyaml")
pytest.importorskip("torchaudio")

import api.service as service
from api.config import APIConfig
from api.service import Chunk, SpeechPlan, TTSService
from jyutvoice.utils.onnx_infer import synthesise_wave


def bare_service(**cfg):
    svc = TTSService.__new__(TTSService)  # no models
    svc.cfg = APIConfig(**cfg)
    svc._cache = OrderedDict()
    svc._cache_lock = threading.Lock()
    svc._lock = threading.Lock()
    svc.acoustic = svc.decoder = svc.hift = svc.fast_decoder = svc.contour_decoder = svc.contour_head = None
    svc.device = torch.device("cpu")
    return svc


# ---- configuration ----------------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["precision", "vocoder_precision"])
def test_a_precision_must_be_one_that_exists(field):
    with pytest.raises(ValueError, match="fp32, bf16 or fp16"):
        APIConfig(**{field: "int8"})
    assert getattr(APIConfig(**{field: "bf16"}), field) == "bf16"


def test_the_defaults_are_the_cpu_in_float32():
    cfg = APIConfig()
    assert (cfg.device, cfg.precision, cfg.vocoder_precision) == ("cpu", "fp32", "fp32")


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:0", "cuda:7"])
def test_devices_that_torch_knows_are_accepted(device):
    assert APIConfig(device=device).device == device


@pytest.mark.parametrize("device", ["gpu", "cuda:", "cuda:x", "mps", ""])
def test_other_device_names_are_refused(device):
    with pytest.raises(ValueError, match="DEVICE"):
        APIConfig(device=device)


def test_cuda_is_refused_where_there_is_none(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        TTSService(APIConfig(device="cuda"))  # before any weight is read


# ---- the speaker -------------------------------------------------------------------------------------------------------------------------------------------


def test_the_xvector_stays_on_the_cpu_and_the_conditioning_goes_to_the_device(monkeypatch):
    monkeypatch.setattr(service, "decode_audio", lambda payload: (torch.zeros(1, 16000), 16000))
    monkeypatch.setattr(service, "to_16k_mono", lambda waveform, sr: waveform)
    monkeypatch.setattr(service, "extract_spk_embedding", lambda model, speech: torch.ones(1, 192))
    svc = bare_service()
    svc.spk_model = None
    svc.device = torch.device("meta")
    svc.spk_affine = torch.nn.Linear(192, 80, device="meta")
    spk_embed, c = svc._speaker(b"clip")
    assert spk_embed.device.type == "cpu" and spk_embed.shape == (1, 192)
    assert c.device.type == "meta" and c.shape == (1, 80)


def test_health_reports_device_and_precision():
    svc = bare_service(precision="bf16")
    svc.acoustic = SimpleNamespace(dp_kind="flow", has_prosody=True)
    info = svc.info()
    assert info["device"] == "cpu" and info["precision"] == "bf16" and info["vocoder_precision"] == "fp32"


# ---- autocast ----------------------------------------------------------------------------------------------------------------------------------------------


def fakes(log, wav_dtype=torch.float32):
    """acoustic model, flow decoder and vocoder that note whether (and in which dtype) CPU autocast was on when they were called."""

    def probe(name):
        on = torch.is_autocast_enabled("cpu")
        log[name] = torch.get_autocast_dtype("cpu") if on else None

    acoustic = lambda *args, **kwargs: SimpleNamespace(mu_y=np.zeros((1, 80, 5), dtype=np.float32), counts=np.array([2, 2, 1]))  # noqa: E731

    def decoder(mu, mask, spks, cond, n_timesteps, temperature, streaming):
        probe("decoder")
        return torch.zeros(1, 80, 5), None

    def inference(mel):
        probe("vocoder")
        return torch.zeros(1, 2400, dtype=wav_dtype), None

    tokens = {k: np.zeros((1, 3), dtype=np.int64) for k in ("x", "lang", "tone", "word_pos", "syllable_pos")}
    return acoustic, decoder, SimpleNamespace(inference=inference), tokens


def run(log, **kwargs):
    acoustic, decoder, hift, tokens = fakes(log, kwargs.pop("wav_dtype", torch.float32))
    return synthesise_wave(acoustic, decoder, hift, torch.zeros(1, 192), torch.zeros(1, 80), tokens, device=torch.device("cpu"), seed=0, **kwargs)


def test_no_autocast_unless_asked():
    log = {}
    run(log)
    assert log == {"decoder": None, "vocoder": None}


def test_the_decoder_alone_runs_in_the_lower_precision():
    log = {}
    run(log, decoder_dtype=torch.bfloat16)
    assert log == {"decoder": torch.bfloat16, "vocoder": None}


def test_the_vocoder_alone_runs_in_the_lower_precision():
    log = {}
    run(log, vocoder_dtype=torch.bfloat16)
    assert log == {"decoder": None, "vocoder": torch.bfloat16}


def test_the_waveform_comes_back_as_float32_whatever_the_vocoder_gave():
    wav, info = run({}, vocoder_dtype=torch.bfloat16, wav_dtype=torch.bfloat16)
    assert wav.dtype == torch.float32 and wav.shape == (1, 2400)
    assert info["frames"] == 5 and {"t_acoustic", "t_decoder", "t_vocoder"} <= set(info)
    assert info["t_vocoder"] >= info["t_decoder"] >= 0  # t_vocoder is decoder + vocoder, as before


# ---- the service passes the settings on, and sends a CPU float32 waveform ---------------------------------------------------------------------------------


def plan_of():
    return SpeechPlan(
        chunks=[Chunk("x", {"x": np.zeros((1, 3), dtype=np.int64)})], spk_embed=torch.zeros(1, 192), c=torch.zeros(1, 80), seed=0, flow_steps=10, length_scale=1.0,
        dp_temperature=0.3, dp_pause_temperature=1.0, prosody_temperature=0.5, use_prosody=True, level_dbfs=None,
    )  # fmt: skip


@pytest.mark.parametrize(
    "cfg, decoder_dtype, vocoder_dtype",
    [({}, None, None), ({"precision": "bf16"}, torch.bfloat16, None), ({"precision": "fp16", "vocoder_precision": "bf16"}, torch.float16, torch.bfloat16)],
)
def test_the_service_hands_its_precision_to_the_synthesis(monkeypatch, cfg, decoder_dtype, vocoder_dtype):
    seen = {}

    def fake(*args, **kwargs):
        seen.update(kwargs)
        return torch.full((1, 2400), 0.25, dtype=torch.bfloat16), {"frames": 1, "t_acoustic": 0.0, "t_vocoder": 0.0}

    monkeypatch.setattr(service, "synthesise_wave", fake)
    wav = bare_service(**cfg)._synthesise(plan_of(), 0)
    assert seen["decoder_dtype"] is decoder_dtype and seen["vocoder_dtype"] is vocoder_dtype
    assert wav.dtype == torch.float32 and wav.device.type == "cpu"
