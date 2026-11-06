"""The text front end must never run in two threads at once. The endpoints hand the blocking work to a thread pool, and only the synthesis was behind a lock; the front end
(`prepare_text`: WeTextProcessing, the pydips word segmenter, g2p) ran unlocked, and pydips's native `bert_cut_batch_c` segfaults (exit 139, the whole server gone) when two
threads segment together: four concurrent speech requests, or /v1/text/jyutping next to /v1/audio/speech as the playground sends them, killed the container.
The stubs below record how many callers are inside at once."""
import os
import sys
import threading
import time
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
from api.models import JyutpingRequest
from api.service import TTSService


class Probe:
    """Stands in for a front-end function: sleeps a little and notes the most callers it ever had inside at once."""

    def __init__(self, result):
        self.result = result
        self.inside = 0
        self.max_inside = 0
        self._lock = threading.Lock()

    def __call__(self, *args, **kwargs):
        with self._lock:
            self.inside += 1
            self.max_inside = max(self.max_inside, self.inside)
        time.sleep(0.01)
        with self._lock:
            self.inside -= 1
        return self.result


@pytest.fixture
def front_end(monkeypatch):
    prepare, readings = Probe("你好"), Probe([])
    monkeypatch.setattr(service, "prepare_text", prepare)
    monkeypatch.setattr(service, "text_readings", readings)
    monkeypatch.setattr(service, "jyutping_string", lambda tokens: "")
    monkeypatch.setattr(service, "text_tokens", lambda text, lang, add_blank, jyutping=False: {"x": np.zeros((1, 3), dtype=np.int64)})
    svc = TTSService.__new__(TTSService)  # no models
    svc.cfg = APIConfig()
    svc._cache, svc._cache_lock, svc._lock = OrderedDict(), threading.Lock(), threading.Lock()
    svc.acoustic = SimpleNamespace(add_blank=True, max_tokens=100)
    return svc, prepare, readings


def run_threads(jobs):
    errors = []

    def guarded(job):
        try:
            job()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=guarded, args=(job,)) for job in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


SETTINGS = {"flow_steps": 10, "length_scale": 1.0, "dp_temperature": 0.3, "dp_pause_temperature": 1.0, "prosody_temperature": 0.5, "use_prosody": True, "seed": 0}


def plan(svc):
    return svc._plan_text("你好", torch.zeros(1, 192), torch.zeros(1, 80), SETTINGS, normalize=True)


def test_speech_requests_do_not_share_the_front_end(front_end):
    svc, prepare, _ = front_end
    run_threads([lambda: plan(svc)] * 8)
    assert prepare.max_inside == 1


def test_jyutping_requests_do_not_share_the_front_end(front_end):
    svc, prepare, readings = front_end
    run_threads([lambda: svc.to_jyutping(JyutpingRequest(input="你好"))] * 8)
    assert prepare.max_inside == 1 and readings.max_inside == 1


def test_a_jyutping_request_and_a_speech_request_do_not_overlap(front_end):
    """The playground asks for both at once."""
    svc, prepare, _ = front_end
    run_threads([lambda: plan(svc), lambda: svc.to_jyutping(JyutpingRequest(input="你好"))] * 4)
    assert prepare.max_inside == 1


def test_a_failing_front_end_releases_the_lock(front_end, monkeypatch):
    svc, prepare, _ = front_end
    monkeypatch.setattr(service, "prepare_text", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    for _ in range(2):  # the second call would hang if the first had kept the lock
        with pytest.raises(RuntimeError, match="boom"):
            plan(svc)
    with pytest.raises(RuntimeError, match="boom"):
        svc.to_jyutping(JyutpingRequest(input="你好"))
