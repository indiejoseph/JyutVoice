"""The models are imported on first use (PEP 562), so that `import jyutvoice.models.prosody_cfm` does not pull in `lightning` through the training modules: the API image has no `lightning`."""
import importlib

_EXPORTS = {
    "TextEncoder": "jyutvoice.models.text_encoder",
    "JyutVoiceTTS": "jyutvoice.models.jyutvoice_tts",
    "DurationPredictor": "jyutvoice.models.duration_predictor",
    "FlowDurationPredictor": "jyutvoice.models.flow_duration_predictor",
    "ProsodyCFM": "jyutvoice.models.prosody_cfm",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
