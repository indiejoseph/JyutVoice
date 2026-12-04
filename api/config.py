"""API configuration, from environment variables (docker/docker-compose.yml sets them)."""
import os
import re
from dataclasses import dataclass
from typing import Optional

PRECISIONS = ("fp32", "bf16", "fp16")
DECODERS = ("cfm", "fast", "contour")  # the 10-step CFM flow decoder, the distilled few-step one, or the experimental contour-following few-step one
FAST_STEPS = (1, 2)  # the step counts the fast decoder was evaluated at


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_csv(name: str) -> tuple:
    value = os.getenv(name, "")
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass
class APIConfig:
    # Model files: the graphs and manifest.json written by scripts/export_onnx.py, and the pretrained flow decoder, HiFT vocoder and CAMPPlus
    onnx_dir: str = os.getenv("ONNX_DIR", "onnx_models")
    events_dir: str = os.getenv("EVENTS_DIR", "")  # real event sounds for the text tags <laugh> <throat> (jyutvoice/utils/event_library.py); empty: <onnx_dir>/events if it exists
    pretrained_dir: str = os.getenv("PRETRAINED_DIR", "pretrained_models")
    decoder_config: str = os.getenv("DECODER_CONFIG", "configs/onnx_infer.yaml")
    # The fast decoder (docs/intmeanflow-decoder-plan.md, S1): the flow estimator distilled to 1-2 steps, about 3x faster end to end on a CPU than the 10-step CFM decoder (the vocoder is
    # then most of the time). FLOW_STUDENT = its weights (`student_estimator.pt` of scripts/train_s1.py); empty = <PRETRAINED_DIR>/flow_student.pt if that file exists, else the option is
    # not offered (decoder=fast is refused). It costs one more copy of the estimator in memory (about 300 MB). DECODER = which decoder a request without `decoder` uses.
    flow_student: str = os.getenv("FLOW_STUDENT", "")
    decoder: str = os.getenv("DECODER", "cfm")
    # The contour decoder (request field `decoder: contour`, experimental, docs/intmeanflow-decoder-plan.md sections 7-9): a contour head samples relative F0 / voiced / energy channels from the text and a
    # contour-following 1-2 step student renders the mel from them. CONTOUR_HEAD = the ProsodyCFM checkpoint with the head (empty: <PRETRAINED_DIR>/contour_head.pt), CONTOUR_STUDENT = the directory with
    # student_estimator.pt and contour_proj.pt (empty: <PRETRAINED_DIR>/contour_student). Both must exist, or the option is not offered; one more estimator copy in memory (about 300 MB).
    contour_head: str = os.getenv("CONTOUR_HEAD", "")
    contour_student: str = os.getenv("CONTOUR_STUDENT", "")

    # Where the flow decoder and the vocoder (PyTorch) run: "cpu", "cuda" or "cuda:N" (the GPU image, docker/docker-compose.gpu.yml; the small ONNX acoustic model stays on the CPU).
    # PRECISION: "fp32", or "bf16" / "fp16" to run the flow decoder under torch.autocast (weights stay fp32, the Euler state stays fp32); VOCODER_PRECISION does the same for HiFT.
    # Only a GPU gains from them: a CPU without bf16/fp16 hardware is 4-6x slower.
    device: str = os.getenv("DEVICE", "cpu")
    precision: str = os.getenv("PRECISION", "fp32")
    vocoder_precision: str = os.getenv("VOCODER_PRECISION", "fp32")
    # On a GPU the CFM flow decoder runs compiled as CUDA graphs over padded length buckets (jyutvoice/utils/compiled_decoder.py: 2.4-6.7x faster on an RTX 3090 in bf16, every bucket
    # compiled at start). COMPILE_DECODER=false runs it eagerly as before; ignored on the CPU. COMPILE_BUCKETS: comma-separated mel frame counts (50 per second).
    compile_decoder: bool = _env_bool("COMPILE_DECODER", True)
    compile_buckets: str = os.getenv("COMPILE_BUCKETS", "")

    # CPU threads: on the CPU the flow decoder and the vocoder (PyTorch) take almost all of the time; 0 leaves PyTorch's default (all cores)
    torch_threads: int = int(os.getenv("TORCH_NUM_THREADS", "0"))
    onnx_threads: int = int(os.getenv("ONNX_NUM_THREADS", "2"))

    # API security (same names as the SoulX-Podcast API)
    api_key: str = (os.getenv("API_KEY") or "").strip()
    require_api_key: bool = _env_bool("REQUIRE_API_KEY", True)
    cors_allowed_origins: tuple = _env_csv("CORS_ALLOWED_ORIGINS")
    cors_allow_credentials: bool = _env_bool("CORS_ALLOW_CREDENTIALS", False)

    # Reference audio: base64 (raw or a data: URI) in the request; file:// only under PROMPT_AUDIO_ROOT (unset: not accepted)
    prompt_audio_root: Optional[str] = os.getenv("PROMPT_AUDIO_ROOT") or None
    prompt_cache_size: int = int(os.getenv("PROMPT_CACHE_SIZE", "64"))
    # File backing of the voice cache: reference clips are stored by content hash, so a
    # prompt_cache_id survives process restarts (a miss is still a 404: resend prompt_audio).
    # Container-local /tmp is lost on recreate: mount a volume here to keep it.
    prompt_cache_dir: str = os.getenv("PROMPT_CACHE_DIR", "") or "/tmp/jyutvoice-prompts"
    max_prompt_bytes: int = int(os.getenv("MAX_PROMPT_BYTES", str(20 * 1024 * 1024)))
    prompt_min_seconds: float = float(os.getenv("PROMPT_MIN_SECONDS", "0.5"))
    prompt_max_seconds: float = float(os.getenv("PROMPT_MAX_SECONDS", "30"))
    max_request_bytes: int = int(os.getenv("MAX_REQUEST_BYTES", str(40 * 1024 * 1024)))

    # Text
    max_input_chars: int = int(os.getenv("MAX_INPUT_CHARS", "5000"))
    max_chunk_chars: int = int(os.getenv("MAX_CHUNK_CHARS", "100"))  # sentences are packed into chunks of at most this many characters, one synthesis each
    text_normalize: bool = _env_bool("TEXT_NORMALIZE", True)
    # SSML <break>: silence needs no synthesis, but it is memory and bandwidth. The longest single break, and all the breaks of one request together.
    max_break_seconds: float = float(os.getenv("MAX_BREAK_SECONDS", "10"))
    max_total_break_seconds: float = float(os.getenv("MAX_TOTAL_BREAK_SECONDS", "60"))

    # Loudness: without a decoder prompt the vocoder's level swings 12 dB with the voice (speech RMS -9.8 ... -21.7 dBFS) and clips for some; the speech of each request is
    # levelled to this (the prompted demo renders sit at about -20.5), by one gain per request so that streamed chunks do not step
    normalize_loudness: bool = _env_bool("NORMALIZE_LOUDNESS", True)
    output_level_dbfs: float = float(os.getenv("OUTPUT_LEVEL_DBFS", "-20"))

    # The pad frames before the first and after the last sound are a voice-dependent noise floor (a breath at the end of a chunk for the default female voice): silenced
    # unless this is false (jyutvoice/utils/edge_trim.py)
    trim_edges: bool = _env_bool("TRIM_EDGES", True)

    # Synthesis defaults (a request can override flow_steps, speed, seed, prosody, normalize_text, normalize_loudness, trim_edges, dp_temperature, prosody_temperature)
    flow_steps: int = int(os.getenv("FLOW_STEPS", "10"))  # flow decoder steps: on a CPU the cost is linear in it (5 took 0.6 of the time of 10)
    fast_flow_steps: int = int(os.getenv("FAST_FLOW_STEPS", "2"))  # steps of the fast decoder, 1 or 2 (1: DNSMOS -0.036 against the CFM decoder, CI [-0.051, -0.020]; 2: -0.013, CI contains 0; +0.08 s)
    length_scale: float = float(os.getenv("LENGTH_SCALE", "1.1"))  # 1.0 renders the English-capable model about 10% faster than the teacher (median length ratio 0.90), 1.1 matches it (0.99)
    dp_temperature: float = float(os.getenv("DP_TEMPERATURE", "0.3"))
    dp_pause_temperature: float = float(os.getenv("DP_PAUSE_TEMPERATURE", "1.0"))
    prosody_temperature: float = float(os.getenv("PROSODY_TEMPERATURE", "0.5"))
    prosody_strength: float = float(os.getenv("PROSODY_STRENGTH", "0.75"))
    min_e_nucleus: int = int(os.getenv("MIN_E_NUCLEUS", "0"))  # 0 = off; 3 or 4: floor (frames) for the nucleus of e before ng / k, see jyutvoice.utils.onnx_synth.e_nucleus_indices
    max_pause_frames: int = int(os.getenv("MAX_PAUSE_FRAMES", "0"))  # 0 = off; cap (frames) on punctuation pause tokens
    max_edge_frames: int = int(os.getenv("MAX_EDGE_FRAMES", "0"))  # 0 = off; cap (frames) on leading/trailing pad tokens
    warmup: bool = _env_bool("WARMUP", True)

    # Service
    host: str = os.getenv("API_HOST", "0.0.0.0")
    port: int = int(os.getenv("API_PORT", "8000"))

    def __post_init__(self):
        if "*" in self.cors_allowed_origins and self.cors_allow_credentials:
            raise ValueError("CORS_ALLOW_CREDENTIALS=true cannot be used with CORS_ALLOWED_ORIGINS=*")
        if not re.fullmatch(r"cpu|cuda(:\d+)?", self.device):
            raise ValueError(f"DEVICE must be cpu, cuda or cuda:N, not {self.device!r}")
        if self.decoder not in DECODERS:
            raise ValueError(f"DECODER must be cfm, fast or contour, not {self.decoder!r}")
        if self.fast_flow_steps not in FAST_STEPS:
            raise ValueError(f"FAST_FLOW_STEPS must be 1 or 2, not {self.fast_flow_steps!r}")
        for name in ("precision", "vocoder_precision"):
            if getattr(self, name) not in PRECISIONS:
                raise ValueError(f"{name.upper()} must be fp32, bf16 or fp16, not {getattr(self, name)!r}")

    def validate_runtime_security(self):
        """Called at server start (not on import, so tests and scripts need no API_KEY)."""
        if not self.require_api_key:
            return
        if not self.api_key:
            raise RuntimeError("API_KEY is required when REQUIRE_API_KEY=true")
        weak = self.api_key.lower()
        if weak in {"changeme", "change-me", "dev", "test"} or weak.startswith("change-me") or weak.endswith("-dev-key"):
            raise RuntimeError("API_KEY must be changed from the development placeholder")


config = APIConfig()
