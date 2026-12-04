"""Pydantic models of the API. `/v1/audio/speech` takes the request shape of the SoulX-Podcast API (itself the OpenAI `/v1/audio/speech` convention): JSON in, audio
bytes out, the reference clip as base64. Fields of that API that make no sense for this model (temperature, top_k, top_p, repetition_penalty, pronunciation_fix, ...)
are accepted and ignored."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class SpeechRequest(BaseModel):
    """`/v1/audio/speech` request body."""

    model: str = Field(default="jyutvoice", description="Model name. Accepted for API compatibility.")
    input: str = Field(..., min_length=1, description=(
        "Text to synthesize: Cantonese, with English words or phrases inside it (code-mixing). Numbers, dates and money are read out (text normalisation). Long text is cut at "
        "sentence ends and synthesised in chunks of at most MAX_CHUNK_CHARS characters, which `stream=true` returns as they are ready. "
        "SSML is read too (`<speak>` root optional): `<break time=\"1s\"/>` pauses, `<prosody rate=\"slow\" volume=\"-3dB\">`, `<phoneme alphabet=\"jyutping\" ph=\"zyu3 ji3\">注意</phoneme>`, "
        "`<sub alias=\"..\">`, `<say-as interpret-as=\"digits|telephone|cardinal\">`, `<p>`, `<s>`; any other tag or attribute is a 400 that names it."
    ))
    input_type: Literal["auto", "text", "jyutping", "ssml"] = Field(default="auto", description=(
        "How to read `input`. auto (default): Cantonese text, English words, and Jyutping syllables typed in it (`nei5 hou2`: a lower-case syllable with its tone digit 1-6, standing "
        "alone) are read as written, in any mix; input holding SSML elements (`<speak>`, `<break>`, `<phoneme>`, `<prosody>`, `<say-as>`, `<sub>`) is read as SSML, its text as in auto. "
        "text: never look for syllables or SSML (an English token such as `no1` stays English). jyutping: the input must be syllables and marks "
        "only; any other word is a 400 that names it. ssml: the input is SSML even if it has none of those elements (a bare `<p>..</p>`). Text between syllables is normalised and "
        "segmented as usual, run by run; syllables are not."
    ))
    prompt_audio: Optional[str] = Field(default=None, description=(
        "Reference clip of the voice to speak with: raw base64 audio bytes or a data:audio/*;base64 URI (wav, flac, ogg, mp3, ...; at least 0.5 s, only the first "
        "30 s are used). A file:// URI of a server-local file is accepted only under PROMPT_AUDIO_ROOT. Only the speaker's x-vector is taken from it: no transcript is needed."
    ))
    prompt_text: Optional[str] = Field(default=None, description="Transcript of prompt_audio. Accepted for compatibility with the SoulX-Podcast API and ignored.")
    prompt_cache_id: Optional[str] = Field(default=None, description=(
        "Opaque id returned in the Prompt-Cache-Id response header for an earlier prompt_audio. When set, omit prompt_audio: the cached voice is used. "
        "The cache holds PROMPT_CACHE_SIZE voices; an unknown id is answered with 404 and the clip has to be sent again."
    ))
    voice: Optional[str] = Field(default=None, description="OpenAI compatibility field, ignored: the voice comes from prompt_audio.")
    language: Optional[str] = Field(default=None, description=(
        "Dialect hint, accepted for compatibility and ignored: the front end is always Cantonese, and English words inside the text are read in English."
    ))
    speed: Optional[float] = Field(default=None, ge=0.25, le=4.0, description="Speaking speed, 1.0 = as the model speaks (LENGTH_SCALE). 0.5 is half as fast.")
    format: Literal["wav", "pcm"] = Field(default="wav", description="Output audio: wav (24 kHz mono PCM16) or pcm (raw PCM16LE, 24 kHz mono)")
    response_format: Optional[Literal["wav", "pcm"]] = Field(default=None, description="OpenAI-compatible alias. Overrides `format` when set.")
    stream: bool = Field(default=False, description=(
        "Return the audio chunk by chunk as it is synthesised (chunked transfer). WAV streaming uses a placeholder-length header; use format=pcm or stream=false for "
        "stricter clients. Unlike the SoulX-Podcast API the default is false."
    ))
    seed: Optional[int] = Field(default=None, ge=0, le=2**62, description="Sampling seed (durations, ProsodyCFM, vocoder noise; the flow decoder's noise is fixed). Omitted: random per request. Chunk i uses seed + i.")
    decoder: Optional[Literal["cfm", "fast", "contour"]] = Field(default=None, description=(
        "Which flow decoder renders the mel. `cfm`: the 10-step CFM decoder (the reference quality). `fast`: the distilled 1-2 step decoder, about 3x faster end to end on a CPU "
        "(measured: same CER, speaker similarity and level; DNSMOS -0.013 at 2 steps, -0.036 at 1 step; nobody heard a difference in a blind test). `fast` is refused (400) on a "
        "server without its weights (see /health `fast_decoder`). `contour` (EXPERIMENTAL): a contour head samples the pitch / voicing / energy movement of the sentence from its text and a contour-following 2-step decoder renders it (fields `contour_gain`, `contour_expressiveness`; flow_steps 1 or 2; refused with 400 when the server has no contour weights, see /health `contour_decoder`, and with event tags or prosody=false). In a blind test the default decoder was preferred. Default: the server's DECODER (cfm)."
    ))
    flow_steps: Optional[int] = Field(default=None, ge=1, le=50, description=(
        "Flow decoder steps (default FLOW_STEPS, 10; for decoder=fast: 1 or 2, default FAST_FLOW_STEPS, 2). The cost on a CPU is linear in it; only 10 was scored for the cfm decoder."
    ))
    contour_gain: Optional[float] = Field(default=None, ge=0.0, le=3.0, description=(
        "decoder=contour only. Multiplies the sampled pitch movement (default 1). In a blind test 1.5 was heard as slightly wider than the default decoder and 2.5 as odd; 0 flattens the pitch."
    ))
    contour_expressiveness: Optional[float] = Field(default=None, ge=0.0, le=10.0, description=(
        "decoder=contour only. Target pitch spread of the sentence, in semitones (the standard deviation of the voiced pitch; a calm voice is about 2-3, the dramatic narrator the head was trained on about 4.5-5). "
        "Omitted: no target, the head chooses."
    ))
    prosody: Optional[bool] = Field(default=None, description="Sample the decoder's input features with ProsodyCFM (default: yes when the exported model has it).")
    normalize_text: Optional[bool] = Field(default=None, description="Read out numbers, dates, money and symbols before synthesis (default TEXT_NORMALIZE, true).")
    normalize_loudness: Optional[bool] = Field(default=None, description=(
        "Level the speech to OUTPUT_LEVEL_DBFS (default -20 dBFS RMS) with one gain per request (default NORMALIZE_LOUDNESS, true). false: the vocoder's own level, "
        "which varies by about 12 dB with the voice and clips for some."
    ))
    trim_edges: Optional[bool] = Field(default=None, description=(
        "Silence the pad frames before the first and after the last sound of every chunk (default TRIM_EDGES, true). The decoder renders them as a noise floor whose level depends "
        "on the voice, heard as a breath at the end of a chunk (for the default female voice about 31 dB under the speech). false: the decoder's own output."
    ))
    dp_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Noise scale of the duration sampler for speech tokens (default 0.3).")
    prosody_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="Noise scale of ProsodyCFM (default 0.5).")
    prosody_strength: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="How much of the ProsodyCFM detail to keep (default 0.75). 0 is the encoder's phone mean (same as prosody=false), 0.3-0.5 keeps the intonation but closer to the phones.")
    min_e_nucleus: Optional[int] = Field(default=None, ge=0, le=6, description="Default 0 (off). A floor, in frames (20 ms each, before the speed), for the sampled length of the vowel of syllables with `e` before `ng` or `k` (zeng, geng, seng, ceng, leng, zek ...), where the sampler tends to shorten it until it is heard as `i`. 3 or 4 fix most such cases for the real-`e` words (geng, zeng, leng), cost about a frame per such syllable, and make `heng` worse.")

    @property
    def output_format(self) -> str:
        return self.response_format or self.format


class JyutpingRequest(BaseModel):
    """`/v1/text/jyutping` request body."""

    input: str = Field(..., min_length=1, description=(
        "Text to convert: Cantonese, with English words inside it. Numbers, dates and money are read out first (text normalisation), the text is cut into words, and every character "
        "gets the reading the TTS would use for it. Jyutping syllables typed in the text are kept as they are. SSML is accepted as for /v1/audio/speech: the readings are those of "
        "its speech (pauses, rates and volumes have no reading)."
    ))
    normalize_text: Optional[bool] = Field(default=None, description="Read out numbers, dates, money and symbols before converting (default TEXT_NORMALIZE, true).")


class JyutpingToken(BaseModel):
    text: str = Field(description="The character, English word, syllable or mark.")
    kind: Literal["zh", "en", "jyutping", "mark"] = Field(description="zh: a Chinese character (has `jyutping`); en: an English word (no jyutping, the TTS reads it in English); jyutping: a syllable typed in the input, kept; mark: punctuation.")
    jyutping: Optional[str] = Field(default=None, description="The syllable, e.g. `nei5`; null for English words and marks.")


class JyutpingResponse(BaseModel):
    input: str
    normalized_text: str = Field(description="The text after normalisation and word segmentation (words separated by spaces), what the readings were made from.")
    jyutping: str = Field(description="The tokens as one line, syllables / English words / marks separated by spaces: it can be sent back as `input` of /v1/audio/speech.")
    tokens: List[JyutpingToken]


class HealthResponse(BaseModel):
    status: str = Field(default="healthy")
    model_loaded: bool
    device: str = Field(default="cpu", description="Where the flow decoder and the vocoder run: cpu, or cuda:N")
    precision: str = Field(default="fp32", description="Flow decoder precision: fp32, or bf16 / fp16 (autocast)")
    vocoder_precision: str = Field(default="fp32", description="Vocoder precision, as above")
    duration_model: Optional[str] = Field(default=None, description="flow (sampler) or regression")
    prosody: Optional[bool] = Field(default=None, description="Whether the exported model has ProsodyCFM")
    fast_decoder: bool = Field(default=False, description="Whether the distilled fast decoder is loaded (request field decoder=fast)")
    decoder: str = Field(default="cfm", description="The decoder a request without `decoder` uses: cfm, fast or contour")
    contour_decoder: bool = Field(default=False, description="Whether the experimental contour decoder is loaded (request field decoder=contour)")
    compiled_decoder: bool = Field(default=False, description="Whether the CFM flow decoder runs compiled as CUDA graphs (GPU servers, COMPILE_DECODER)")
    cached_prompts: int = Field(default=0, description="Voices in the prompt cache")
    version: str = Field(default="1.0.0")


class ErrorResponse(BaseModel):
    error: str
    message: str
