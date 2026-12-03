# Inference, ONNX export and the HTTP API

Three ways to synthesise, from most to least reference-like:

| path | file | what runs where | use for |
|---|---|---|---|
| PyTorch | `JyutVoiceTTS.synthesise`, `scripts/synth_compare.py` | everything in PyTorch; can pass a decoder prompt clip (`--prompt`) | experiments, listening pages, evaluation |
| ONNX CLI | `infer_onnx.py` | encoder, duration sampler and ProsodyCFM in ONNX Runtime; flow decoder + HiFT in PyTorch; x-vector only, no clip prompt | one-off synthesis, deployment code reference |
| HTTP API | `api/` (+ `docker/`) | same as the ONNX CLI, wrapped in FastAPI, CPU or GPU (bf16 decoder) | serving |

`infer.py` is the older PyTorch script and does not use ProsodyCFM.

## ONNX export

```bash
python scripts/export_onnx.py                       # defaults from configs/export_onnx.yaml -> onnx_models/ (git-ignored, about 51 MB)
python scripts/export_onnx.py --checkpoint checkpoints/best/jyutvoice_flowdp_epoch019.ckpt \
    --prosody-ckpt checkpoints/best/prosody_cfm_mix1.pt --output-dir onnx_models_best     # the Cantonese-only best
```

Writes `text_encoder.onnx`, `flow_duration_sampler.onnx` (or `duration_predictor.onnx` for a regression model), `prosody_sampler.onnx` and `manifest.json` (graph file names,
`add_blank`, `max_tokens`, duration rounding, source checkpoint). It **checks every graph and the whole chain against PyTorch** (`JyutVoiceTTS.synthesise`, same noise) at three
lengths and fails above `atol` (1e-3; observed about 2e-6). `--tensorrt` is untested.

How the pieces split (`models/onnx_wrappers.py`, `utils/onnx_synth.py`):
- Four graphs with dynamic batch/length: text encoder, regression duration predictor, flow duration sampler (10 Euler steps **unrolled** in the graph), ProsodyCFM sampler (unrolled).
- **Random noise is a graph input**, drawn by the caller already scaled by the temperature (0.3 phones / 1.0 pauses for durations, 0.5 for ProsodyCFM). That is what makes a render
  seedable and the graphs comparable with PyTorch on identical noise.
- The expansion of tokens to frames (the alignment path) is numpy in `onnx_synth.py` because its output length depends on the predicted durations: `round_durations`,
  `frame_counts`, `expand_frames`, `phone_position`, `pause_token_mask`, `token_temperatures`. `OnnxAcousticModel` is driven by `manifest.json` and refuses more than `max_tokens`.
- `OnnxAcousticModel.__call__(..., seed=)` draws the duration noise first, then ProsodyCFM's, from `numpy.random.default_rng(seed)`.

Gotchas (each cost a debugging session; tests cover them):
1. The encoder's RoPE tables are built lazily to the longest sequence seen and `torch.onnx.export` bakes them at the trace length: a graph traced on 93 tokens crashed on 97.
   `warm_rotary_caches` builds them to `max_tokens` (1024, about 30 s of speech); longer text must be split at punctuation.
2. `torch.cumsum` on CPU accumulates float32 in double, so numpy must too (`_cumsum`), or `ceil` frame boundaries shift by one frame. Torch's float32 `sum` can still differ by one
   frame in the total for non-binary length scales; the tests use 0.5 / 1.25 / 1.5 where sums are exact.
3. `import torch` before `onnxruntime` (libstdc++ `CXXABI` error otherwise).
4. The reference for the check must run the flow sampler with the exported step count (`dp.infer_steps`).

## `infer_onnx.py`

```bash
python infer_onnx.py --onnx_dir onnx_models --text "我喺Zoom開會，但係個microphone有問題。" --ref_audio ref.wav --output out.wav --seed 7
```

Front end: normalise -> pydips -> g2p (`--segmentation given` takes already-segmented text and needs no pydips, `--no_text_normalize` skips WeTextProcessing). Useful options:
`--length_scale` (default 1.0 here; the API defaults to 1.1, which matches the teacher's pace for the English-capable model), `--n_timesteps` (flow decoder steps, default 10), `--no_prosody`, `--dp_temperature`,
`--dp_pause_temperature`, `--prosody_temperature`, `--threads`, `--use_gpu`. The shared steps (`prepare_text`, `load_flow_decoder`, `to_16k_mono`, `extract_spk_embedding`,
`synthesise_wave`) are in `jyutvoice/utils/onnx_infer.py`; the API uses the same functions, which is why the two agree bit for bit.

The CosyVoice2 flow decoder's **estimator** (the 71M network the decoder calls 2 x n_steps times per utterance) can be exported too, the way CosyVoice2 does it for TensorRT / ONNX Runtime:

```bash
python scripts/export_onnx.py --estimator-only      # -> pretrained_models/flow.decoder.estimator.fp32.onnx (286 MB, git-ignored); inputs x mask mu t spks cond, output estimator_out, dynamic length, batch 2
python scripts/export_onnx.py --tensorrt            # builds the fp16 TensorRT engine from it (exports the estimator first when the file is missing); needs a GPU and tensorrt, not tried here
```

It matches PyTorch (max difference 5e-5). **On this CPU ONNX Runtime does not make it faster** (measured 2026-10-23, 6 threads, one estimator pass: x1.20 at 6.5 s of audio, x0.96 at 11 s, x0.82 at 22 s;
dynamic int8 of the matrix products is about 20% faster but 5-6% off per pass, over 10 steps too much to use unlistened). The export is for a GPU runtime.

The decoder gets only the speaker x-vector, no clip prompt (the demos had one, and the pitch is smoother with it; see decisions-and-known-issues.md). `seed` seeds durations, ProsodyCFM and the HiFT source noise; the flow decoder's own noise is a fixed buffer
(`CausalConditionalCFM.rand_noise`, filled after `set_all_random_seed(0)`), so it does not vary with the seed. Same seed + same thread count = same waveform in any process.

Speed (CPU): the ONNX part is 0.03-0.06 s per sentence; the flow decoder and HiFT in PyTorch take nearly all the time. Real-time factor was 0.75-1.15 at 10 flow steps and about 0.45 at
5 steps on a shared 12-core desktop with 6 PyTorch threads. Only 10 steps were scored for quality (those figures were taken before the attention-mask change below).
A 1-step MeanFlow estimator, which would cut this further, is a planned experiment: see "Faster flow decoder" in [decisions-and-known-issues.md](decisions-and-known-issues.md#other-open-items).

Attention mask of the flow decoder (2026-10-23): the estimator built an all-zero attention bias from an all-ones mask at each of its 4 attention stages (1 down, 2 mid, 1 up) on every one of the 20 passes (10 steps, CFG batch of 2),
and attention is slower with it than without (the mechanism inside PyTorch was not profiled). `CausalConditionalDecoder.unpadded_attention` (default False) leaves the bias out when the mask is all ones and the call is not streaming (checked at run time: a padded row
keeps its mask). `onnx_infer.load_flow_decoder` turns it on (`infer_onnx.py` and the API get it; `unpadded_attention=False` turns it off); the ONNX export turns it off because the graph takes `mask` as an input,
and training and streaming never set it. The mel is bit-identical (max difference 0.0 at 327 and 557 frames) and the decoder is x1.11 (6.5 s of audio, 4.21 -> 3.79 s) and x1.18 (11 s, 8.52 -> 7.20 s) faster, measured
interleaved with the flag toggled on one loaded machine (load 4-6, best of 4); the API's output for the same seed, text and clip is bit-identical to what it produced before. Tests: `tests/test_flow_estimator_mask.py`.

Precision of the flow decoder (measured 2026-10-23 with torch autocast, 10 steps, real `mu` from the API, mel error against fp32 as mean |diff| / mean |ref|): **on this CPU (Ryzen 5 5500, no bf16/fp16 units) bf16 and fp16
are 4-6x slower** (4.0 -> 30 s for 6.5 s of audio, 8.2 -> 54 s for 11 s) with 0.3% (bf16) / 0.03% (fp16) mel error: do not use them. **On an RTX 3090** the decoder takes 0.4 s for 11 s of audio in fp32 (20x faster than the CPU),
HiFT 36 ms, peak 1.25 GB; fp16 autocast is slower than fp32 below about 15 s of audio (cast overhead; 0.58 vs 0.42 s at 11 s) and 1.7-1.9x faster above (1.0 -> 0.6 s at 22 s, 3.2 -> 1.7 s at 44 s) with 0.04% mel error;
bf16 is the same speed with 0.3-0.4% error. Listening was not done (waveforms of each setting were rendered in the session scratchpad only). The GPU variant below deploys the bf16 decoder; its measurements supersede the rough GPU figures here.

## GPU variant (2026-10-24)

`DEVICE=cuda` puts the flow decoder and HiFT on a GPU (the ONNX acoustic model, the CAMPPlus x-vector and the text front end stay on the CPU); `PRECISION=bf16|fp16` runs the flow decoder under `torch.autocast`
(weights and the Euler state stay fp32), `VOCODER_PRECISION` does the same for HiFT (default fp32). Code: `synthesise_wave(..., decoder_dtype=, vocoder_dtype=)` in `onnx_infer.py` (times each part with a CUDA sync), `api/config.py`,
`api/service.py`; `/health` reports `device`, `precision`, `vocoder_precision`. Run it with `docker compose -f docker/docker-compose.gpu.yml up -d --build` (image `jyutvoice-api:gpu`, built from the same Dockerfile with
`--build-arg TORCH_INDEX=.../cu124`, 7.6 GB; container `jyutvoice-api-gpu` on `127.0.0.1:${GPU_API_PORT:-8002}`, its own compose project, so it runs beside the CPU one; default `PRECISION=bf16`).

Measured 2026-10-24 on an RTX 3090 against the CPU container (6 threads), same requests through the HTTP API (seed 7, voice clip `yue-low-1`, medians; the CPU box was quiet, load 1-4):

| audio | CPU fp32 | GPU fp32 | GPU bf16 decoder |
|---|---|---|---|
| 1.5 s | 1.44 s | 0.39 s | 0.44 s |
| 4.4 s | 3.77 s | 0.40 s | 0.45 s |
| 13.5 s | 12.8 s | 0.54 s | 0.53 s |
| 20.8 s | 23.7 s | 0.83 s | 0.56 s |
| 50 s (3 chunks) | 55.9 s | 2.26 s | 1.60 s |

Real-time factor 0.86-1.14 on the CPU, 0.03-0.30 on the GPU in bf16. Streamed first audio of a 21 s chunk: 24 s on the CPU, 0.6 s on the GPU. **The GPU decoder costs 340-450 ms whatever the length up to about 14 s of audio**, and the profiler (torch.profiler, 10 steps, one request, summed CUDA kernel time against wall time) says why: the decoder launches 13k kernels in
fp32 and 16k in bf16 (autocast adds about 3k cast kernels), and launching them takes about 325 ms (fp32) / 425 ms (bf16) on the CPU side whatever they compute.

| audio | fp32: wall / GPU busy | bf16: wall / GPU busy |
|---|---|---|
| 1.6 s | 325 ms / 97 ms (30%) | 428 ms / 64 ms (15%) |
| 4.8 s | 386 ms / 142 ms (37%) | 431 ms / 81 ms (19%) |
| 13.9 s | 404 ms / 372 ms (92%) | 424 ms / 156 ms (37%) |
| 19.5 s | 594 ms / 564 ms (95%) | 453 ms / 171 ms (38%) |

So fp32 is launch-bound below about 10 s and compute-bound above; bf16 cuts the GPU work 1.5-3.3x but stays launch-bound at every length measured, which is why it is about 30% slower on short chunks (extra cast kernels), equal at 13 s and 1.3-1.5x faster
from 20 s up, and why the GPU idles 60-85% of a bf16 request. Taking the launch cost away (CUDA graphs per length bucket, or TensorRT from `scripts/export_onnx.py --tensorrt`; neither tried) could bring the decoder towards its GPU time, up to
about 2.6x faster at 14-20 s and 5-7x at 2-5 s, and let one GPU serve several requests at once. TF32 matmuls
give the same kind of gain above 14 s. Mel error of the bf16 decoder against fp32: 0.36-0.52% (fp16 0.04-0.05%); the audio differs from fp32 by about as much as CPU differs from GPU (log-mel distance 0.11-0.17 vs 0.10-0.15; waveform correlation
is useless here: HiFT's harmonic source accumulates phase, so any tiny change decorrelates the waveform); bf16 in the **vocoder** roughly doubles that distance, hence `VOCODER_PRECISION=fp32`. Not listened to, no ASR score. A GPU draws HiFT's noise from
its own generator: the same seed gives a different waveform than the CPU (durations and the mel are the same).
GPU memory about 1 GB per process. The launch-bound GPU path **needs free CPU cores**: with unrelated jobs at load 10-18 on the 12-thread host, latencies rose 3-10x.

**Compiled decoder (2026-12-03, deployed on the GPU service).** On a GPU the CFM flow decoder's estimator is compiled with `torch.compile(mode="reduce-overhead")`, i.e. replayed as CUDA graphs (`jyutvoice/utils/compiled_decoder.py`, `COMPILE_DECODER`, default on; ignored on the CPU). The mel length is padded to one of 8 buckets (128 ... 2048 frames; longer runs eagerly) with the attention MASKED: the mask-free attention would let the padding change the real frames by 11-32%, masked it is 0.00-0.02%. `add_optional_chunk_mask` no longer calls `.item()` (it broke the graph at every attention stage). All decoder calls run on one worker thread. RTX 3090, 10 steps, bf16, decoder only: 58 / 72 / 90 / 161 / 198 ms at 0.9 / 3.1 / 7.1 / 11.6 / 15.8 s of audio (eager 342-355 ms); mel error against eager fp32 0.34-0.55% (eager bf16 0.42-0.61%); repeat requests identical. Whole requests: 1.5 s of audio 0.97 -> 0.11 s, 8.5 s 0.57 -> 0.23 s, 34 s 1.21 -> 0.72 s. Start-up compiles every bucket: about 13 minutes with an empty cache, 3.5 minutes with the kept cache (`COMPILE_CACHE_DIR`, default `.cache/compile-gpu`); GPU memory about 1.4 GB reserved. The GPU image needs a C compiler for Triton (`INSTALL_COMPILER=true` in `docker-compose.gpu.yml`). Not listened to.

Concurrency (GPU service, bf16, quiet box): synthesis is serialised by a lock, so throughput is flat at about 2.1 requests/s for a 4.8 s sentence and 1.9 requests/s (26 s of audio per second) for 13.9 s, from 1 to 16 clients, and latency is
the queue position x the single-request time (p50 0.5 s at 1 client, 1.9 s at 4, 6 s at 16); no errors, `/health` always answered within 0.04 s. Two replicas of the container on the one GPU gave 2.78 requests/s (x1.45; GPU utilisation 38% -> 70%);
three did worse (1.57) but the host load had climbed to 10, so that figure says only that CPU cores run out. See gotcha 8 in decisions-and-known-issues.md: before the front-end lock, concurrent requests crashed the server.

## HTTP API (`api/`)

FastAPI app `api.main:app` over the ONNX path. Request shape and auth follow the SoulX-Podcast API; the full field list, errors and examples are in `api/README.md`.

| | auth | |
|---|---|---|
| `GET /` | no | name, version, status |
| `GET /health` | no | 200 with `duration_model`, `prosody`, `cached_prompts`; 503 until models are loaded |
| `POST /v1/audio/speech` | `Authorization: Bearer <API_KEY>` | JSON in, `audio/wav` or `audio/pcm` out |
| `POST /v1/text/jyutping` | `Authorization: Bearer <API_KEY>` | JSON in (`input`, `normalize_text`), JSON out: normalised text, one token per character / English word / typed syllable / mark with its Jyutping, and the whole as one line |

Module map: `config.py` (env-driven `APIConfig`; `validate_runtime_security` refuses to start without a real key), `models.py` (pydantic `SpeechRequest`, extra fields ignored so SoulX/OpenAI
clients work), `service.py` (`TTSService`: loads models, resolves the reference clip, caches x-vectors, plans chunks, synthesises under one lock), `text_split.py` (sentence/chunk
splitting), `audio.py` (wav/pcm helpers, clip decoding with an ffmpeg fallback), `main.py` (routes, auth, CORS, size limit), `test_client.py` (stdlib client).

Behaviour to remember:
- **Reference clip as base64** in `prompt_audio` (raw or `data:audio/...;base64,`); `file://` only under `PROMPT_AUDIO_ROOT`; 0.5 s minimum, first 30 s used, 20 MB cap. Only the x-vector is
  taken, so `prompt_text` is accepted and ignored. The response header `Prompt-Cache-Id` (`pc_` + sha256[:32] of the clip bytes) can replace the clip in later requests
  (`prompt_cache_id`; LRU of `PROMPT_CACHE_SIZE`, unknown id -> 404, both -> 400). The cache is file-backed: each clip is stored by content hash in `PROMPT_CACHE_DIR`
  (`/tmp/jyutvoice-prompts`), so ids survive process restarts; evicted entries delete their files, malformed ids can never name a file, and writes are best-effort (a full disk
  only loses the cache, never the request). Container-local `/tmp` is lost on recreate: mount a volume on `PROMPT_CACHE_DIR` to keep it, and point every replica at the
  same directory (winrex `docker-compose.winrex-gpu5.yml` shares `prompt_cache_winrex/`) so any `prompt_cache_id` works through the balancer. The image runs as uid 1000,
  which may not be the host user: keep the shared directory world-writable.
- Text is cut at sentence ends into chunks of at most `MAX_CHUNK_CHARS` (100); each chunk is one synthesis, chunk *i* uses `seed + i`; a chunk over the encoder's token limit is split again
  at word breaks (never inside an English phrase). Chunks made only of punctuation are skipped; input with nothing to read is a 400.
- `stream` defaults to **false** (unlike SoulX). Streaming sends a placeholder-length WAV header (0xFFFFFFFF) then PCM per chunk; streamed audio equals non-streamed audio for the same seed.
- One synthesis at a time (a lock); `/health` stays responsive meanwhile. Blocking work runs in the thread pool, never on the event loop.
- Errors: 400 bad input, 401 key, 404 unknown cache id, 413 body over `MAX_REQUEST_BYTES` (40 MB), 422 validation, 500 other.
- Output PCM16 is `rint(clip(x) * 32767)`. With `normalize_loudness=false` API output is bit-identical to `infer_onnx.py` for the same seed, text, clip, thread counts (checked in the image).
- **Edge trim (2026-11-04).** `synthesise_wave(..., trim_edges=True)` (shared by the API and `infer_onnx.py --no_trim_edges`) silences the frames of the pad/blank/punctuation tokens before the first and after the last phone token that are more than 15 dB under the chunk's loudest frame (`jyutvoice/utils/edge_trim.py`: 30 ms raised-cosine fade out, 10 ms fade in; phone frames never touched; the token frame counts come from `AcousticResult.counts`). It returns `info["trimmed_frames"] = (leading, trailing)`. Reason and numbers: decisions-and-known-issues.md. The API setting is `TRIM_EDGES`, the request field `trim_edges`.
- **Loudness.** The API switches HiFT's `audio_limit` (0.99) off and levels each request itself (`api/audio.py`: `speech_rms`, `level_gain`, `apply_level`; `service._level`): the RMS of the speech frames (20 ms
  frames within 40 dB of the loudest) is brought to `OUTPUT_LEVEL_DBFS` (-20), with **one gain per request** taken from the first chunk (a gain per chunk would step in level between streamed chunks), lowered when a chunk
  would pass 0.99. Reason: with no decoder prompt the vocoder's level swings 12 dB with the voice and clips for some voices (see decisions-and-known-issues.md). Apart from the peaks the old limiter flattened, the levelled audio is the same signal as before,
  only louder or quieter (checked on the live service: a two-chunk streamed request of 27 s equals the unlevelled one times a constant, spread 0.1%; all eight preset voices come out at -20.0 dBFS with no sample at the
  ceiling), so comparisons of durations, pitch or ASR are unaffected; tone (the high band is 4-13 dB hotter than with a prompt) is not changed by it.
  `infer_onnx.py` is unchanged and still limits at 0.99.
- **Jyutping in the input** (`input_type`, default `auto`). A lower-case Jyutping syllable with its tone digit standing alone in `input` (`nei5`, `gwok3`, `m4`) is spoken as written, mixed freely with Cantonese
  text and English: `我想講 nei5 hou2，同埋 go to Zoom`. Text between syllables is normalised and segmented as usual, run by run; syllables are not (so `5` in `nei5` is never read as a number). `text` turns the
  detection off; `jyutping` requires syllables and marks only and answers 400 naming the first other word. A token counts only if it is in the Jyutping inventory (initial + final, tones 1/3/6 on p/t/k finals),
  so `mp3`, `ps5`, `wifi6`, `a4`, `ok2` stay English, `no1`, `man1`, `ok1` read as syllables (use `input_type: text` for those). Each typed syllable is a one-character word (the model ignores word boundaries, see
  text-frontend.md), so the same phones as the characters can give a different waveform from the text's. Not applied by the data builders or `infer_onnx.py` (`clean_text(..., jyutping=True)` is opt-in).
- **SSML** (`jyutvoice/text/ssml.py`, pure; used by `api/service.py::_plan_text`). `input_type: auto` takes input with a `<speak>`, `<break>`, `<phoneme>`, `<prosody>`, `<say-as>` or `<sub>` element as SSML (`is_ssml`),
  `ssml` forces it, `text` never. `parse_ssml` returns an ordered list of `Speech(text, rate, volume_db)` and `Pause(ms)`; every run of text then goes through the normal plan (split into chunks, normalised, segmented,
  g2p, with `jyutping=True`), so the markup never reaches the text front end. A `Chunk` carries its own `length_scale` (the request's, divided by the prosody rate; the request's speed times the rate must stay
  within 0.25-4), `volume_db` and `pause_ms`; `SpeechPlan.lead_ms` is a pause that comes first. A pause is zero samples after the chunk's audio (`TTSService._pcm_parts`, shared by the whole response and the stream), a
  volume is `apply_level` after the request's levelling (the gain comes from the first chunk, so applying the volume before it would be undone). Consequence, measured: speech levelled to -20 dBFS RMS has about
  1.7 dB of headroom below the 0.99 ceiling, so `+6dB` and `x-loud` came out at only +1.6 dB (RMS x1.205 instead of x1.995 / x3.98) while `-6dB` gave exactly x0.501; positive gains are mostly capped. A louder
  `volume` would need a lower baseline level, which is a design choice not made. Chunk *i* still uses `seed + i`, counting chunks of speech, so a pause
  changes nothing around it. `<phoneme alphabet="jyutping">` and `<say-as digits|telephone>` emit typed Jyutping (the digits `ling4 jat1 ji6 saam1 sei3 ng5 luk6 cat1 baat3 gau2`, `+` is `gaa1`), which is why they do not depend on
  the normaliser. Tags, attributes and values outside the subset are a 400 that names them (silently ignoring `<emphasis>` or `<prosody pitch>` would look like a model bug); DOCTYPE/entities are refused, nesting is capped at 20.
  Limits: `MAX_BREAK_SECONDS` (10) per break and `MAX_TOTAL_BREAK_SECONDS` (60) per request, because silence needs no synthesis but is memory and bandwidth. `/v1/text/jyutping` reads the speech of SSML and drops pauses
  and rates. Tests: `tests/test_ssml.py` (the parser) and the `SSML` section of `tests/test_api.py` (planning, synthesis, streaming).
- **`POST /v1/text/jyutping`** returns what the front end gives the model: `{"input", "normalized_text", "jyutping", "tokens": [{"text", "kind", "jyutping"}]}`, kind `zh` (a character with its reading, after the
  segmentation that decides polyphones and the colloquial corrections), `en` (an English word, no Jyutping), `jyutping` (a syllable typed in the input) or `mark`. `jyutping` is one line (syllables, English words, marks) that can
  be sent back as `input` to say exactly that. It reads the phones the model would be given, so it cannot disagree with the speech. Same limits and key as the speech endpoint (`MAX_INPUT_CHARS`).
- Not mirrored from SoulX: voice conversion, multipart upload endpoints, the Redis task queue (`/generate*`, `/task`, `/download`).

### SSML examples

What each element does and refuses is in [../api/API.md](../api/API.md#ssml-pauses-speed-volume-pronunciation); these are working requests with what they were measured to do. The playground has the first three as buttons
(`SSML: pauses`, `SSML: speed & volume`, `SSML: pronunciation`; the markup is in `playground/index.html`, and `tests/test_playground.py` checks that each one is accepted by the API's parser).
The default `input_type: auto` reads any text with a `<speak>`, `<break>`, `<prosody>`, `<phoneme>`, `<say-as>` or `<sub>` element as SSML, so no extra field is needed.

Pauses: one second after the greeting, half a second between the two sentences (the example this was first tested with):

```bash
python api/test_client.py --ref ref.wav --output pauses.wav --text '<speak>
  你好 <break time="1s"/> 這是停頓一秒鐘後的語音。
  <break time="500ms"/> 這是停頓半秒鐘後的語音。
</speak>'
```

The same as a request body (the markup is an ordinary JSON string; `prompt_audio` is the base64 clip, or send `prompt_cache_id`):

```json
{"input": "<speak>你好 <break time=\"1s\"/> 這是停頓一秒鐘後的語音。 <break time=\"500ms\"/> 這是停頓半秒鐘後的語音。</speak>", "prompt_audio": "<base64>"}
```

Speed and volume, one sentence each (`rate` multiplies the request's `speed`; negative gains are the dependable ones, see the headroom note above):

```xml
<speak>
  <prosody rate="slow">呢句講慢啲。</prosody>
  <prosody rate="fast">呢句講快啲。</prosody>
  <prosody volume="-6dB">呢句細聲啲。</prosody>
</speak>
```

Pronunciation: a name read as typed Jyutping syllables, a phone number read digit by digit, an abbreviation replaced by its alias:

```xml
<speak>
  我個名係 <phoneme alphabet="jyutping" ph="e1 lan2">Alan</phoneme>。
  電話號碼係 <say-as interpret-as="digits">91234567</say-as>。
  我住喺 <sub alias="香港">HK</sub>。
</speak>
```

The readings of that markup (`POST /v1/text/jyutping`; the digits are `gau2 jat1 ji6 saam1 sei3 ng5 luk6 cat1`): `ngo5 go3 meng2 hai6 e1 lan2 . din6 waa2 hou6 maa5 hai6 gau2 jat1 ji6 saam1 sei3 ng5 luk6 cat1 . ngo5 zyu6 hai2 hoeng1 gong2 .`
That call returns the speech only: pauses, rates and volumes have no reading, so `{"input": "<speak>你好 <break time=\"1s\"/> 多謝。</speak>"}` gives `"normalized_text": "你 好 多謝 。"` and `"jyutping": "nei5 hou2 do1 ze6 ."`. Sending that
Jyutping back as `input` therefore speaks the words without the pause (the playground's "Speak from this Jyutping box" does the same).

Measured on 2026-11-04 on the CPU service (model set C, the `yue-low-1` clip, seed 1), the pause example and the rate and volume variants of one sentence:

| request | result |
|---|---|
| the pause example | 8.44 s. Digital silence of 1.018 s and 0.507 s: the inserted 1 s and 0.5 s, plus a few milliseconds of the model's own trailing silence. The same words without markup take 6.46 s, 1.98 s less: 1.5 s is the pauses, the other 0.5 s was not isolated (each part is synthesised on its own, with its own edge silence) |
| `<prosody rate="slow">` / `"x-slow"` / `"x-fast"` | duration x1.33 / x2.00 / x0.67 of the same sentence without markup |
| `<prosody volume="-6dB">` | RMS x0.501 (exactly -6 dB) |
| `<prosody volume="+6dB">`, `"x-loud"` | RMS x1.205 only: the levelled speech has about 1.7 dB of headroom, so a positive gain is capped (a louder volume needs a lower baseline level, not decided) |
| `<phoneme>`, `<say-as>`, `<sub>` | byte-identical audio to typing the Jyutping, the digit syllables or the alias without markup (same seed) |

Anything outside the subset is a `400` that names it (`<emphasis>`, `<prosody pitch>`, `alphabet="pinyin"`, a `<break>` over 10 s), never ignored.

### Docker (CPU)

```bash
cp docker/.env.example docker/.env          # set API_KEY (openssl rand -hex 32); the file is git-ignored
docker compose -f docker/docker-compose.yml up -d --build
curl -s http://127.0.0.1:8000/health
python api/test_client.py --ref ref.wav --text "今日係2026年10月21日，我哋喺 interview room 開會。" --output out.wav   # reads API_KEY from the environment
```

- `docker/Dockerfile`: python:3.11-slim, torch/torchaudio 2.6.0 from the **CPU** wheel index (the default wheel brings about 3 GB of CUDA libraries), `api/requirements.txt`, the WeTextProcessing
  fork at a pinned commit, NLTK data and the compiled normaliser graphs **baked in** (so a start needs no network, about 14 s with warm-up), runs as user `app`, one uvicorn worker.
  Image is about 3.1 GB. The build context is the repository root; `.dockerignore` is an allow-list (`api`, `jyutvoice`, `bert`, `configs/onnx_infer.yaml`, `infer_onnx.py`).
- Weights are **mounted read-only**, not in the image: `onnx_models/` and `pretrained_models/` (needs `flow_decoder.pt`, `hift.pt`, `campplus.onnx`). Override the host paths with
- Which model set is served is the `ONNX_MODELS_DIR` line of `docker/.env` (git-ignored): since 2026-10-24 `../onnx_models_zjg_full` (set C in [checkpoints.md](checkpoints.md)); `../onnx_models` is set B. Change the line and run `docker compose -f docker/docker-compose.yml up -d jyutvoice-api` to switch.
  `ONNX_MODELS_DIR` and `PRETRAINED_MODELS_DIR`.
- Compose publishes `127.0.0.1:${API_PORT:-8000}`; set `API_BIND_HOST=0.0.0.0` only behind a TLS proxy. `API_KEY` is required (`${API_KEY:?}`); the server also refuses placeholder keys.
  Set `TORCH_NUM_THREADS` to the CPUs the container may use (it cannot see a `cpus:` quota).
- Gotchas found building it: the NLTK downloader writes zips as 0600 root, so a non-root user re-downloads them at every start (fixed with `chmod -R a+rX`); a shell-level
  `API_KEY=x docker compose build` does not affect `up`, which reads `docker/.env`; transformers in the image (5.20) differs from the development machine's (5.9) but English g2p token arrays were identical on
  the test sentences.
- Verified in the image: CLI parity, repeat/seed behaviour, streaming == non-streaming, wav/flac/mp3/ogg/m4a/data-URI clips, every error status, start with `--network none`, refusal to start without a key,
  two simultaneous requests served in turn. Tests: `python -m pytest tests/test_api.py` (a stub service, no weights).

## Playground (`playground/`)

A browser page for the API, modelled on the SoulX-Podcast playground (`tts-playground` on the GPU host). `playground/server.py` is a standard-library proxy (`make_server()` is what the tests
start) and `index.html` the page (no build step); `voices/` holds four CC0 Common Voice Cantonese clips as presets (they give slow, pause-heavy speech with this model, see decisions-and-known-issues.md) and `voices.local/` (git-ignored) clips listed first. Run: `JYUTVOICE_API_KEY=... python playground/server.py` (port 8898), or
`docker compose -f playground/docker-compose.yml --env-file docker/.env up -d --build` from the repository root (it joins the API's network `jyutvoice_default`). Details: `playground/README.md`.

- The proxy holds the API key, so the browser never sees it; it has **no login of its own** and binds to `127.0.0.1` by default. Settings the page may set are whitelisted
  (`seed, speed, flow_steps, dp_temperature, prosody_temperature, prosody_strength, prosody, normalize_text, input_type`); everything else in a request is dropped.
- The page has no multi-speaker controls (removed at the maintainer's request); the proxy still supports `[S1]..[S4]` dialogues (`extra_voices` in the request body gives a speaker its own voice): they are cut into turns, one API call each (the API reads one voice per call), joined with 0.25 s of silence; turn *i* uses `seed + 1000 i`. A seed the page does not send
  is drawn by the proxy and returned as `X-Seed` so a take can be reproduced. Streaming relays the API's `format=pcm` stream.
- Generate also calls the proxy's `POST /api/jyutping` (body `{"text", "normalize_text"?}`), which asks the API's `POST /v1/text/jyutping` once per turn (the `[S#]` markers are cut off first) and returns
  `{"dialogue", "turns": [{"speaker", "input", "normalized_text", "jyutping", "tokens"}]}`. The page shows it as a card ("Jyutping given to the model": each character over its syllable, English words marked `EN`, the normalised text, a copyable
  Jyutping line) while the audio is made; the request is not awaited and a failure only fills the card with the message, so synthesis never waits for it. English words have no Jyutping (the model reads them with English phones).
- SSML needs nothing special in the page: the text goes to the API as typed (the proxy only strips the ends, and cuts `[S#]` dialogues), and `input_type: auto` detects the markup. The page has three SSML example buttons and, by the maintainer's preference for a minimal page, no explanatory text about SSML; see [SSML examples](#ssml-examples). The Jyutping card of SSML shows the readings of its speech only, so "Speak from this Jyutping box" leaves the pauses, speed and volume out.
- API errors are mapped to one message; a 401 from the API becomes a 502 ("the playground's API key was rejected") because the visitor cannot fix it.
- Facts that shaped the page: the API streams per *chunk* (up to 100 characters), so a short text arrives all at once after the whole synthesis; chunks start and end in silence (join step 0.003), so the
  reference playground's click-removal at stream joins was left out (it fired on 20% of ordinary samples and would have altered continuous speech). Same text, voice and seed through the playground
  and straight to the API give identical PCM (checked, also streamed).
- The page was driven in headless Chromium against the real API (synthesis, seed handling, streaming, dialogue, upload, error display, the cURL dialog). Fonts: the development machine has no CJK font,
  so screenshots made there show Cantonese as boxes; that is the machine, not the page.
