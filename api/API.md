# JyutVoice TTS API reference

For people who **call** the API. (`README.md` in this folder is for whoever runs and maintains it; it has the run commands, the full settings list and how this API differs from the SoulX-Podcast one.)

JyutVoice speaks **Cantonese with English words inside it**, in the voice of a **reference clip you send with the request**. It runs on a CPU. The API is JSON over HTTP; audio comes back as the response body.

- [Quick start](#quick-start)
- [Authentication](#authentication)
- [`POST /v1/audio/speech`](#post-v1audiospeech): text (or Jyutping) to audio
- [`POST /v1/text/jyutping`](#post-v1textjyutping): text to Jyutping, no audio
- [`GET /` and `GET /health`](#get--and-get-health)
- [Input text](#input-text): what is read, Jyutping input, long text
- [Voices](#voices): the reference clip and the voice cache
- [Output](#output): audio formats, response headers, streaming, loudness, seeds
- [Errors](#errors)
- [Limits](#limits)
- [Speed](#speed)
- [Settings](#settings-server-side)
- [Compatibility](#compatibility)

In the examples `https://<your-host>` is the address of the server (`http://127.0.0.1:8000` when it runs on your machine) and `$API_KEY` is its key.

## Quick start

```bash
REF=$(base64 -w0 voice.wav)          # a few seconds of one speaker's speech
curl -sS https://<your-host>/v1/audio/speech \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d "{\"input\": \"我喺Zoom開會，仲有5蚊。\", \"prompt_audio\": \"$REF\"}" \
  -o speech.wav -D headers.txt
grep -i prompt-cache-id headers.txt  # the voice is now cached on the server
```

A long clip makes a long command line (the shell may refuse it): put the JSON in a file and use `-d @request.json`, or use Python:

```python
import base64, requests

BASE, KEY = "https://<your-host>", "<api key>"
H = {"Authorization": f"Bearer {KEY}"}
clip = base64.b64encode(open("voice.wav", "rb").read()).decode()

r = requests.post(
    f"{BASE}/v1/audio/speech",
    headers=H,
    json={"input": "今日係2026年10月21日，我哋喺 interview room 開會。", "prompt_audio": clip, "seed": 7},
    timeout=300,
)
r.raise_for_status()
open("speech.wav", "wb").write(r.content)

voice = r.headers["Prompt-Cache-Id"]       # next time send this instead of the clip
r = requests.post(
    f"{BASE}/v1/audio/speech",
    headers=H,
    json={"input": "第二句。", "prompt_cache_id": voice},
    timeout=300,
)
```

`python api/test_client.py --help` is a standard-library-only command-line client (wav or pcm, `--stream`, `--prompt-cache-id`).

## Authentication

Every endpoint under `/v1/` takes `Authorization: Bearer <API_KEY>`. A missing or wrong key is `401` with `{"detail": "Invalid API key"}`. `GET /` and `GET /health` need no key. The key is chosen by whoever runs the server.

Browsers: cross-origin calls work only for origins the server allows (`CORS_ALLOWED_ORIGINS`, off by default). Do not put the key in a web page: call the API from a server you control.

## `POST /v1/audio/speech`

JSON in, audio bytes out. Shape of the request follows OpenAI's `/v1/audio/speech` and the SoulX-Podcast API, with the reference clip as base64 in the body.

### Request body

| field | type | default | meaning |
|---|---|---|---|
| `input` | string, required | | The text to say, 1 to 5000 characters (`MAX_INPUT_CHARS`). See [Input text](#input-text). |
| `input_type` | `auto` \| `text` \| `jyutping` \| `ssml` | `auto` | How to read `input`: `auto` reads Cantonese, English words and typed Jyutping syllables in any mix, and input with SSML elements as [SSML](#ssml-pauses-speed-volume-pronunciation); `text` never looks for syllables or SSML; `jyutping` accepts only syllables and punctuation; `ssml` reads the input as SSML even when it has none of the detected elements. |
| `prompt_audio` | string | | The reference clip: base64 of an audio file, or a `data:audio/...;base64,` URI. See [Voices](#voices). |
| `prompt_cache_id` | string | | The `Prompt-Cache-Id` header of an earlier response, instead of the clip. Send exactly one of `prompt_audio` and `prompt_cache_id`. |
| `format` | `wav` \| `pcm` | `wav` | `wav`: 24 kHz mono PCM16 with a header. `pcm`: the same samples, raw, no header. |
| `response_format` | `wav` \| `pcm` | | OpenAI-compatible alias of `format`; it wins when both are sent. |
| `stream` | boolean | `false` | Send the audio as each chunk of the text is ready. See [Streaming](#streaming). |
| `seed` | integer, 0 to 2^62 | random | Sampling seed. With the same seed, text, clip and settings the audio is the same again. |
| `speed` | number, 0.25 to 4 | 1.0 | Speaking speed relative to the model's own pace. 0.5 is half as fast. |
| `decoder` | `"cfm"`, `"fast"` or `"contour"` | server `DECODER` (`cfm`) | Which flow decoder renders the mel. `cfm` is the 10-step CFM decoder (the reference). `fast` is the distilled 1-2 step decoder: about 3x faster end to end on a CPU (see Performance), same CER, speaker similarity and level in the scored test, DNSMOS -0.013 at 2 steps and -0.036 at 1 step, and no difference heard in a blind test. `fast` is `400` on a server that has no fast-decoder weights; `GET /health` says whether it has (`fast_decoder`). Known defect of `fast`: on some low voices it can render an octave too high in about 1 sentence in 5 (confirmed by ear). `contour` is EXPERIMENTAL: a contour head samples the pitch, voicing and energy movement of the sentence from its text (no speaker input) and a contour-following 2-step decoder renders it; see `contour_gain`, `contour_expressiveness`. In a blind test the default decoder was preferred (5 of 8), the contour at gain 1.5 was heard as slightly wider and at gain 2.5 as odd, so use it to explore, not as a replacement. `400` on a server without its weights (`GET /health` `contour_decoder`), with event tags, or with `prosody: false`. |
| `contour_gain` | number, 0 to 3 | 1 | `decoder: "contour"` only (`400` otherwise). Multiplies the sampled pitch movement (voiced frames, clamped to +-12 semitones). 0 flattens the pitch. |
| `contour_expressiveness` | number, 0 to 10 | none | `decoder: "contour"` only. Target spread of the pitch in semitones (standard deviation of the voiced pitch; a calm voice about 2-3, the dramatic narrator the head was trained on about 4.5-5). Omitted: the head chooses. |
| `flow_steps` | integer, 1 to 50 | 10 (`cfm`); 2 (`fast`) | Steps of the flow decoder. Time is linear in it; only 10 has been scored for the `cfm` decoder. With `decoder: "fast"` or `"contour"` it must be 1 or 2 (`400` otherwise), the two counts that were evaluated. |
| `prosody` | boolean | on | Sample the decoder's input features with ProsodyCFM. `true` is an error if the server's model has none. |
| `normalize_text` | boolean | on | Read out numbers, dates, money and symbols before synthesis (`100` becomes the words, not digits). |
| `normalize_loudness` | boolean | on | Level the speech to about -20 dBFS RMS. `false` gives the vocoder's own level (varies about 12 dB with the voice, clips for some). |
| `trim_edges` | boolean | on | Silence the pad frames before the first and after the last sound of every chunk. The decoder renders them as a noise floor whose level depends on the voice (the default female voice: about 31 dB under the speech, heard as a breath at the end of a chunk and made obvious by an SSML break). `false` gives the decoder's own output. |
| `dp_temperature` | number, 0 to 2 | 0.3 | Randomness of the durations of speech sounds. |
| `prosody_temperature` | number, 0 to 2 | 0.5 | Randomness of the ProsodyCFM pitch and energy features. |
| `prosody_strength` | number, 0 to 1 | 0.75 | How much ProsodyCFM detail to keep. 0 is the encoder's phone mean (same as `prosody=false`), 0.3–0.5 keeps intonation but closer to the phones. |
| `min_e_nucleus` | integer, 0 to 6 | 0 (off) | A floor, in frames of 20 ms (before the speed), for the sampled length of the vowel in syllables with `e` before `ng` or `k` (zeng, geng, seng, ceng, leng, zek ...). The duration sampler tends to shorten that `e` until it is heard as `i`; 3 fixes about two of three such cases for the words that really have `e` (geng, zeng, leng), 4 is stronger. Costs about one frame per such syllable and makes `heng` worse. Server default: env `MIN_E_NUCLEUS`. |
| `model`, `voice`, `language`, `prompt_text`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `pronunciation_fix`, ... | | | Accepted and ignored, so OpenAI and SoulX-Podcast clients work unchanged. The voice always comes from the clip, the front end is always Cantonese, and English words inside the text are read in English. |

### Response

`200` with the audio as the body: `Content-Type: audio/wav` (or `audio/pcm`), `Content-Disposition: attachment; filename="speech.wav"`.

| header | |
|---|---|
| `Prompt-Cache-Id` | The id of the voice, to send as `prompt_cache_id` later. Always present. |
| `X-TTS-Model` | The `model` you sent, echoed (`jyutvoice` by default). |
| `X-Audio-Duration` | Seconds of audio. Not streamed responses. |
| `X-Synthesis-Time` | Seconds the server took. Not streamed responses. |

### Examples

Say Jyutping you typed yourself (see [Jyutping input](#jyutping-input)):

```bash
curl -sS https://<your-host>/v1/audio/speech -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d "{\"input\": \"nei5 hou2，ngo5 hai2 dou6。\", \"input_type\": \"jyutping\", \"prompt_cache_id\": \"$VOICE\", \"seed\": 3}" -o hello.wav
```

Slower, with the voice from an earlier request:

```python
requests.post(f"{BASE}/v1/audio/speech", headers=H, json={"input": "慢慢講。", "prompt_cache_id": voice, "speed": 0.8})
```

## `POST /v1/text/jyutping`

Converts text to Jyutping **without making audio**: the readings are the ones the TTS would give the model (numbers and dates are read out first, the text is cut into words, which decides how polyphonic characters are read, and the colloquial corrections apply). Useful to check how a sentence will be read, and to correct a reading before speaking it.

Request body: `input` (required, up to 5000 characters) and `normalize_text` (default on). Same key and errors as the speech endpoint.

```bash
curl -sS https://<your-host>/v1/text/jyutping -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"input": "我喺Zoom開會，仲有5蚊。"}'
```

```json
{
  "input": "我喺Zoom開會，仲有5蚊。",
  "normalized_text": "我 喺 Zoom 開 會 ， 仲 有 五蚊 。",
  "jyutping": "ngo5 hai2 Zoom hoi1 wui5 , zung6 jau5 ng5 man1 .",
  "tokens": [
    {"text": "我", "kind": "zh", "jyutping": "ngo5"},
    {"text": "Zoom", "kind": "en", "jyutping": null},
    {"text": ",", "kind": "mark", "jyutping": null}
  ]
}
```

(`tokens` is shortened here: there is one entry for every character, word and mark.)

| field | meaning |
|---|---|
| `normalized_text` | The text after number reading-out and word segmentation (words separated by spaces): what the readings were made from. |
| `tokens[].kind` | `zh`: a Chinese character, with its `jyutping`. `en`: an English word, no Jyutping (the TTS reads it in English). `jyutping`: a syllable you typed, kept as written. `mark`: punctuation. |
| `jyutping` | All tokens as one line (syllables, English words, marks, separated by spaces). **Send it back as `input` of `/v1/audio/speech` to say exactly that**, and edit it first to change a reading. |

The reading of a word can differ from what you expect (here the segmenter cut `開會` into `開` and `會`, and `會` got `wui5`). Fix it by typing the syllables you want in `input` (below).

## `GET /` and `GET /health`

No key needed.

- `GET /` returns `{"name": "JyutVoice TTS API", "version": "1.0.0", "status": "running", "docs": "/docs"}`.
- `GET /health` returns `200` with `{"status": "healthy", "model_loaded": true, "device": "cpu", "duration_model": ..., "prosody": true, "fast_decoder": <bool>, "contour_decoder": <bool>, "decoder": "cfm", "cached_prompts": <n>, "version": ...}` (`fast_decoder`: the distilled decoder is loaded, so `decoder: "fast"` works; `decoder`: what a request without the field uses), and `503` while the models are loading (about a minute after start).
- `GET /docs` is the interactive OpenAPI page; `GET /openapi.json` is the schema.

## Input text

`input` is Cantonese text with English words or phrases inside it. What happens to it:

1. **Normalisation** (`normalize_text`): numbers, dates, times, money and symbols are read out as words (`5蚊` is read `五蚊`). Not every format is covered yet; check unusual ones with `/v1/text/jyutping`.
2. **Word segmentation**, which sets the reading of characters that have more than one.
3. **Reading**: Cantonese characters get their Jyutping with the colloquial corrections; English words are read by the English front end.
4. The model speaks the result. Punctuation (`，。？！`, commas, full stops) becomes pauses and phrasing.

### Jyutping input

You can type Jyutping where the reading matters: a **lower-case syllable followed by its tone digit 1 to 6, standing alone**, such as `nei5`, `gwok3`, `m4`. It is spoken as written and can be mixed with Chinese text and English:

```json
{"input": "我想講 nei5 hou2，同埋 go to Zoom"}
```

| `input_type` | behaviour |
|---|---|
| `auto` (default) | Syllables are recognised wherever they stand alone. Anything that is not a valid syllable stays what it was (an English word, a Chinese character). |
| `text` | Never look for syllables: `no1`, `man1`, `ok1` stay English. |
| `jyutping` | The input must be only syllables and punctuation. Any other word is a `400` that names it (for example "input_type is jyutping but 'hello' is not a Jyutping syllable..."). Use it to guard against typos. |

What counts as a syllable is a rule-based inventory of Cantonese initials, finals and tones, not a dictionary: tones 1, 3 and 6 only on syllables ending in p, t or k, and tokens that merely look like one (`mp3`, `ps5`, `wifi6`, `a4`) stay English. A syllable glued to other letters, digits or `-'/&$%` is not a syllable (`wi-fi6`, `nei5x`, `don't2`). Syllables separated only by white space form one run; the text between runs is normalised and segmented as usual, run by run, and syllables themselves are not normalised. Several syllables joined by single underscores (`e1_lan2`) are one word of several syllables: the phones of the syllables apart, but the word boundary labels (Begin..End) of a segmented word, so the prosody matches one word. Use it to pin the reading of a name or loanword (`Alan` reads English; `e1 lan2` reads two one-character words; `e1_lan2` reads one two-syllable word). Every part must be a syllable, or the span reads as before.

### SSML: pauses, speed, volume, pronunciation

`input` may be SSML, with or without a `<speak>` root. `input_type: auto` reads input that holds a `<speak>`, `<break>`, `<phoneme>`, `<prosody>`, `<say-as>` or `<sub>` element as SSML; `input_type: ssml` says so for input that has none of them (a bare `<p>…</p>`); `input_type: text` never does. A pause of one second, then half a second:

```json
{"input": "<speak>你好 <break time=\"1s\"/> 這是停頓一秒鐘後的語音。 <break time=\"500ms\"/> 這是停頓半秒鐘後的語音。</speak>"}
```

| element | what it does |
|---|---|
| `<break time="500ms"/>`, `time="1.5s"` | Silence of that length. `strength` instead of `time`: `none`, `x-weak` (0.1 s), `weak` (0.2 s), `medium` (0.4 s, also a bare `<break/>`), `strong` (0.7 s), `x-strong` (1 s). `time` wins when both are given. At most 10 s each and 60 s in all (`MAX_BREAK_SECONDS`, `MAX_TOTAL_BREAK_SECONDS`). A break at the start or the end of the document is kept. |
| `<prosody rate="slow">` | Speaking speed: `x-slow` 0.5, `slow` 0.75, `medium`, `fast` 1.25, `x-fast` 1.5 times; or `80%`, `+20%`, `-25%` or a factor such as `1.5`. Within 0.25 to 4 times. It multiplies the request's `speed`, which must stay within 0.25 to 4 together with it. |
| `<prosody volume="-6dB">` | Gain in dB (`+6dB`, `-3dB`, within 24 either way) or `x-soft` -12, `soft` -6, `medium`, `loud` +6, `x-loud` +12. Applied after the loudness levelling, and lowered rather than clipped when it would pass full scale. The levelled speech has little headroom (peaks sit around -1.7 dBFS in the voice and sentence measured), so a positive gain is mostly capped (`+6dB` measured +1.6 dB; `x-loud` the same): use negative gains to make a part quieter. |
| `<phoneme alphabet="jyutping" ph="zyu3 ji3">注意</phoneme>` | Says those syllables instead of the wrapped text. Whole Jyutping syllables only (`alphabet="cmu"`, `"pinyin"`, `"ipa"` and split initial/final forms are errors). They are read as typed [Jyutping](#jyutping-input). |
| `<sub alias="香港">HK</sub>` | Reads the alias instead of the text. |
| `<say-as interpret-as="digits">` | Every digit read on its own (`1234` is jat1 ji6 saam1 sei3). `telephone` is the same and also takes `+` (read 加), `-`, `(`, `)` and spaces. `cardinal` and `number` are the normal reading. Any other `interpret-as` (date, ordinal, characters, ...) is an error: write the date out (`2026年10月21日`) and normalisation reads it. |
| `<p>`, `<s>` | A sentence boundary: the text on either side is synthesised as separate sentences. |

Rules:

- `<prosody>` nests: rates multiply and gains add. A pause or a change of rate or volume ends a run of text; the runs are cut into sentences and chunks as usual and each is synthesised with its own rate and volume.
- Every other tag (`<emphasis>`, `<voice>`, `<lang>`, `<audio>`, `<mark>`, ...) and every other attribute (including `<prosody pitch>`, `range` and `contour`: the intonation is the model's own) is a `400` that names it, never silently ignored. `xml:lang` and the attributes of `<speak>` are ignored. DOCTYPE and entity declarations, malformed XML and elements nested more than 20 deep are a `400`.
- A pause is exact silence inserted after the audio of the text before it (or before the first audio); any pause the model itself leaves at the end of that text comes on top. Pauses do not change the speech: chunk *i* of the speech still uses `seed + i`, with or without breaks.
- It works with `stream: true`: the silence is sent as it comes. A document with nothing to say (only breaks, or only punctuation) is a `400`.
- `POST /v1/text/jyutping` takes SSML too and gives the readings of its speech (pauses, rates and volumes have no reading).
- SoulX-Podcast's `<phoneme>` also takes `cmu` and `pinyin`; this model has no phones for them, so only `jyutping` is read.

### Event tags: `<laugh>`, `<throat>`

A tag in plain text puts a short real sound at that place: `我今日去咗街市，<laugh> 買咗好多嘢。<throat>`. The sound is a real recording (from the model directory's `events/` library,
written by `scripts/build_event_library.py`), not something the model makes up: the text is cut at the tag, the speech around it is made as usual, and one event of that kind, chosen at
random by the request's `seed`, is put into the features of the chunk before the tag (a tag at the very start goes ahead of the first chunk). Tags are not read as text, never reach the
text front end, and do not work inside SSML. The five names the text encoder knows (`laugh`, `breath`, `cough`, `throat`, `cry`) are recognised; a tag whose sound the server does not have
is a 400 that lists the sounds it has (a server without an `events/` directory has none). A text of tags alone is refused: a tag needs speech next to it. Which sounds exist and why
only those: `docs/control-tags.md`, section 6.2.

### Long text

Text is cut at sentence ends (`。！？!?；;…`, line breaks, a full stop before a space), and sentences are packed into chunks of at most 100 characters (`MAX_CHUNK_CHARS`). Every chunk is one synthesis and one streamed piece; a chunk is cut again at word breaks if it exceeds the text encoder's token limit. A stretch of text with no word break that is still too long gives a `400` that tells you to add punctuation or spaces. Chunk *i* uses `seed + i`.

Text with nothing to read (only symbols or spaces) is a `400`.

## Voices

The voice is the **speaker x-vector of the reference clip** you send: only that is taken from it, so no transcript is needed (`prompt_text` is ignored) and the words in the clip do not matter. What matters is that the clip is clear speech of one speaker.

`prompt_audio` is the base64 of an audio file, raw or as a `data:audio/wav;base64,...` URI:

- Formats: wav, flac, ogg, mp3 and others the server's ffmpeg can decode (m4a, ...). Lossless files give exactly the voice of the wav; lossy ones work but move the x-vector a little.
- At least **0.5 s** long; only the first **30 s** are used. At most 20 MB decoded.
- A `file://` URI is accepted only for files under the server's `PROMPT_AUDIO_ROOT` (unset by default: not accepted). Send base64.

**Voice cache.** The server keeps the speaker of the last 64 clips (`PROMPT_CACHE_SIZE`): each clip is stored by content hash in `PROMPT_CACHE_DIR` (`/tmp/jyutvoice-prompts`), so ids survive process restarts. Every response has the clip's id in `Prompt-Cache-Id`; later requests may send `prompt_cache_id` instead of `prompt_audio`, which saves uploading the clip and computing its x-vector. The id is derived from the clip's bytes, so the same clip always has the same id. An id the server no longer has is **`404`**: send the clip again. Container-local `/tmp` is lost on recreate: mount a volume on `PROMPT_CACHE_DIR` to keep it.

## Output

- **wav** (default): 24 kHz, mono, 16-bit PCM, with a 44-byte header. **pcm**: the same samples without a header (play as signed 16-bit little-endian, mono, 24000 Hz).
- **Loudness**: unless `normalize_loudness=false`, the speech is levelled to about -20 dBFS RMS with **one gain per request**, taken from its first chunk, so chunks keep their level relative to each other; the gain is lowered if a chunk would pass 0.99.
- **Chunk edges**: unless `trim_edges=false`, the frames of the pad and punctuation tokens before the first and after the last sound are silenced (30 ms fade out, 10 ms fade in) when they are more than 15 dB under the chunk's loudest frame; the frames of every phone, however quiet, and the natural decay of the last sound are kept. The silenced frames stay in the audio, so a chunk keeps its length: the pause after it is the model's own pad (random, up to about 0.4 s), now silent, plus any `<break>`. The loudness gain is taken from the trimmed chunk, so for a voice whose noise floor used to count as speech (the default female voice) the output is about 0.9 dB quieter than before the trim.
- **Seeds**: `seed` fixes the durations, the ProsodyCFM sampling and the vocoder noise. The flow decoder's own noise is a fixed buffer, so it does not change with the seed. The same seed, text, clip and settings give the same audio on the same server (and the streamed audio equals the non-streamed one). Without `seed` every request differs a little.
- **Pace**: the model's own pace is set server-side (`LENGTH_SCALE`, default 1.1); `speed` is relative to it.

### Streaming

`stream: true` returns the response chunked, sending each piece of the text as soon as it is synthesised, so playback can start after the first chunk (about 5 s of waiting for a 100-character chunk on the reference CPU setup; a smaller `MAX_CHUNK_CHARS` on the server starts earlier). Notes:

- Streamed responses have no `X-Audio-Duration` or `X-Synthesis-Time`; `Prompt-Cache-Id` is there.
- A streamed **wav** starts with a header whose length fields are placeholders (`0xFFFFFFFF`), as is usual for chunked audio. Most players accept it; strict readers do not. **Use `format: "pcm"` for streaming** and wrap it yourself if you need a file:

```python
import wave, requests

r = requests.post(f"{BASE}/v1/audio/speech", headers=H, stream=True, timeout=300,
                  json={"input": long_text, "prompt_cache_id": voice, "format": "pcm", "stream": True})
r.raise_for_status()
with wave.open("long.wav", "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
    rest = b""
    for piece in r.iter_content(chunk_size=None):   # play or forward each piece as it arrives
        data = rest + piece
        cut = len(data) - len(data) % 2              # whole 16-bit samples only
        w.writeframes(data[:cut])
        rest = data[cut:]                            # a half sample waits for the next piece
```

(The network may split the audio anywhere, also in the middle of a 16-bit sample, which is why the example holds an odd trailing byte back.)

- Errors in the request itself (key, clip, text, unknown voice id) are found before the first byte and are proper status codes. An error **while** synthesising, after the stream has started, cannot change the status (it is already `200`): the server logs it and the stream simply **ends early, with no error marker**. A clip that is shorter than the text implies is the only sign.

## Errors

Errors are JSON. Most are FastAPI's `{"detail": "<message>"}`; some (413, unexpected failures) are `{"error": "<Name>", "message": "<text>"}`. Read the message: it says what to change.

| status | when |
|---|---|
| `400` | The request cannot be served: `prompt_audio` is not valid base64 or not decodable audio, is empty, under 0.5 s, or over the size limit; both or neither of `prompt_audio` and `prompt_cache_id`; `input` over the limit or with nothing to read; `input_type: jyutping` with a word that is not a syllable; SSML that is malformed or uses a tag, attribute or value that is not supported (the message names it); a stretch of text too long for the model with no word break; `prosody: true` on a model exported without it. |
| `401` | Missing or wrong API key. |
| `404` | `prompt_cache_id` is not in the server's cache: send `prompt_audio` again. |
| `413` | The request body is larger than 40 MB (`MAX_REQUEST_BYTES`). |
| `422` | A field fails validation (wrong type, out of range, an empty `input`, an `input_type` or `format` that is not one of the listed values). The body lists the fields. |
| `500` | Anything else; the message is in the body and in the server log. |
| `503` | `/health` only: models not loaded yet. |

## Limits

| limit | value | setting |
|---|---|---|
| Text | 5000 characters per request | `MAX_INPUT_CHARS` |
| Characters per synthesis chunk | 100 | `MAX_CHUNK_CHARS` |
| SSML `<break>` | 10 s each, 60 s per request | `MAX_BREAK_SECONDS`, `MAX_TOTAL_BREAK_SECONDS` |
| Reference clip | 0.5 to 30 s used, 20 MB decoded | `PROMPT_MIN_SECONDS`, `PROMPT_MAX_SECONDS`, `MAX_PROMPT_BYTES` |
| Request body | 40 MB | `MAX_REQUEST_BYTES` |
| Cached voices | 64 | `PROMPT_CACHE_SIZE` |
| Concurrency | one synthesis at a time | |

**Concurrency**: the server synthesises one request at a time. A second request waits for the first (its latency includes the wait); `/health` stays responsive. There is no queue limit or `429`, so for many callers put a queue in front or run more instances.

## Speed

Measured on a 12-thread desktop CPU with 6 PyTorch threads, shared with other work (the numbers move with the sentence and the load):

- Real-time factor 0.75 to 1.15 at the default 10 flow steps: a 6.5 s sentence takes roughly 5 to 7.5 s to make, and 0.45 at 5 steps (`flow_steps: 5`, which has not been scored for quality). These figures were taken before the flow decoder's attention mask was left out; that change gives the same audio bit for bit and makes the decoder 1.1 to 1.2 times faster.
- The flow decoder takes about 80% of the time and the vocoder 15 to 20%; the text front end takes about 10 ms and the acoustic ONNX models a few tens of ms per sentence.
- The cost grows faster than the length of one chunk (attention), which is one reason text is cut into chunks of at most 100 characters.

What helps a client:

- Use **`stream: true` with `format: "pcm"`** for anything longer than a sentence, so playback starts after the first chunk.
- Send **`prompt_cache_id`** after the first request of a voice.
- Keep each request to what you will play next rather than a whole document; a failed or abandoned request still ties up the server until it finishes.
- `decoder: "fast"` is the speed dial that was scored: on the blackbox CPU (8 threads, about 4.5 s of audio per sentence, not an idle machine) a sentence took 3.75 s with `cfm` at 10 steps (real-time factor 0.84), 1.27 s with `fast` at 2 steps (0.28) and 1.19 s at 1 step (0.27); the vocoder is then about 0.9 s of that, so fewer steps gain little more. `flow_steps` on the `cfm` decoder is a linear but unscored dial (quality was only measured at 10).

## Settings (server-side)

These are environment variables of whoever runs the server; they decide the defaults and limits above. The ones a caller most often asks about:

| variable | default | meaning |
|---|---|---|
| `FLOW_STEPS` | 10 | default `flow_steps` of the `cfm` decoder |
| `DECODER`, `FAST_FLOW_STEPS` | cfm, 2 | the decoder of a request without `decoder`; the step count of `fast` (1 or 2) |
| `CONTOUR_HEAD`, `CONTOUR_STUDENT` | empty | the experimental contour decoder: the ProsodyCFM checkpoint with the contour head (empty: `<PRETRAINED_DIR>/contour_head.pt`) and the directory with `student_estimator.pt` and `contour_proj.pt` (empty: `<PRETRAINED_DIR>/contour_student`). Both must exist, or the option is not offered; a path set explicitly that does not exist, or `DECODER=contour` without them, stops the server at start. About 300 MB more memory. |
| `FLOW_STUDENT` | empty | weights of the fast decoder (`student_estimator.pt`); empty means `<PRETRAINED_DIR>/flow_student.pt` if it exists, else the option is not offered. Costs one more copy of the estimator in memory (about 300 MB). A path that does not exist, or `DECODER=fast` without weights, stops the server at start. |
| `LENGTH_SCALE` | 1.1 | the model's own pace (`speed` is relative to it) |
| `DP_TEMPERATURE`, `PROSODY_TEMPERATURE` | 0.3, 0.5 | defaults of the two temperatures |
| `TEXT_NORMALIZE` | true | default `normalize_text` |
| `NORMALIZE_LOUDNESS`, `OUTPUT_LEVEL_DBFS` | true, -20 | levelling |
| `TRIM_EDGES` | true | default `trim_edges` |
| `MAX_INPUT_CHARS`, `MAX_CHUNK_CHARS` | 5000, 100 | text limits |
| `MAX_BREAK_SECONDS`, `MAX_TOTAL_BREAK_SECONDS` | 10, 60 | longest SSML `<break>`, and all breaks of a request |
| `TORCH_NUM_THREADS`, `ONNX_NUM_THREADS` | 0 (all cores), 2 | CPU threads |
| `API_KEY`, `REQUIRE_API_KEY` | | the key; the server refuses to start without a real one unless `REQUIRE_API_KEY=false` |
| `CORS_ALLOWED_ORIGINS` | empty (off) | comma-separated origins allowed to call from a browser; exposed headers are `Prompt-Cache-Id`, `X-Audio-Duration`, `X-TTS-Model` |
| `PROMPT_AUDIO_ROOT` | unset | folder from which `file://` clips are accepted |
| `WARMUP` | true | synthesise once at start |

The complete list with defaults is in `config.py` (this folder); `docker/.env.example` has the ones docker compose passes on.

## Compatibility

`/v1/audio/speech` accepts the request shape of OpenAI's text-to-speech endpoint and of the SoulX-Podcast API (same fields, Bearer key, `Prompt-Cache-Id` voice cache, `wav`/`pcm`, streaming), so a client written for either can point at this server, with two differences: the voice comes from `prompt_audio` (base64) and not from a named `voice`, and `stream` defaults to **`false`** here (SoulX-Podcast defaults it to true). The multi-speaker, voice-conversion and task-queue endpoints of the SoulX-Podcast API do not exist here. `/v1/text/jyutping` and `input_type` are additions of this API. SoulX-Podcast's SSML (`<phoneme>` inside an optional `<speak>`) is read here with the same syntax, for the `jyutping` alphabet only, and extended with `<break>`, `<prosody>`, `<sub>`, `<say-as>`, `<p>` and `<s>` (see [SSML](#ssml-pauses-speed-volume-pronunciation)); `pronunciation_fix` is accepted and ignored.
