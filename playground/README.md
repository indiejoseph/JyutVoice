# JyutVoice playground

A web page for trying the [JyutVoice API](../api/README.md): type Cantonese (with English words in it), pick or upload a reference voice, listen, download, copy the `curl`
call. It looks and works like the SoulX-Podcast playground, adapted to this model: the reference clip needs **no transcript** (only its voice print is used), and the settings
are this model's (seed, speed, flow steps, duration and prosody noise, ProsodyCFM, text normalisation).

```
browser  ->  playground/server.py  ->  JyutVoice API  (POST /v1/audio/speech and /v1/text/jyutping, Bearer key)
             (holds the key, no login)
```

`server.py` is a standard-library proxy: the browser never sees the API key. It also turns the preset voices into reference clips, cuts `[S1]… [S2]…` dialogues into turns
(one API call per turn, joined with 0.25 s of silence; `extra_voices` in the request gives a speaker its own voice, the page does not use it), draws a seed when the page sends none and returns it in `X-Seed` ("Keep seed" in the page reuses it), and relays streams.

## Run

With the API already running on `127.0.0.1:8000` (see `docker/`):

```bash
JYUTVOICE_API_KEY=... python playground/server.py        # http://127.0.0.1:8898
```

or in Docker, reusing the key in `docker/.env` (run from the repository root):

```bash
docker compose -f docker/docker-compose.yml up -d --build                               # the API, once
docker compose -f playground/docker-compose.yml --env-file docker/.env up -d --build    # the playground
```

The compose file joins the network `jyutvoice_default` that the API's project creates and talks to `http://jyutvoice-api:8000`.

| variable | default | |
|---|---|---|
| `JYUTVOICE_URL` | `http://127.0.0.1:8000` | where the proxy reaches the API |
| `JYUTVOICE_API_KEY` | empty | Bearer key; empty sends no `Authorization` header (an API started with `REQUIRE_API_KEY=false`) |
| `JYUTVOICE_PUBLIC_URL` | `JYUTVOICE_URL` | the address the page's cURL example shows |
| `HOST`, `PORT` | `127.0.0.1`, `8898` | where the playground listens (compose publishes on `127.0.0.1:${PLAYGROUND_PORT:-8898}`; `PLAYGROUND_BIND_HOST` changes the address) |
| `MAX_BODY_BYTES` | 60 MB | request limit of the proxy (a dialogue can carry four uploaded clips) |

**Security:** whoever can reach the playground can synthesise with the key it holds, and it has no login. Keep it on localhost, or behind a login or a private network.

## What the page does

- **Voices:** preset voices, or upload any clip. `voices.local/` (git-ignored; same layout as `voices/`, an optional `note` per entry) is listed first and a voice there replaces a shipped one with the same id: put clips of
  corpus speakers there. The four shipped clips (`voices/`, Mozilla Common Voice Cantonese, CC0; source of each in `voices/voices.json`) sound slow and pausey with this model because their x-vectors are unlike the training voices;
  the pacing follows the clip's x-vector, so the same applies to many uploads. Upload any clip
  (wav, flac, ogg, mp3, m4a; at least 0.5 s, the first 30 s are used).
- **Dialogue markers:** the page has no multi-speaker controls. Text with `[S1]… [S2]…` markers is still cut into turns by the proxy and made in the one chosen voice (the markers are not read
  aloud); `extra_voices` in a `POST /api/synthesize` body gives a speaker its own voice (`{"2": {"voice_id": "yue-high-1"}}` or `{"2": {"prompt_audio": "data:..."}}`).
- **Advanced:** an empty box means the server's default; only filled boxes are sent. Streaming plays the pieces as the API finishes them (the API makes one chunk of up to 100
  characters at a time, so a short text arrives all at once).
- **Jyutping given to the model:** pressing Generate also asks the API for the readings of the text (`POST /v1/text/jyutping`, through the proxy's `POST /api/jyutping`) and shows them in a card
  under the status line, while the audio is being made: each character with the syllable the text front end chose, English words marked `EN` (they have no Jyutping, the model reads
  them with English phones), typed Jyutping marked as typed, the text after normalisation (numbers and dates read out, the cut into words), and a plain Jyutping line with a "Copy Jyutping"
  button. A dialogue shows one block per turn. If the readings cannot be fetched the card says so and the
  audio is made anyway.
- **Correct the readings first:** "To Jyutping" converts the text and fills an editable Jyutping box (one line per turn, `[S1]` markers for dialogues). Edit the syllables, tick "Speak from
  this Jyutping box", and Generate speaks the box instead of the text. Pure syllable/mark lines are sent with `input_type: jyutping` (a bad syllable is reported naming it); lines with other
  words go as `input_type: auto` (typed syllables still as written, English in English). Editing the text unticks the box, since its content is then stale; the API-call dialog shows the same
  input the voice will get.
- **SSML:** type or paste SSML and press Generate; nothing else changes (`input_type: auto` detects it). The buttons under the text box fill in examples: "SSML: pauses" (a second, then half a second), "SSML: break in text" (a lone `<break>` between two sentences, no `<speak>` wrapper needed), "SSML: speed & volume"
  (`<prosody rate>` and `volume`) and "SSML: pronunciation" (`<phoneme>`, `<say-as>`, `<sub>`). Anything the API does not support comes back as an error naming the tag. What each element does: [../api/API.md](../api/API.md#ssml-pauses-speed-volume-pronunciation).
  The Jyutping card shows the readings of the speech only (a pause or a rate has none), so "Speak from this Jyutping box" speaks the words without them. The examples live in `index.html`; `tests/test_playground.py` checks that each is valid for the API's parser.
- **Event tags:** "Event: laugh" and "Event: throat clear" fill in text with `<laugh>` / `<throat>`: the API puts a real recorded sound at the tag (plain text, not SSML; a tag the server has no sound for is a 400 that lists the sounds it has). Laugh is the reliable one, throat clear works about four times in ten. See [../api/API.md](../api/API.md#event-tags-laugh-throat).
- **After a take:** time, audio length, real-time factor, seed (with "Keep seed"), download as WAV.

## Files

`server.py` (proxy; `make_server()` is what the tests start), `index.html` (the page, no build step), `voices/` (preset clips and `voices.json`), `Dockerfile`, `docker-compose.yml`.
Tests: `python -m pytest tests/test_playground.py` (a stub API, no models); the page itself was driven in a headless browser against the real API (synthesis, streaming, dialogue,
upload, errors, the cURL dialog).
