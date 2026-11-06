# Decisions, negative results and known issues

Read this before proposing an experiment. Most entries cost days; the evidence is in the numbers given and in `git log`. **Do not re-run a rejected idea unless something it depended on has changed.**

## Known problems (parked on purpose)

### English words in code-mixed speech: `Zoom`, `interview` (reported 2026-10-21)

- **What the maintainer hears:** `Zoom` sounds like "drone", and `interview` carries wrong stress.
- **What was measured:** ASR recognises English words in the code-mixed set 97-99% of the time, so they are intelligible; the defect is in sound quality and stress, which ASR cannot rate.
  For `Zoom` the model gives the consonants z and m about 1 frame (20 ms) where the aligned reference has 2-3 frames; English phone timing and stress are thinly trained
  (the MCE corpus is volunteers reading, 27.6 h).
- **Decision (the maintainer's reasoning):** Hong Kong speakers do **not** use a native English accent when they code-mix, so *native English recordings are not assumed to be the
  fix* and may even pull the wrong way. Mark it a known problem; **do not start** native-English data, a 2-frame duration floor, or stress work unless the maintainer reopens it.
- If reopened, first ask what accent they want, then collect examples of how Hong Kong speakers say these words (the MCE clips themselves are the closest evidence).

### Reference clips outside the training voices, and no decoder prompt (found 2026-10-21, after the maintainer said the playground's prosody was worse than the demos)

Same 20 held-out sentences, same seeds, one model (the English-capable one), only the voice or the prompt changed (`tmp/proso_diag` while it lasted; the numbers are in `docs/evaluation.md`-style terms):

- **The speaker x-vector drives pacing and pauses, not only timbre**, because the encoder, the duration sampler and ProsodyCFM are all conditioned on it. Clips of corpus speakers (the teacher's prompt clips) give length ratio
  0.88-1.02 against the teacher and almost no pause of 0.3 s or more. The four Common Voice clips first shipped as playground presets (read speech from volunteers, other recording conditions) gave ratios 0.97 / 1.16 / 1.24 / 1.64,
  1.5-3.2 pauses >= 0.3 s per clip, pauses up to 3 s, and for `yue-low-2` a monotone voice (pitch spread 2.1 semitones against 3.6-4.1). **Any uploaded clip that does not look like a corpus speaker can do this.** The playground
  therefore lists clips from `playground/voices.local/` first (git-ignored; the demo voices).
- Taking the *prosody stages'* speaker vector from a well-behaved corpus speaker and only the flow decoder's from the clip (a possible decoupling, not implemented in the API) restores pace and pauses (ratio 0.90, 0.85 long pauses per
  clip) but not the pitch spread of that voice (2.2): the flat pitch comes from the decoder and that voice. Not listened to by the maintainer yet.
- **The ONNX/API path gives the flow decoder no clip prompt, the demos had one.** With the same seeds the prompt leaves durations unchanged and makes the pitch smoother and wider: frame-to-frame pitch change 0.16 -> 0.13 (English model)
  and 0.16 -> 0.11 (Cantonese-only best) semitones per 10 ms, teacher 0.12; spread 3.62 -> 3.82 and 3.53 -> 3.80, teacher 4.14; pauses of 0.3 s or more per clip 0.35 -> 0.10 and 0.70 -> 0.45. Descriptive numbers: the maintainer's ears decide.
  Adding the prompt to the API needs the speech tokenizer and the flow encoder at inference (a few seconds per new clip, cached with the voice) and makes the decoder run on the prompt's frames too (about +80% decoder time for a 4 s prompt and a 5 s
  sentence). Not done; ask before doing it.
- The English-capable model at `length_scale` 1.0 speaks 10% faster than the teacher (4.62 vs 4.19 syllables/s); the API default is now 1.1 (0.99).
- **Without the decoder prompt the output is too loud, and clipped for some voices (found 2026-10-21).** One sentence, seed 1, API settings, HiFT limiter (`audio_limit` 0.99) switched off to see the true level:
  speech RMS of the no-prompt render against the clip's own level (dBFS): demo-1 -9.8 vs -21.9, demo-2 -15.4 vs -26.8, demo-3 -16.8 vs -20.7, demo-4 -16.5 vs -22.5, `yue-high-1` -12.5 vs -18.1, `yue-high-2` -15.7 vs -17.7,
  `yue-low-1` -20.2 vs -25.6, `yue-low-2` -21.7 vs -19.8. So the level swings 12 dB with the voice, and peaks reach +1.8 to +3.8 dBFS for demo-1, `yue-high-1` and `yue-low-1`, which the limiter flattens (0.17% of the samples of a demo-1
  render sit at the ceiling). With the prompt the level follows the clip (within 1-2 dB, `yue-high-1` +4) and nothing clips. The high band (4-12 kHz) is also 4-13 dB hotter without the prompt, so the no-prompt voice is brighter and
  a gain alone will not make the two alike. Levelling the output (limiter off, a fixed gain per request, not per chunk, or the steps between streamed chunks are audible) removes the clipping and the loudness gap; the prompt is what fixes the tone.
  **Done (2026-10-21):** the API levels each request to -20 dBFS speech RMS (`NORMALIZE_LOUDNESS`, `OUTPUT_LEVEL_DBFS`, request field `normalize_loudness`; see inference-and-api.md). Listening check by the maintainer on demo-1, seeds 1-3:
  the no-prompt render scaled to the prompted level sounds like the prompted render, so for demo-1 loudness was the only audible gap (other voices not compared).
- **A "slow" voice is not a sample-rate bug** (checked): the same clip sent at 16, 22.05, 24, 44.1 and 48 kHz gives the same output length (5.52-5.58 s for one sentence); only a band-limited or heavily compressed
  copy moves it (8 kHz 5.96 s, 32 kbps Opus 6.34 s), because that changes the x-vector. Pace per clip (three sentences, API default, speech syllables per second including pauses; pauses >= 0.3 s in brackets;
  teacher 4.19): corpus clips 4.09-4.39 (0-1), `yue-high-1` 4.47 (3), `yue-high-2` 3.68 (3), `yue-low-1` 3.53 (6), `yue-low-2` 2.11 (8). `speed` 1.1 adds about 10% but removes no pause. The remedy that fits is the
  prosody/timbre decoupling above (not implemented).

### Text normalisation gaps (measured 2026-10-21 on the API image, whole-sentence fork normaliser; not fixed)

Found by running the test inputs of a sibling Cantonese TTS service's normaliser through `normalize_text`. Nothing was changed: the model was trained on text produced by this front end, so each fix needs a check against the training text first.

- Plain digits before a unit: `100蚊` -> `一零零蚊` (`100元` and `100塊` are right); phone numbers `9876 5432` -> two cardinals (`九千八百七十六 五千四百三十二`), and `9876-5432` reads the hyphen as `減`.
- A unit written after an amount is said twice: `$100蚊` -> `一百蚊蚊`; `HK$100元` -> `HK十蚊零元` (garbled); `HK$100` keeps the letters `HK`.
- Fractions: `1/2` -> `二分之一` (Cantonese says `二分一`); names and ratios are read as fractions (`7/11` -> `十一分之七`, `24/7`, `50/50` -> `五十分之五十`); `10/21` becomes a date.
- `H:MM:SS` drops the minutes when they are `00` (`12:00:30` -> `十二點三十秒`).
- Right already: `$100`, `$1,250`, `€20`, `£5`, `￥100`, `$13.5`, `20%`, `3.5%`, `10:30`, `9:00`, `2024年10月21日`, `3.14`, the sentence around a symbol (`係 哋 噉 啊` untouched).
- Symbols or digits only go to the Cantonese graph when the sentence has a Chinese character; a bare `$13.5` or `HKD100` goes to the English normaliser (`thirteen point five dollars`).

### Other open items

- The English-capable pipeline is **not** designated "best": `checkpoints/best/` still holds the Cantonese-only best, and the newer pipeline costs about +1 point adjusted Cantonese SER
  (see [evaluation.md](evaluation.md)). Listening confirmation of the new pipeline is the maintainer's call.
- The MCE corpus has no license; trained models derived from it are for internal use until that is settled.
- zoengjyutgaai rows: 142 clips appear twice in the source (same id, identical text and duration, all in seoiwuzyun part 3); they were left in. The speaker is one actor, so a model trained on it
  alone would have one voice; the variant keeps the encoder frozen and mixes other speakers' rows, but the single x-vector can still tie the style to one voice (listen with other voices). **The validation rows are a random 5% of the rows (`dataset_valid_ratio`, `train_test_split`), not held-out episodes** (the `episode` column is stored but unused), so for the zoengjyutgaai part the validation loss only shows generalisation to neighbouring lines of episodes already trained on and cannot show memorisation of the stories; the 60 conversational test sentences are the only out-of-domain check so far. A real test would hold out a whole work (for example the Mao biography, 5.9 h) from training.
- The sampler renders about 10% short unless `length_scale` 1.1 is used, and sampler selection is noisy (see training facts).
- `！` and `？` are barely trained (see text-frontend.md).
- The ONNX / API / Docker / playground / docs work is committed and pushed on branch `prosody-cfm` (4 commits on top of `a78a9cf`; `origin/prosody-cfm` was at `fa74adc` on 2026-10-21). Branch `dur` is 6 commits ahead of `origin/dur`, deliberately not pushed. Nothing is pushed until the maintainer says so.
- **Semantic prosody** (the model does not know what the words mean; the redesign keeps the phone encoder as it is and lets semantic features condition the prosody stages) lives on branch `semantic-prosody`, started from the tip of `prosody-cfm`.
  The data pipeline, semantic stream, control channels, trainer flags and evaluation script are written and tested; **nothing is trained on real data yet** and the duration sampler, ONNX path and API do not use it. See [semantic-prosody.md](semantic-prosody.md).
- `tests/test_number_utils.py` is stale (11 failures also on a clean checkout of the base commit) and is deselected in the standard run.
- **Faster flow decoder: a 1-step MeanFlow estimator in place of CosyVoice2's CFM (proposed 2026-11-05, NOT run). Speed is wanted, not only quality.** On a CPU the flow decoder and HiFT take nearly all the time
  (see [inference-and-api.md](inference-and-api.md)), so this is where the speed is. What was established (comparison of the SoulX-Podcast flow with the one used here, weights loaded on CPU):
  - SoulX's flow stage is CosyVoice2's `CausalMaskedDiffWithXvec` + `CausalConditionalCFM` (6561 tokens at 25 Hz, 2 mel frames per token, speaker affine 192 -> 80, cosine time schedule, CFG 0.7); it adds a 15-step default
    and an optional MeanFlow path (an end-time input `r`, no CFG, 1 step).
  - SoulX's HiFT weights are bit-identical to `pretrained_models/hift.pt` (328 of 328 tensors), so a swap gains nothing in the vocoder.
  - The MeanFlow flow weights that SoulX deploys (the converted Chatterbox `s3gen_meanflow`) have the same tensor names and shapes as `pretrained_models/flow_decoder.pt`, plus one extra `time_embed_mixer.weight`; values are
    nearly equal (estimator median cosine 1.000, minimum 0.95; flow encoder minimum 0.994 over 209 tensors). It was derived from CosyVoice2's flow, so the `decoder_h` space this repo predicts is very likely compatible
    and the text side (encoder, duration sampler, ProsodyCFM) would not need retraining. **Not tested**: close weights do not guarantee the same behaviour on this repo's `decoder_h`.
  - Nothing in it is Cantonese-specific: SoulX's Cantonese work is a LoRA on its LLM, the flow is untouched. So the expected gain is speed only. The comparison could not include SoulX's own release flow (not on the
    development machine; downloading third-party weights needs the maintainer's go-ahead).
  - Expected size: SoulX measured flow + HiFT at 374 ms (MeanFlow, 1 step) against 1070 ms (CFM, 4 steps) on an RTX 3090. On the CPU API one CFM step costs 2 estimator passes (CFG batch of 2) and a MeanFlow step 1;
    from the measured real-time factors (0.75-1.15 at 10 steps, about 0.45 at 5, before the attention-mask change) the fixed cost is small, so flow + HiFT could be roughly 4 times faster with HiFT then about 80% of the
    time. This is an estimate, not a measurement.
  - Known costs from SoulX's own notes: the output is about 1.5 dB hotter, peaks are less even (4.6 dB spread against 2.1 dB across turns, near clipping at 1 step), speaker similarity was never measured, and at 4 steps
    its output matches CFM in level but is only 1.3 times faster, so the gain is the single step. The API's level normalisation (to -20 dBFS speech RMS) should absorb most of the loudness difference (not tested here).
  - **Experiment to run** (the plan; needs a GPU or CPU and the ASR service for scoring): (1) port the time mixer and the `r` input into `jyutvoice/flow/decoder.py` (about 20 lines) and load the MeanFlow estimator
    behind a flag, the CFM path untouched; (2) render the same `decoder_h` for one fixed sentence set and voices at CFM-10 (today), **CFM-5 (never scored for quality; the cheap baseline MeanFlow has to beat)**, MeanFlow-1 and
    MeanFlow-4; (3) compare syllable error rate with the R8 ASR, CAMPPlus similarity to the reference, level and peak, the end-of-chunk tail (see below), and wall time per sentence on the CPU API; (4) the maintainer listens
    to paired renders. **Gate:** syllable error within about 0.3 points of CFM-10, speaker similarity not lower than CFM-5, no new clipping, and a speed-up large enough to matter (at least 2 times on flow + HiFT).
  - Before shipping anything from it: check the license of the Chatterbox weights (not checked), and re-export the ONNX decoder if the decoder is ever moved into the ONNX path (today it runs in PyTorch).
  - Related: it does not touch prosody (the problems in [semantic-prosody.md](semantic-prosody.md)) or the decoder prompt; HiFT becomes the next bottleneck.

## Decisions and negative results

| topic | outcome | evidence / reason |
|---|---|---|
| Blank tokens | **Keep.** Removing them hurts. | no-blank model: syllable error 8.7% vs 4.0% with blanks (`yue_encoder_noblank.yaml`) |
| Regression duration predictor | Replaced by the flow sampler. | with `ceil` the speech is 18-25% too slow, ratio 1.216 vs teacher, 43% within +-20%, no long pauses ever |
| Distilling teacher durations into the *regression* predictor | No gain. | tried on teacher rows; still deterministic, still too slow, same missing pauses |
| Flow duration sampler | **Shipped**, with split noise (0.3 phones/blanks, 1.0 pause tokens) and cumulative rounding. | matches the teacher's pacing and pauses (length ratio about 0.97, SER 3.74% in the first study); a single global temperature either kills pauses or garbles phones |
| Pause-aware MAS (`pause_bonus` 10) | **Shipped.** | sends about 94% of long silences to pause tokens at negligible prior cost |
| `infer_cfg_scale` of the sampler | Must be 0. | class default 1.5 stretches lengths by 57% |
| ProsodyCFM (frame-level CFM) | **Shipped** (the encoder mean over-smooths: 65-75% of variance, 12% less movement per frame). | one sample at temperature 0.5 matches real roughness (delta ratio 0.93-0.99) |
| ProsodyCFM guidance | Off (cfg 0). | cfg 0.5 raised the std ratio to 1.13 and lowered R2 |
| ProsodyCFM training mix | corpus + teacher rows ("mix1"), noise 0.5. | preferred by ear; teacher-only copies the teacher's reduced readings (+28-35 syllable errors per 2,462); corpus-only loses the phrase pitch decline and reset; the mix costs about +13 |
| Punctuation-aware ProsodyCFM (`use_mark`) | **Failed** (2026-10-21); the mix model stays best. | it did not fix `！`/`？` behaviour |
| BERT features | Built, wired, **off**. | no measurable gain in any comparison (`bert_dim: 0` everywhere) |
| Segmentation (`pydips`) | Matters through readings only; the model itself ignores word boundaries. | flattening `word_pos` changed nothing; one character per word changed 3.3% of readings and doubled the error rate |
| Per-character reading overrides | Kept, tiny effect. | only a handful of characters pass the agreement filter |
| Colloquial reading rules | Kept, small effect. | 0.16% of teacher syllables, 0.5% of real-speech syllables |
| Particle masking in the sampler loss (`teacher_flowdp_masked_cpu.yaml`) | No global effect. | measured; run-to-run variance of the sampler is larger than the difference |
| 噉 vs 咁 | Not a teacher problem. | investigated earlier; the teacher does not confuse them |
| Decoder prompt (clip fed to the flow decoder as `prompt_feat`/`prompt_h`) | Raises speaker similarity (CAMPPlus 0.78 -> 0.82, ECAPA 0.58 -> 0.67) but **not in the ONNX/API path**. | needs the CosyVoice speech tokenizer and flow encoder at inference |
| English stress rule for unknown names (primary on first vowel) | Kept as a *name-only* rule. | not general: Japan, Macau, Berlin, Chanel, Toyota, Nintendo, IKEA stress later |
| English stress encoded in Cantonese tone ids | **Bug, fixed.** Stress now has its own ids 7-10. | made `Google` stressed on "gle" |
| Pitch deficit vs the teacher | **Not evidenced.** | the apparent gap was a voice confound (the same model across five speakers spans 2.4-4.9 st) |
| Mandarin | Dropped from scope (2026-10). Focus is Cantonese + English. | `mandarin/` code stays but is unused |
| Teacher for English / code-mixing | The Cantonese LLM is **not** used. | the maintainer judged it bad on English by ear; code-mixed data is human speech (MCE) |
| English-only fine-tune of the encoder | Done: English words 47% -> 97-99% recognised; Cantonese SER +about 1 point. | `yue_en_encoder` + `yue_en_flowdp` recipe |
| Breath at the end of a chunk (reported 2026-11-04, wordshk-speech-data) | **Fixed by silencing the pad frames (`trim_edges`, on by default).** Not caused by prosody. | The flow decoder renders the pad/blank tokens after the last sound as a steady 1-4 kHz noise floor whose level depends on the voice. Last 100 ms under the speech peak, same text and seed, prosody_strength 0.75: `2ir7x` -63 dB, `x9la5` -55, `rjrvy`/`eag6c`/`cy3zx` -44 to -56, default female `v3` -31, noisy-reference `k90lw` -19. For `v3` the tail is the same at prosody_strength 0-1, prosody off, `dp_temperature` 0/0.3/1, `dp_pause_temperature` 0, and without the final 。 (5-6 frames at -30 to -38 dB; the 。 token itself still decays normally). An SSML break cuts it to digital silence, which makes it obvious. It loosely follows the reference clip's noise floor, but the `v3` clip's quiet frames are low-frequency rumble, not the 1-4 kHz tail, so the mechanism is not proven. All 26,437 rows of `wordshk-speech-data/output/rest_kept_female.opus.parquet` (`v3`) have it: median last 100 ms -37 dB re peak (clean voices -55 to -63), 25% above -30 dB; they are NOT re-rendered. The maintainer listened to the trimmed render and confirmed it. A fix at the source (the decoder, or a pad-frame loss in training) is not done. |
| `genkai_flow_prosody.yaml` | Never use. | no-blank + BERT + sampler contradicts the ablations; never run |
| zoengjyutgaai (storytelling, one actor, CC0) as training data for the sampler and ProsodyCFM | **Deployed 2026-10-24 on the maintainer's instruction** (after listening; not a general improvement, see below). | all-clips mix + `length_scale` 1.25 (pace-matched for one reference clip only): adjusted SER 3.48% vs 4.30% deployed at the same pace, English 99% / CER 1.0% vs 97% / 1.8%; the half-clips mix is no better than deployed; pitch statistics unchanged; **listening (maintainer, 2026-10-24, blind page, 5 voices): only the rows using the actor's own dramatic reference clip sound better than the deployed model; with the other voices all four systems sound alike.** The style is tied to the actor's x-vector (the API path takes nothing but the x-vector from the clip), not carried by the text. Feeding the actor's x-vector to the acoustic stages and the target voice's to the flow decoder moves the style but leaks identity: CAMPPlus similarity to the target's own reference falls (lower voice 0.82 -> 0.75, higher voices 0.79 -> 0.68 and 0.72 -> 0.50) and rises toward the actor, for the deployed model as well, because the frozen encoder's features carry speaker timbre (see [evaluation.md](evaluation.md)) |

## Gotchas that have each cost a session

1. **Import order.** `import torch` before `onnxruntime`, `datasets` or `pyarrow` or you get a `CXXABI` error.
2. **`python -I` cannot import `jyutvoice`** (isolated mode drops the working directory from the import path; verified: `ModuleNotFoundError`). Use it only for code that reads untrusted downloaded data and does not import this package.
3. **RoPE caches are lazy and baked at ONNX trace length**; warm them to `max_tokens` before export (gotcha 1 in [inference-and-api.md](inference-and-api.md)).
4. **`torch.cumsum` accumulates float32 in double on CPU**; numpy must too.
5. **The flow decoder's noise is fixed per process** (`rand_noise` after `set_all_random_seed(0)`). An experiment that "adds seed variation" to the decoder shows nothing. The seed controls
   durations, ProsodyCFM and HiFT noise only.
6. **A float WAV read as int16** gives bogus mismatches (see evaluation.md).
7. **NLTK data permissions** in the Docker image (`chmod -R a+rX`).
8. **The text front end is not thread-safe.** The endpoints run it in a thread pool, and pydips's native `bert_cut_batch_c` **segfaults** (exit 139, the whole server, no Python traceback; Docker
   shows `ExitCode` 0 again once the restart policy has started the container, so look at the `die` event or run with `PYTHONFAULTHANDLER=1`) when two threads segment at once: four concurrent speech
   requests, or `/v1/text/jyutping` next to `/v1/audio/speech` as the playground sends them. Seen 2026-10-24 as the CPU container restarting about half a second after a jyutping request. Fixed by
   `_FRONTEND_LOCK` in `api/service.py` around the front end of `_plan_text` and `to_jyutping` (about 10 ms, so it costs no throughput); `tests/test_api_concurrency.py`. A container built before the fix
   still has the bug.
8. **`datasets` 3.x vs 4.x:** `List` vs `Sequence` features; run `scripts/downgrade_hf_features.py` before a 3.x machine loads shards written by 4.x.
9. **Dataset parts are joined on common columns**; one part without `silence` turns pause-aware MAS off for all rows.
10. **Configs contain machine-specific absolute paths** (datasets, checkpoints, ASR endpoints). Edit before running; never commit a path that names a private host.
11. **The local development machine lacks `pydips`**; unit tests stub it. Anything that measures readings needs the real package.
12. **Stale tests:** `tests/test_number_utils.py` fails on a clean base commit.
13. **A stale web server** once served an old listening page: check the page you serve is the one you just built.
14. **`ProsodyCFM.forward` defaults** are cfg 0, temperature 0.5; changing them in a script silently changes the sound.

## Working agreements with the maintainer (carry over)

- Naturalness is judged by the maintainer's ears; ASR/SER only measure intelligibility. Produce comparable listening material, do not declare a winner on ASR alone.
- Do not commit, push, delete checkpoints or rewrite history unless asked. Commit messages end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- Do not use shared production services heavily; do not touch other people's jobs; do not wait on queued cluster jobs when a local run answers the question.
- Never print or commit secrets (API keys, tokens, license material, `docker/.env`).
- Third-party data or code beyond the declared dependencies: ask first.
- Run installs, builds and tests yourself; if a command is blocked, stop and ask the maintainer to run it. Do not edit settings to grant yourself permission.
- Refer to people with they/them unless told otherwise.
