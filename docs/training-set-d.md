# Set D: the winrex2 retrain (November 2026)

**Set D** is the training series that follows the deployed **set C** (the zoengjyutgaai `full` pair, [checkpoints.md](checkpoints.md)). Same model, same
stages and the same data sources as C, but with four changes tested one arm at a time: a forced-alignment drop list, a same-speaker x-vector swap, corrected
reading labels from the run22 recogniser, and (in one arm) a retrained text encoder. Nothing of set D is deployed and nothing is committed; weights live only on
winrex2. State on 2026-11-26 05:10 HKT (`D-labels` complete and chosen as the Set D candidate).

## Why

1. **Output follows the reference clip, not only the speaker.** A clip's x-vector says who speaks and how that clip was delivered. Set C copies the delivery:
   two reference clips of the same voice give up to about 10% different pace for the same sentence ([semantic-prosody.md](semantic-prosody.md) section B,
   [duration-prosody-review.md](duration-prosody-review.md)). The maintainer asked that duration and ProsodyCFM get only a speaker-level vector, so prosody generalises.
2. **Wrong e / i readings.** The zoengjyutgaai actor uses colloquial readings (平 peng4, 青 ceng1, 聲 seng1) where the g2p gives the literary one, and the
   other way round. Training then pairs the e token with i audio and vice versa. After filtering out mergers, syllabic nasals (`ng4`/`m4`, where run22's `m4` was wrong 4/4 by ear) and free variation, run22 hears the actor accurately on the kept reading overrides (ear checks 14/14 and 8/8).

## Where it runs

- Box: **winrex2** (via SSH jump host; do not put raw IPs in repo docs), GPUs 1 and 2 (the only free ones).
- Work tree: `~/projects/JyutVoice/tmp/zjg_train`. It mirrors the Genkai `$ZR` layout:
  - `code/` is a copy of this repo, `env/` is conda Python 3.11.
  - `data/`, `ckpt/best_en/` (the shipped encoder, epoch 14) and `ckpt/init/` (the warm start).
  - `drop/`, `spk/`, `labels/`, then `runs/<stage>_<arm>/`, `logs/` and `eval/`.
- A ~45 GB duplicate of the same tree is on winrex. It is unused, and deleting it is still waiting on the maintainer.
- Job scripts: `scripts/genkai/zjg_{encoder,dp,caches,prosody}.sh` take `ZR` / `PY` from the environment.
  - `scripts/genkai/zjg_run_local.sh <job> <log>` runs one job detached, with CPU threads capped at 6.
  - `scripts/genkai/zjg_chain_local.sh` chains the stages: encoder, then dp in parallel with the caches, then ProsodyCFM.
  - Set `ENCODER=...` to skip stage 1.

## Common recipe (every arm)

Set C's recipe, except for batch and learning rate:

| stage | what | data |
|---|---|---|
| 1 text encoder | frozen at the shipped `best_en` epoch 14, except in D-relabel | (D-relabel only: corpus subset + MCE, 15 epochs, warm start `yue_nobert_epoch009`, `configs/yue_en_encoder_run.yaml`) |
| 2 flow duration sampler | `configs/yue_en_zjg_flowdp.yaml`, 20 epochs, best epoch by validation loss | teacher x1, MCE x2, all zoengjyutgaai shards |
| 3 ProsodyCFM | 60 epochs, EMA, best by validation loss | caches teacher, MCE, corpus, zjg0-3 with repeats `1 2 2 1 1 1 1` (set by `zjg_chain_local.sh`; standalone `zjg_prosody.sh` defaults to `1 1 2 1 1 1 1`) |

- **Batch 64, lr 6e-4** for stages 2 and 3; set C used 16 and 3e-4. A sweep on a 3080 measured stage 2 at 623 against 152 rows/s and stage 3 at 944 against 336 rows/s. The learning rate follows square-root scaling.
- **Speed fixes** (same numbers, checked):
  - a Triton monotonic-alignment kernel, `jyutvoice/utils/monotonic_align/mas_triton.py`, 1–3 ms instead of 37–340 ms;
  - grad-norm logging only on logging steps;
  - ProsodyCFM batch building on the GPU.
- **Forced-alignment drop list**, in every arm: `drop/drop_fa_yue.txt`, 999 ids (MCE 200, zoengjyutgaai 799).
- **One arm takes about 2 hours** for stages 2 and 3 on two 3080s. The stage-1 encoder adds about 17 minutes.

## The arms

| arm | run name | encoder | x-vector in training | reading labels | stage-2 val | ProsodyCFM val |
|---|---|---|---|---|---|---|
| **D-base** | `fa_full` | shipped epoch 14 | each row's own | as set C | 1.46 | 0.1956 |
| **D-swap** | `spkswap` | shipped epoch 14 | same-speaker swap | as set C | 1.49 (epoch 19) | 0.2025 |
| **D-relabel** | `relabel` | **retrained** (best epoch 6, val 1.1751; incomparable to shipped 1.1542 because `validset` uses `spk_swap`) | same-speaker swap (also in stage 1) | **corrected** (stages 2–3 only; stage 1 has no zjg) | 1.489 (epoch 18) | 0.2010 |
| **D-labels** | `lblonly` | shipped epoch 14 | same-speaker swap | **corrected** | best kept epoch 18 | 0.2023 (60 epochs, rerun after the epoch-49 stop) |

Validation losses are not comparable across arms whose inputs differ. The swap and the label changes alter the validation targets (including stage 1: `TextMelDataModule` applies `spk_override` to `validset` too, raising the irreducible prior-loss floor for `enc_relabel`).

> **Important correction on `D-relabel` stage 1:** `scripts/genkai/zjg_encoder.sh` trains stage 1 on `corpus_noaudio` + `mce_noaudio` only — **not `zoengjyutgaai`**. Because `phone_override_run.json` leaves the corpus overrides identical to the shipped encoder's `phone_override.json` and does not cover MCE, **`enc_relabel` saw zero new reading labels**. Its only actual differences from the shipped epoch-14 encoder were `spk_swap` (applied to `TextEncoder` as well as stages 2–3) and `exclude_ids` (199 train + 1 val MCE rows). `D-relabel` is therefore `swap-encoder + zjg-labels`, and `D-labels` isolates the swap-trained encoder from the stage 2–3 label corrections.

- **Same-speaker swap** (`spk/spk_swap.npz`, `scripts/build_spk_override.py --mode swap`) gives every row the x-vector of another random clip of the same
  speaker. Speakers come from: zoengjyutgaai = one actor, teacher = voice prompt x mode, MCE and corpus = clusters (`--threshold auto`, 5th percentile of zjg same-speaker cosine; singletons keep their own x-vector — cluster counts and singleton shares are not yet recorded here). At inference one reference clip works as
  before; training just cannot learn a clip's delivery from its vector. It is read through `spk_override` in `TextMelDataModule`.
- **Corrected labels** (`labels/phone_override_run.json`, 12,951 rows, read through `phone_override`) combine two sources:
  - **corpus:** the earlier corrections `phone_override.json`, 8,035 rows, unchanged. run22 agrees with them 99.09%.
  - **zoengjyutgaai:** run22's syllable, 5,297 syllables in 4,916 rows, from `scripts/build_heard_override.py` with the final narrow rule. A syllable is taken only when all of these hold:
    - run22's syllable is a ToJyutping candidate reading of the same character;
    - the rime differs (`--tiers rime`, which excludes particle, tone-only, and onset-only tiers, but **includes** rime + tone and/or onset changes: 3,863 rime-only, 902 rime + tone, 295 rime + tone + onset, 237 rime + onset);
    - the char/label/heard triple occurs at least 3 times;
    - at least half of the word's aligned occurrences are heard that way;
    - it is not a syllabic nasal (`--no-syllabic-nasal`; ear check 2026-11-25 found run22's `m4` wrong 4/4);
    - the reverse pair has a share under 0.2 (`--max-reverse-share 0.2`; free variation such as 嚟/輕).
  - **Ear checks** of the kept items: 14/14 and 8/8, post hoc. A few high-count kept triples look suspiciously like recognition slips hitting obscure ToJyutping readings (e.g. `革 gaak3 -> gaap3` 83, `拼 ping3 -> pun2` 26) and should be spot-checked if the rule is narrowed. Labels for all 87,640 Cantonese clips are in winrex `tmp/run22_label/heard_yue.jsonl`.
  - **Not covered:** MCE code-mixed rows cannot take a phone string ("Phoneme input not supported for multilingual G2P"), and pure-Cantonese MCE rows were not run through `build_heard_override.py`. Mandarin and English rows are not in set D.
  - **A bug the override field fixed:** set C's ProsodyCFM corpus cache had read the raw corpus `phone`, without the corpus corrections. The `PHONE_OVERRIDE` field now feeds stage 2 and the caches. (Note: `scripts/build_prosody_cache.py` records `exclude_ids` and `spk_override` in `cache["meta"]`, not yet `phone_override`.)

## How the arms are judged

The same harness is used for every arm. The model was trained on the same corpus as the references, so ASR numbers measure intelligibility only. Naturalness is judged only by the maintainer's ear.

- **Reference sensitivity** (`scripts/eval_ref_sensitivity.py render|stats`):
  - inputs: 20 sentences (`scripts/synth_sentences_yue.txt`) x 44 reference clips of 5 voices (`eval/refs.jsonl`: zjg_0 x12; mce_9, mce_6, corpus_141, corpus_120 x8);
  - every render of one sentence uses the same seed, and API sampling defaults (length scale 1.1);
  - reports, per voice and sentence, the spread across references, against the spread between voices (which should stay);
  - `--decoder-spk mean` gives the frozen decoder the speaker's mean vector, so only the trained stages can vary.
- **run22 syllable error rate** of the renders, against the front end's readings: `tmp/run22_label/score_refsens.py`, on winrex where run22 serves on :8091.
- **e/i probe:** 12 sentences putting both readings side by side, `tmp/run22_label/ei_sentences_yue.txt`, for example 把聲 seng1 / 聲音 sing1, 好平 / 和平, 成日 / 成功, 行街 / 銀行. Scored by `score_refsens.py --by-syllable`.
- **Blind listening pages** (served from blackbox):
  - `tmp/listen_refsens`: base against swap;
  - `tmp/listen_relabel`: swap against relabel, part A consistency and naturalness, part B readings;
  - `tmp/listen_relabel/pace`: naturalness at matched pace;
  - `tmp/listen_lblonly`: swap against labels at matched pace (naturalness + readings).
  - Answers and keys are kept next to each page, outside `pub/`.

## Results so far

| | D-base | D-swap | D-relabel | D-labels |
|---|---|---|---|---|
| length spread across refs, same voice | 7.4% | 4.6% | **2.8%** | 4.3% |
| length spread between voices (keep) | 10.5% | 10.6% | 11.9% | 11.6% |
| pause spread across refs | 0.13 s | 0.09 s | **0.05 s** | 0.07 s |
| median F0 spread across refs, decoder on the mean vector | 0.83 st | 0.64 st | **0.53 st** | 0.69 st |
| median F0 spread across refs, decoder on the **ref** vector (API mode) | 1.78 st | **1.56 st** | 1.57 st | 1.63 st |
| run22 SER, 20 sentences (no tone) | 8.30% (4.73%) | 8.05% (4.59%) | **7.13% (3.96%)** | 8.00% (4.52%) |
| e/i probe SER\* | 6.71% | 6.58% | **4.43%** | 6.18% |
| probe: label e heard i / label i heard e | 52 / 8 | 70 / 6 | **16** / 15 | 39 / **5** |
| speech time per sentence at length scale 1.1 | 4.30 s | 3.94 s | 4.40 s | 3.79 s |
| pitch range within an utterance (mean, decoder on the ref vector) | 3.63 st | 3.64 st | 3.77 st | 3.52 st |

\* `D-labels`'s e/i probe renders include the `爭` (`zang1 -> zaang1`, `colloquial.py` rule 10) front-end fix, whereas `D-base`, `D-swap`, and `D-relabel` predated it. This affects overall probe SER (`6.18%`), not the `e`/`i` swap counts (`39 / 5`).

- With the decoder on each reference's own vector (API mode) the F0 spread is 1.57 st for `D-relabel`, against 0.53 st when the decoder gets the speaker's mean vector: about two thirds of the clip-to-clip pitch variation comes from the **frozen CosyVoice2 flow decoder's** speaker input, not from the trained stages. End to end, `D-relabel` gave no F0 consistency gain over `D-swap` (1.57 vs 1.56 st).
- **D-relabel per probe word** (share of renders heard with the other vowel):
  - fixed: 好平 0% (swap 34%), 青色 2% (30%), 把聲 0% (20%), 請 0%;
  - still wrong: 成日 seng4 23% (same as base);
  - newly worse: 聲音 sing1 is heard as seng1 in 27% (swap 14%). The acoustic model has no character input (only phones/tones/positions), so this is a shift on `sing1` (and `i` before `ng/k` more broadly: `label i heard e` rose 6 → 15).

- **D-labels per probe word** (same measure; D-swap / D-relabel in brackets): 好平 2% (34% / 0%), 青色 11% (30% / 2%), 把聲 11% (20% / 0%), 請 5% (2-7% / 0%),
  成日 seng4 39% (41% / 23%), **聲音 sing1 11% (14% / 27%)**. The corrected labels alone fix about half of the e/i errors (e heard i 70 -> 39) without
  the `i heard e` rise; the rest of D-relabel's gain, and its 聲音 `sing1 -> seng1` shift (i heard e 15), come with the retrained (swap) encoder.
  Overall SER is D-swap's (8.00% vs 8.05%); D-relabel's 7.13% is the encoder retrain.
- D-labels' duration sampler is 4% faster than D-swap at length scale 1.1 (speech 3.79 vs 3.94 s); its blind page is rendered at 1.143 to match.

**Listening verdicts (maintainer, blind):**
- **D-swap against D-base:**
  - consistency: swap 12, base 2, same 6;
  - naturalness: base 8, swap 7, same 5. Base was preferred with the actor's dramatic references.
  - Swap was taken as the base for the next arm.
- **D-relabel against D-swap:**
  - consistency: relabel 4, swap 2, same 14;
  - readings: relabel 4, swap 0, both right 6, neither 2. Both "neither" items were 爭 in 同人爭, a front-end bug fixed afterwards (rule 10 in `jyutvoice/text/cantonese/colloquial.py`).
  - **naturalness: swap 8, relabel 2, same 10** (by speaker: `mce_6` swap 3 / relabel 1, `corpus_141` swap 2 / same 2, `corpus_120` swap 2 / relabel 1 / same 1, `zjg_0` swap 1 / same 3, `mce_9` same 4).
- **Pace-matched rerun:** relabel at length scale 0.985 has the same speech time as swap. Naturalness was still **swap 7, relabel 2, same 1** (heavily skewed by speaker: `mce_6` swap 4 / relabel 0, `corpus_141` swap 2, `zjg_0` swap 1, while `corpus_120` preferred relabel 2 / same 1). So pace is not the reason: D-relabel's prosody sounds less natural on most voices.

- **D-labels against D-swap (matched pace: D-labels at length scale 1.143; `tmp/listen_lblonly`, answers and key there):**
  - consistency and **naturalness: same on all 10 items** (no preference either way, so the label corrections cost no naturalness, unlike D-relabel's 2 against 8);
  - readings: **D-labels right 6, both right 6, D-swap right 0.** D-swap's errors the maintainer noted: 聲 (把聲, `corpus_141`), 平 (好平, both voices), 爭 (同人爭, both voices), and an unnoted 青色 item. The 爭 pair is confounded because D-swap's probe renders predate the 爭 front-end fix (`colloquial.py` rule 10) that D-labels' renders include, so the unconfounded label-only gain is **4 vs 0** (聲 / 平 / 青). Both probe items 聲音 (sing1) and 請 / 醒 / 成日 were "both right" or not marked.

**Conclusion of Set D:** `D-labels` settles the split left by `D-relabel`. The corrected `zjg` labels in stages 2–3 fix about half the `e -> i` errors (`70 -> 39`, `4 vs 0` by ear on unconfounded probe items) at **zero naturalness cost** (`10/10 same` against `D-swap` at matched pace) and without the `sing1 -> seng1` shift (`11%` vs `27%` in `D-relabel`). The swap-trained stage-1 encoder (`enc_relabel`, which saw no `zjg` rows) drove both `D-relabel`'s extra SER drop (`8.00% -> 7.13%`), its `sing1 -> seng1` shift, and its naturalness loss (`2 vs 8` / `2 vs 7` at matched pace; measured pitch range was wider at 3.77 vs 3.64 st, so it sounded less natural rather than flatter). **`D-labels` is the Set D candidate** and the baseline for Phase 1.

## Export and API sanity (D-labels, 2026-11-26; nothing deployed)

- **Archive:** `checkpoints/d_labels/` (duration sampler epoch 18, stage-2 val loss **1.4922**; ProsodyCFM best 0.2023), checksums in [checkpoints.md](checkpoints.md) section D. Set C and the live API were not touched.
- **ONNX:** `onnx_models_d_labels/` (text encoder byte-identical to set C's), checked against PyTorch at export on three sentences up to 445 tokens at length scales 1.0 and 1.25:
  largest difference 8.6e-6 (graphs), 7.8e-6 (whole chain). The event library `events/` was copied from set C's directory.
- **Pace at the API default (`LENGTH_SCALE` 1.1), set C vs D-labels,** 20 Cantonese sentences x 3 voices, total audio seconds incl. pauses (`tmp/sanity_d_labels/run.py`, in-process `TTSService`, CPU, winrex2):

  | voice | set C | D-labels | D-labels / set C |
  |---|---|---|---|
  | yue-low-2 | 119.1 s | 85.9 s | 0.72 |
  | yue-high-2 | 87.0 s | 72.8 s | 0.84 |
  | actor_b | 86.0 s | 83.1 s | 0.97 |
  | all | 292.2 s | 241.8 s | **0.83** |

  Set C's pace follows the reference voice (x-vector; yue-low-2 is 38% slower than actor_b), D-labels' much less (3% spread across the three), as designed. **D-labels at 1.1 is 17% faster than
  set C overall; matching set C's pace on average would need `LENGTH_SCALE` about 1.33**, but then the calibration reference matters more than set C: see the Phase 1 pace gate (sampled length against the
  data's own length) in [phase1-coupled-delivery.md](phase1-coupled-delivery.md). The 1.143 that matched D-swap in the blind page is also faster than set C.
- **Sanity renders** (yue-high-2, 4 code-mixed, 3 event-tag and 3 SSML requests per model; all returned audio on both models, no error): `tmp/sanity_d_labels/{setC,dlabels}/` (not listened to by me; the event
  and SSML paths are the API's own, and the decoder, vocoder and event library are shared). Caveats: the winrex2 environment has no `tn` (WeTextProcessing), so digits and symbols were not normalised and no
  number sentence was tested; one D-labels SSML render peaks at 0.99 (`ssml_1`, `<prosody rate>`; 2 samples above 0.98, so a loud transient, not clipping; set C's same render peaks at 0.62): worth a listen before any switch.

## Deployment readiness (D-labels, 2026-11-25; DEPLOYED 2026-11-28 to the CPU and GPU API containers at `LENGTH_SCALE` 1.15)

Checked through two throwaway containers on blackbox (ports 8003 = D-labels, 8004 = set C; the live image `jyutvoice-api:cpu-events-test` with the working tree's `jyutvoice/` and `api/` mounted, so the real text normaliser (`tn` fork) and the new clause-initial 咁 rule were in the path; `REQUIRE_API_KEY=false`, bound to 127.0.0.1; both removed afterwards). Client and outputs: `tmp/sanity_d_labels/http_run.py`, `tmp/sanity_d_labels/http/`.

| check | result |
|---|---|
| Archive and export | the six checksums in [checkpoints.md](checkpoints.md) section D match the files on disk; the text encoder is byte-identical to set C's; duration sampler (9,715,548 bytes) and ProsodyCFM (14,603,488 bytes) have the same sizes as set C's, so **parameters and graph shapes are unchanged**; manifest format 1 |
| Load and serve | both containers healthy with `duration_model: flow`, `prosody: true`; 60 pace renders + 21 other renders per model, no error, no NaN; the three error cases (empty SSML, an unsupported tag, marks only) return the same 400 on both |
| Intelligibility (run22, 20 sentences x 3 voices, intended syllables from `/v1/text/jyutping`, 930 syllables) | SER (no-tone): set C at 1.1 **8.17% (4.09%)**, D-labels at 1.1 **7.31% (3.98%)**, D-labels at 1.18 **7.53% (4.09%)**: no regression, differences within noise (about 8 syllables) |
| Pace at the API default 1.1 (total audio seconds, same seeds) | set C 296.5 s (`yue-low-2` 122.2, `yue-high-2` 87.8, `actor_b` 86.5); D-labels 239.9 s (84.3 / 72.6 / 83.0): **0.81 of set C**; at 1.18: 257.3 s (90.4 / 77.9 / 89.1) |
| Code-mixed (3), numbers (4), event tags (3), SSML (4), Jyutping input (1), a 51 s paragraph | all returned audio on both models; numbers are normalised (`$100` -> 一百蚊, `2024年10月21日` -> 二零二四年 十月 二十一日, `18度` -> 十八度); the known phone-number gap (`9876 5432` read as one cardinal) is unchanged and model-independent; peaks 0.44-0.93 except one SSML `<prosody volume="+3dB">` render at the limiter ceiling 0.99 (1 sample at or above 0.98; set C's same request peaked 0.925): a requested +3 dB hitting the limiter, not clipping in normal use. The earlier in-process note about `ssml_1` peaking at 0.99 did not reproduce through the API |
| Clause-initial 咁 (the new `colloquial.py` rule, heard with run22) | `咁我哋仲可以返屋企嗎？` and `阿爺，咁點算好呢？` are now spoken **gam2** by both models; `咁大架子，有咩稀罕啫？` stays gam3 (degree), `你咁做都得` stays gam3, `你咁講，咁就算吧` has the second 咁 gam2. See [decisions-and-known-issues.md](decisions-and-known-issues.md) |
| CPU latency (6 threads, quiet-ish machine: load 6-9 from the live services, so noisy; 3 sentence lengths x 3 voices x 4 requests, median) | D-labels **4.6 s** median wall per request against set C **5.9 s**, because it speaks 19% less audio per request; real-time factor 0.84 vs 0.74 (RTF is higher for D-labels because the fixed cost is spread over less audio: same graphs, same decoder). Whole range D-labels 2.1-9.0 s for 2.5-9.6 s of speech |
| Listening evidence so far | D-labels against D-swap at matched pace (`tmp/listen_lblonly`): naturalness the same, reads 聲 / 平 / 青 better; against Phase 1 (`tmp/listen_p1`): D-labels at least as natural. **Blind page D-labels (`LENGTH_SCALE` 1.15) against deployed set C (1.1), 15 items, heard 2026-11-26: see "Blind verdict" below.** |

**Pace calibration (the one number that has to be chosen).** Set C's pace follows the reference voice's x-vector (3.14 syllables per second over these renders; `yue-low-2` 2.54, `actor_b` 3.59), D-labels' much less (3.88 overall at 1.1: 3.68 / 4.27 / 3.73), as designed, so no single length scale reproduces set C: matching it would need 1.15 on `actor_b`, 1.33 on `yue-high-2` and 1.59 on `yue-low-2` (1.36 over all). Two independent estimates of the data's own pace agree: the Phase 1 gate (the sampler's raw length is 0.849 of the real length at scale 1.0, so about **1.18**) and the training audio (the zoengjyutgaai clips speak 3.65 Han characters per second including pauses, the renders 3.88 at 1.1 and 3.61 at 1.18, so about **1.17**). The only pace the maintainer has heard is 1.143 (the blind pages). **Recommendation: `LENGTH_SCALE=1.15`** (within 3% of both the heard pace and the data-matched pace; about 4.5% more audio, and so wall time, than at 1.1; D-labels then speaks about 0.84 of set C's audio overall). It is a product choice, not only a calibration: with D-labels a slow reference voice no longer produces slow speech, which `yue-low-2` users of set C may have liked.

**Blind verdict (2026-11-26, maintainer, `tmp/listen_setc_dlabels`, 15 items, key `blind_key.json`; D-labels at `LENGTH_SCALE` 1.15 against set C at 1.1, same voices, sentences and seeds, order shuffled per item).**

| question | result |
|---|---|
| More natural overall (15) | **D-labels 10, set C 0, same 5.** By voice: `yue-low-2` D-labels 7 of 7; `yue-high-2` D-labels 2 / same 2; `actor_b` D-labels 1 / same 3 |
| Pace judged per clip | `yue-low-2`: set C **too slow 7 of 7**, D-labels about right 6 / too fast 1 (item 5, "我覺得佢哋做得好好…", 4.34 s against set C's 6.62 s). `yue-high-2` and `actor_b`: both systems about right in all 8 |
| English words clear (3 code-mixed items) | **set C 2 (Zoom/project/deadline; app/confirm/email), both 1 (interview/offer), D-labels 0.** Small n, but the only question D-labels did not win |
| 咁 (3 items) | both systems heard as intended in all 3: gam2 for `咁我哋仲可以返屋企嗎？` and `阿爺，咁點算好呢？`, gam3 for `咁大架子，有咩稀罕啫？` (both arms ran the new clause-initial rule, so this checks the rule, not the models) |

Reading: the `yue-low-2` pace change is an improvement, not a regression: set C's pace there (2.54 syllables per second) was too slow on every clip, and 1.15 puts D-labels at about right on 6 of 7. No voice was judged too fast on D-labels except one short sentence. The cost is English clarity in code-mixed sentences (2 of 3 items favour set C); the maintainer's own note on item 10: the English word `Zoom` sounded **more natural at the slower pace** (set C's). Measured afterwards (`tmp/eng_span_durations/measure.py`, run in a throwaway offline container from the live image with the working tree; text encoder + duration sampler only, no ProsodyCFM, API defaults, 30 seeds x 6 code-mixed sentences x 3 voices, D-labels at 1.15 against set C at 1.1; English tokens = `lang == en`):

| voice | English frames D-labels / set C | rest of the sentence D-labels / set C |
|---|---|---|
| `yue-low-2` | 0.76 | 0.74 |
| `yue-high-2` | 0.95 | 0.87 |
| `actor_b` | 0.87 | 0.97 |

So D-labels does **not** squeeze English harder than the Cantonese around it (only `actor_b`, by 10%); on `yue-low-2` everything is about a quarter shorter, as for plain sentences, and that is the pace change the page rewarded. What the numbers do show is how short English is in both models: it is 15-16% of the frames of the `Zoom meeting ... project ... deadline` sentence on `yue-low-2` / `yue-high-2` (22-25% on `actor_b`), and `Zoom meeting` takes 39 frames in D-labels against 57 in set C on `yue-low-2` (about 0.9 s against 1.3 s at roughly 43-46 frames per second), 35 against 36 on `yue-high-2`. The reading consistent with the ear check is that **English words want more time than the Cantonese baseline pace gives them in either model**, and the slow reference voice made set C's English accidentally better. 

**Model or data? (`scripts/eval_english_duration.py`, `tmp/eng_span_durations/model_vs_data.json`, 2026-11-26.)** The same question as the e / i vowel analysis (section 7 of [duration-prosody-review.md](duration-prosody-review.md)): put the real alignment next to the sampled durations, token by token. Rows: the MCE stage-3 cache (set C's frozen encoder, which is byte-identical to D-labels'), 541 validation rows with English (1,470 English runs, a run = one English phrase with its blanks) and 1,500 train rows; each sampler at length scale 1.0, shipped temperatures, per-token ceil as in inference, 8 draws, the row's own x-vector. The "real" durations are the MAS durations the sampler is trained on.

| | English | non-English, non-pause tokens (Cantonese) |
|---|---|---|
| real MAS: frames per phone token | 2.17 | 2.31 |
| real MAS: tokens per second | 10.8 | 11.1 |
| real MAS: tokens at the 1-frame minimum | 43% | 43% |
| real MAS: English share of the frames of a row with English | 12.6% | |
| real MAS: frames per English syllable (vowel token) | 12.3 = 245 ms (4.1 syllables per second) | |
| sampled / real, D-labels (valid; train in brackets) | **0.98** (0.98) | 0.995 (0.997) |
| sampled / real, set C | 1.10 (1.11), the per-token ceil adds about 10% to both | 1.12 (1.13) |
| per-run correlation sampled vs real | 0.91 D-labels, 0.93 set C (train: 0.92, 0.94) | |

- **Not the sampler, in the sense the e / i case was.** Both samplers reproduce the English durations of the data as well as the Cantonese ones (English / Cantonese 0.98 for both models; per run-length bin 0.83-0.95 for the 2-4 phone words of D-labels, 0.97-1.02 from 5 phones up). There is no English-specific shortening to fix in the model.
- **In the data, English is not faster than Cantonese**: the same token rate, the same share of 1-frame tokens, 245 ms per English syllable. So the listening result (English wants more time) is not a data artefact visible in these marginals either: the read speech of the volunteers (MCE) simply gives English words this much time, and both models learned it.
- **What this does not settle:** (1) whether the MAS alignment gives English its true share of the audio (an independent aligner on the same clips, English words against the Cantonese around them, would show a squeeze that MAS hides; the marginals above cannot); (2) the discriminator of the e / i analysis, forced real durations against sampled ones through the decoder, for English intelligibility (not run: it needs the decoder and the English ASR scorer, so winrex2 or 218); (3) the maintainer's three-item ear result itself. The tested remedy is still the one below.

**`Zoom` itself (2026-11-26, `tmp/listen_zoom/`; `render_and_build.py` renders 4 sentence pairs x 3 voices x 2 models, pure English against the same content code-mixed, not blind; `measure_zoom.py` counts the frames of the word's tokens `z uw m` with their blanks, 30 seeds, 20 ms per frame).** Mean over the 4 pairs and 3 voices: **D-labels (1.15) 194 ms in the English sentences and 194 ms in the code-mixed ones; set C (1.1) 181 ms and 227 ms** (set C lengthens `Zoom` by 25% when the sentence is code-mixed, D-labels does not). In the real alignment of the MCE rows (15 occurrences) `Zoom` is **285 ms** (median 280, p10 180, p90 388): 320-480 ms at the start of a row, 180-340 ms between Cantonese words, and **160 ms in `Zoom meeting`** (one occurrence). The samplers reproduce those 15 rows (sampled 290 ms D-labels, 293 ms set C at length scale 1.0, per-row correlation 0.81 / 0.89) and, with the x-vector of `yue-low-2`, `yue-high-2` or `actor_b` instead of the row's own, still 266-304 ms: so the x-vector is not what shortens it. The test sentences are shorter because of their context (`Zoom` before `meeting` / `call` / `link`, or sentence-final, 130-290 ms), which the data also shows. The English-length knob below is therefore a way to make `Zoom` longer than the data does, if the ear prefers it; it is not a repair of a defect.

**English speakers as the reference (2026-11-26, same page, 3 more voices `en-low` / `en-high` / `en-mid`).** The user heard the Cantonese references' English words as strongly accented and asked whether an English speaker's clip changes that. Clips: one 6-8 s clip each from three different speakers of the Genkai English set (ids `EN_B00000_S00040_W000003`, `EN_B00000_S05803_W000038`, `EN_B00000_S03297_W000040`, median f0 128 / 162 / 144 Hz, pairwise x-vector cosine 0.36-0.51), cut by me without listening to the rest of the set, levelled to -20 dB rms; clips in `tmp/listen_zoom/en_refs/`, listed with their text on the page. Same seeds and sentences as the Cantonese voices (96 wavs now). Measured `Zoom` ms, mean over 4 pairs: Cantonese refs D-labels 194 EN / 194 mix, set C 181 / 227; English refs D-labels 194 / 189, set C 164 / 190. So an English reference does not lengthen `Zoom`; it only removes set C's code-mixed lengthening (mix/EN 1.25 -> 1.15). Accent itself is NOT measured (ASR cannot rate it): the x-vector carries timbre and pace only, the English phones were trained on Hong Kong volunteers (MCE), so the expectation is that the accent mostly stays; **User's ear (2026-11-26): even with the English reference a little Hong Kong accent remains in the English words, and he does not consider it a problem for JyutVoice's purpose.** So the accent comes from the trained English phones, not from the reference voice, as expected; no action. This agrees with the standing decision in docs/decisions-and-known-issues.md (Hong Kong code-mixing is not native-accented, native English data is not assumed to be the fix). Not done: MCE volunteer clips as references.

**English length-scale knob (built 2026-11-26; blind verdict below: no gain).** `OnnxAcousticModel.__call__(..., english_length_scale=1.0)` (`jyutvoice/utils/onnx_synth.py`, helper `english_token_scale`, `frame_counts(w, length_scale, token_scale)`): an extra factor on the length of the English sounds of a code-mixed sentence (tokens with the English language id and the blanks between two of them, on top of `length_scale`); Cantonese sounds and marks (a mark carries the matrix language id, so pauses) keep 1; 1.0 = off. An inference knob, not retraining. NOT in the API, SSML or any config: the API is untouched (adding a request field or a setting is a decision for the maintainer). Tests `tests/test_english_length_scale.py` (8, pure) + the ONNX export tests pass (56). With the knob off the render is the API's audio bit for bit (checked against the Zoom page's D-labels clip, seed 301). Blind page `tmp/listen_en_scale` (http://10.0.0.50:8836/, key `blind_key.json` outside pub/, `run.sh` = throwaway CPU container with working-tree overlays, rendering in-process with the API's own `TTSService` for voice, text planning and levelling): D-labels at LENGTH_SCALE 1.15, English factor 1.0 / 1.25 / 1.5, 12 code-mixed sentences (first two with Zoom; 3 voices x 4), 3 clips per item shuffled to A/B/C, same seeds, loudness levelled per clip. Questions per item: most natural, English words clearest, and per clip English words too short / about right / too long (answer line `N nat X | eng X | A .. | B .. | C ..`). Cost: the sentence gets longer by 5.4% (1.25) and 10.8% (1.5) on average (4.14 s -> 4.37 s -> 4.60 s), no extra model cost. Expected `Zoom` at 194 ms x 1.25 / 1.5 = about 243 / 291 ms, against 285 ms in the real MCE alignment. Not done: ASR check of English word recognition per arm; anything in the API. **Blind verdict (2026-11-26, one listener, 12 items, decoded with `blind_key.json`, `tmp/listen_en_scale/decode.py`):** most natural: factor 1.0 won 5, 1.25 won 2, 1.5 won 0, same 5. English words clearest: same 9, 1.0 won 1, no answer 2, the longer settings won none. English words rated per clip: at 1.0 about right 8 / too short 2 / too long 1 (1 unanswered); at 1.25 about right 7 / too short 2 / too long 3; at 1.5 about right 4 / too short 2 / too long 6. Items 1-3 were rated the same for all three clips (item 1, yue-low-2, the first Zoom sentence: too long in all three, i.e. already at 1.0; items 2 and 3, yue-high-2 and actor_b, the second Zoom sentence and the cafe/coffee one: too short in all three, even at 1.5), so those ratings are about the sentence and voice, not the factor, and none of the three was heard as more natural there. The slow voice yue-low-2 gets 'too long' at 1.25-1.5 in items 4 and 7. Reading: a longer English span does not help; 1.5 is too long in half the items, 1.25 is a wash against 1.0, and one global factor cannot fit because the needed length depends on the voice and sentence (yue-low-2 already long, yue-high-2 / actor_b sometimes short). It also does not explain the earlier 3-item signal that set C's English was clearer (here length changed clarity in no item). Decision: the knob stays in the working tree, off by default, NOT exposed in the API; no further length test planned. Open if wanted: the same 12 sentences rendered D-labels against set C and judged for English clarity, to see whether the earlier set C advantage (n = 3) is real before it weighs on the switch. Earlier proposal text (now built, see above): it was a per-token length scale for `lang == en` tokens (an inference knob in `frame_counts`, not a retrain), judged blind at 1.0 / 1.25 / 1.5; nothing was built or changed in the API for this. A switch without it would trade a naturalness and pace gain for a possible code-mixed loss. A larger code-mixed sample (10-20 sentences, English words scored by run22 or by ear) would size it before a decision.

**Not verified, and needed before a switch:** (1) ~~a blind page D-labels (at 1.15) against set C~~ done, see the verdict above; the remaining question is the code-mixed English clarity; (2) the GPU container (`jyutvoice-api-gpu`, :8002, bf16) was not tested with D-labels; (3) the playground (:8898) proxies the API and was not touched; (4) the live containers were not restarted: switching is the `ONNX_MODELS_DIR` line in `docker/.env` plus `docker compose -f docker/docker-compose.yml up -d jyutvoice-api` (about 30 s), the rollback tag is the same line with `../onnx_models_zjg_full`, and the code in the working tree (uncommitted: SSML, colloquial rule, Phase 1 modules) would have to be built into the image first because the live image predates the 咁 rule.

## Open

- **D-labels follow-ups:** re-render `D-swap`'s e/i probe with the current front end if an unconfounded `爭` SER comparison is needed; record `dp_lblonly` epoch-18 numeric validation loss in the arms table above. Because the label overrides did not hurt naturalness, spot-checking `革 gaak3 -> gaap3` / `拼 ping3 -> pun2` is no longer urgent.
- **Documentation gaps to backfill:** provenance/criteria/hours of `drop_zjg.txt` (799 ids; `docs/training.md` only documents `drop_mce.txt` and `drop_cv.txt`), and the `spk_swap.npz` clustering threshold / cluster counts / singleton shares.
- **成日 (`seng4`) heard as `sing4`:** unchanged by the labels (`39%`, vs `41%` swap / `23%` relabel). (`聲音 sing1 -> seng1` is settled: `D-labels 11%`, `D-swap 14%`, `D-relabel 27%`, so it came from `enc_relabel`, not the `zjg` overrides.)
- **Only D-labels is exported** (`onnx_models_d_labels/`, 2026-11-25) and it was run through throwaway API containers against set C (see "Deployment readiness" above); D-base, D-swap and D-relabel are not exported. The event-tag library and SSML work with any arm unchanged, because the decoder is frozen. The blind page D-labels (1.15) against set C (1.1) is `tmp/listen_setc_dlabels`; the live API has not been switched.
- **Mandarin and English labels:**
  - a second ASR agrees with the transcripts (zh 1.5% CER, en 5.1% WER after writing conventions);
  - the Mandarin front end lacks tone sandhi (about 4% of syllables; PaddleSpeech `tone_sandhi.py` suggested);
  - g2pW was rejected as a reference (Taiwan readings).

## Next: after set D (coherent duration, prosody, and flat speakers)

Architecture review and follow-up probes after Set D are tracked in **[phase1-coupled-delivery.md](phase1-coupled-delivery.md)** (probe tables, CPU cost measurements, gates, and the parked run). Summary of what changed our plan after Set D:

1. **Why flat speakers stay flat — frozen decoder dominates pitch movement (Step 0 probe, `phase1-coupled-delivery.md` §1):**
   - Set D's `spk_swap` removes within-speaker clip variation, not the between-speaker confound (`zjg_0` = 1 dramatic male actor vs flat `MCE`/`corpus` speakers).
   - More importantly, zero-training cross-resynthesis proved that **the frozen CosyVoice2 flow decoder's x-vector sets most of the F0 spread**: decoding `actor_b`'s *real* `5.00 st` features with a flat voice's x-vector clamps F0 sd to `2.59–2.71 st`, and even lively `yue-high-1` (`4.05 st`) resynthesised with its own features/vector drops to `2.65 st`. Upstream features alone can add at most ~0.5 st for a flat voice.
   - **Register** lives in `TextEncoder` (actor vector in encoder pulls `yue-high-2` down 10 st and SIM to `0.46`; DP / `ProsodyCFM` move median F0 by ≤1 st, so `f0_ref` is not needed in Phase 1).
   - **Both zero-training decoder levers stalled and are closed (`phase1-coupled-delivery.md` §1c):** within-speaker `delta_drama` steering on the decoder x-vector was inaudible by blind ear check at `alpha 0.4` and broke register/similarity at `0.6–0.8`; expressive-clip decoder prompts gave no F0 lift on `yue-high-1`.
2. **Phase 1 (coupled duration sampler, Option B) is parked (maintainer decision 2026-11-25).** It was built and run once (`2.68M` parameters, `27.8 ms / 120 tokens` on a 4-thread CPU, trained on set D's stage-2 mix with `D-labels` as the baseline):
   run 1 gave 0.4 points lower run22 SER at matched pace but a larger length spread across references, a weak coupling and a collapsed latent, and the blind page `tmp/listen_p1` showed no phrasing gain (long-sentence naturalness favoured D-labels, 5 against 1).
   No second run (lower `kl_weight` / un-collapsed latent) is planned for now; the code, the trainer and the checkpoints stay as they are ([phase1-coupled-delivery.md](phase1-coupled-delivery.md) sections 7 and the listening verdict).
   - **Expressive pitch for flat voices moves to the decoder side:** the planned 1-2 step IntMeanFlow flow-decoder distillation with speaker-normalised F0 / energy contour channels and the `spk_swap` x-vector, with the contour channels also sampled by ProsodyCFM
     (plan, gates and cost: [intmeanflow-decoder-plan.md](intmeanflow-decoder-plan.md)); the slow 10-step decoder is not fine-tuned.
   - **Longer-term (Set E):** speaker-free `TextEncoder` (`x_phone`) trained on `corpus + MCE + zoengjyutgaai` + a curated multi-speaker expressive Cantonese subset (male + female) from `final_v31`, with semantic features (Cantonese BERT / `SemanticEncoder`) driving the high-level prosody/duration prior before duration expansion.

## Reproduce one arm

```sh
Z=$HOME/projects/JyutVoice/tmp/zjg_train
# D-labels: stages 2-3 on the shipped encoder with corrected labels and the swap (omit ENCODER to retrain stage 1 first, as D-relabel did)
ZR=$Z PY=$Z/env/bin/python VARIANT=lblonly GPU_A=1 GPU_B=2 ENCODER=$Z/ckpt/best_en/yue_en_encoder_epoch014.ckpt \
  PHONE_OVERRIDE=$Z/labels/phone_override_run.json SPK_OVERRIDE=$Z/spk/spk_swap.npz EXCLUDE=$Z/drop/drop_fa_yue.txt \
  sh $Z/code/scripts/genkai/zjg_run_local.sh $Z/code/scripts/genkai/zjg_chain_local.sh $Z/logs/lblonly_chain.out
# evaluation (from $Z/code; pin GPU 1 or 2 — GPU 0 is occupied on winrex2):
MODEL="lblonly=../runs/dp_lblonly/ckpt/checkpoint_epoch=0NN.ckpt::../runs/prosody_lblonly/prosody_cfm_best.pt"
CUDA_VISIBLE_DEVICES=1 $Z/env/bin/python scripts/eval_ref_sensitivity.py render --out ../eval/refsens_ref_lblonly --refs ../eval/refs.jsonl --model "$MODEL"
CUDA_VISIBLE_DEVICES=2 $Z/env/bin/python scripts/eval_ref_sensitivity.py render --out ../eval/refsens_mean_lblonly --refs ../eval/refs.jsonl --decoder-spk mean --model "$MODEL"
CUDA_VISIBLE_DEVICES=1 $Z/env/bin/python scripts/eval_ref_sensitivity.py render --out ../eval/ei_probe_lblonly --refs ../eval/refs.jsonl --sentences ../eval/ei_sentences_yue.txt --model "$MODEL"
$Z/env/bin/python scripts/eval_ref_sensitivity.py stats --dir ../eval/refsens_ref_lblonly --jobs 16
# SER / e/i probe scoring on winrex (run22 on :8091): tmp/run22_label/score_refsens.py [--by-syllable]
```

**Gotchas:**
- **Self-matching patterns.** Never `pkill -f` or `pgrep -f` a pattern that is in your own command line; a wait loop on winrex hung that way. Use `"[z]jg_chain_local"`.
- **Backgrounding over ssh.** `ssh host 'cd X && cmd &'` backgrounds the whole list. Use absolute paths and `setsid nohup ... < /dev/null &`.
- **librosa's numba cache** broke under concurrent compiles in the stats pool. Its `*.nbi`/`*.nbc` files were deleted, and stats now uses a spawn pool with a warm-up.
- **winrex's ssh gateway** throttles quick reconnects. Batch the commands.
