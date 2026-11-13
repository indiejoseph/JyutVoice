# Control tags: event tokens (laughing, breathing, coughing, throat clearing, crying)

Status: **design + pilot plan, 2026-11-12.** Nothing here is in the deployed model or the API. Every number below was measured on 2026-11-12 unless it says "estimate"; the measuring scripts
are in `tmp/tags_real/`, `tmp/tags_pilot/`, `tmp/tags_pilot2/`, `tmp/decoder_test/` (git-ignored) and the findings are also in the maintainer's notes. Where a sentence is a proposal it says so.

## 1. What is wanted

Short non-speech sounds that the text can ask for at a chosen place: `<laugh>`, `<breath>`, `<cough>`, `<throat>`, `<cry>`. The maintainer's rule: tags must be detected from the **audio**, not
from the text ("text can be misleading"). Other controls on the original list are different kinds of thing and are **not** event tokens:

| item | what it is here |
|---|---|
| fillers (嗯, 呃, 啊, 吓, 嘩, 唉, ...) | ordinary spoken words; the existing g2p and the heard-Jyutping labels already carry them. Rule used in the ear checks: a word-shaped interjection with a vowel is a filler, a breathy exhale with no vowel is a breath/sigh |
| pace, pitch, energy, pauses | measured per word from the audio, a control channel on ProsodyCFM (`docs/semantic-prosody.md`, sections B-C) |
| whisper | a voicing property of the whole stretch; measured, not a token (the event detectors are weak on it) |

## 2. What was measured (the evidence this design rests on)

**Sources that did not work.**
- **SoulX-Podcast through the API** (`<|laughter|>` `<|sigh|>` `<|breathing|>` `<|coughing|>` `<|throat_clearing|>`), two pilots: 864 takes (2 read-speech voices, tag after the first comma) and 432 takes
  (18 natural lines, 6 voices, 4 seeds, two temperatures). Maintainer's ear: "not natural"; `<|throat_clearing|>` comes out as a spoken 唉 or "um". Independent detector (AST on the gap): cough 0 of 93
  takes above 0.3. Breathing is not rendered (gap 0.06 s at -60 dB). Not an event source for Cantonese.
- **Drama 3** (Fish Audio): its licence (IV b) forbids using outputs to train any speech generation model; research use does not lift it. Not used.
- **Off-the-shelf detectors on our audio:** SenseVoice's event token is a clip-level label that defaults to `Speech`; the LAION locator finds non-word vocalisations but its namer is unreliable (77% of its spans
  are fillers, 0 of 44 were cough or throat clears); AST AudioSet tags are blind to breathing, cough and whisper on short spans.

**What the real Cantonese data holds** (`final_v13`, 1,130,154 clips, 4,731 h; column `vocal_bursts` from the LAION locator, 14.9% of clips have a span). Maintainer ear checks:

| tag | detector rule that worked | precision by ear | what exists in Cantonese |
|---|---|---|---|
| filler | locator span with no event rule firing | 12 of 12 unflagged story spans were fillers | most of the spans (77%) |
| laugh | SenseVoice `Laughter` token on the span crop (+-0.4 s) | 13/13 (round 2), 9/12 (story channels) | about 170 clips in the 7 story-type YouTube channels (estimate, 223 token hits) |
| breath / sigh | AST `max(sigh, gasp) > 0.3` on the +-0.5 s crop | 13/14 (round 2), 7/14 (story channels); breath and sigh are not separable by AST or by span length | about 100 clips in those channels |
| throat clear | SenseVoice `Cough` token and AST throat-clear score > 0.6 | 2/2 | about 3 clips |
| cry | AST cry score >= 0.6 | 3/3, plus 2 more cries found among other hits | about 10 clips |
| cough | none | 0 real coughs in 37 listened clips | none found |

Story-type channels are not richer than the rest except in laughter. So the Cantonese data supplies fillers, laughs and a merged breath/sigh; cough, throat clear and cry need borrowed audio.

**Borrowed audio: Emilia-NV** (`amphion/Emilia-NV`, Mandarin, 174k clips, CC BY-NC-SA 4.0, auto-labelled with inline tags, no times). Ear check of shard 0: 88% of claimed tags heard (cough 9/10, cry 7/8, sigh 10/10,
breathing 7/10, laughter 7/8). The LAION locator finds a span in 96% of cough clips, 91% of laughter, 84% of sigh (17% of breathing, and mostly not in cry clips, which are cry throughout).

**Can the frozen decoder render real events?** Yes (gate A, maintainer's ear, 23 pairs): a real clip through speech tokens -> flow encoder -> frozen flow decoder -> HiFT keeps the event: same 18, weaker 3,
garbled 2. Laugh 5/5, sigh 3/3, throat clear 2/2, breath 2/2, cough 3 same + 2 weaker, cry 3 same + 1 weaker + 2 garbled (both Emilia-NV). The training targets (`decoder_h` of real audio) therefore contain
the events, in either language. **AST scores on re-rendered audio are unusable as a judge** (they fell to about 0 while the ear heard the event); use AST on original audio only.

**Can an event from one clip be put into another speaker's sentence?** Yes, mostly (gate A2, 14 events into 6 real speakers' sentences, rendered in the host's voice). Token-level splice (insert the event's
speech tokens into the host's token sequence, then flow encoder): natural 10 of 14. Feature-level splice (insert `decoder_h` frames): 7 of 13. All 4 token-level failures were events cut from the very first
frames of their source clip; all 8 events with lead-in audio worked. So: **cut events that have at least about 0.5 s of audio before them** (post-hoc pattern from 14 items, to be confirmed).

## 3. Tag set v1 (proposal)

`<laugh>`, `<breath>` (merged breath and sigh), `<cough>`, `<throat>`, `<cry>`. A separate `<sigh>` waits until a detector or listening separates it from breath. Fillers stay text.
Tags are word-like units in the text: `佢 講 咗 個 笑話 <laugh> , 大家 都 笑 晒`. Not nested, not given a duration by the user (the sampler chooses it, like a pause).

## 4. Training rows

Three kinds, all carrying a `source` column so any kind can be removed (for a licence change, or an ablation):

| kind | built how | text | status |
|---|---|---|---|
| **R, real in place** | a Cantonese clip with a detected event (the rules in section 2); the tag is put at the word boundary nearest the event, using run22 CTC syllable times | the clip's text with the tag inserted | for laugh, breath, (a few) cry / throat. Not built yet |
| **S, spliced** | a real event cut from any clip (Cantonese or Emilia-NV) and inserted into a host sentence at a pause. **Token-level** for real builds (host audio -> S3 tokens, insert the event tokens, flow encoder); the pilot uses the cheaper feature-level insertion on existing rows because it needs no host audio | the host text with the tag at the insertion point | for cough, cry, throat; also for more laugh and breath. Pilot: feature-level |
| **replay** | normal rows of the current recipe (MCE, teacher, corpus, zoengjyutgaai), untouched | unchanged | prevents forgetting and keeps tag-free text unchanged |

Rules: events keep their lead-in (section 2); the event comes from a **different** speaker than the host in S rows (that is what gate A2 tested) and the row's `spk_emb` is the host's; each source clip is used for a
limited number of rows (the pilot reuses every event 5 to 20 times); tag rows are a small share of each epoch (start at 10%); **spliced and borrowed rows are never in any evaluation set**.
Alignment needs nothing new: monotonic alignment search (MAS) already places the tag token on the frames that fit it best, and the pause-aware bonus keeps silent frames on pause tokens. The event frames are
not like any phone's mean, so the tag token learns an event mean of its own.

## 4b. Model changes

- `jyutvoice/text/symbols.py`: append the five event symbols **after** the existing symbols (ids 97 to 101, so no existing id moves); `n_vocab` 97 -> 102 in the configs.
- `TextEncoder`: an old checkpoint's `emb.weight` has 97 rows; pad it on load the way `tone_emb` is padded (`text_encoder.py` around line 451), new rows initialised like the existing ones.
- Front end: `clean_text` splits the text at `<laugh>` ... runs, sends the other runs through the normal path (as `clean_text_with_jyutping` already does for Jyutping runs) and puts one token per tag: phone = the event
  symbol, tone 0, word position 0, syllable position 0, language 0, one entry in `word2ph`. Text without tags takes the old code path unchanged.
- Stages (`docs/training.md`): stage 1 (encoder) and stage 3 (ProsodyCFM, whose caches depend on the encoder) must see event rows; stage 2 (the flow duration sampler) learns the event durations from MAS. Changing the
  encoder invalidates the old caches and ProsodyCFM weights (the existing rule).
- API (later): inline `<cough>` in `input`, and SSML `<event name="cough"/>`. ONNX export needs the larger embedding table. Nothing changes for tag-free requests.

## 5. How to judge it

1. **Ear (the judge):** a blind page per tag. For each rendered sentence: is the event there at the tag, is it that event, does it sound like the same speaker, are there seams or clicks? Gate: for laugh, breath and cough,
   at least 60% of renders rated "event there, natural" by the maintainer, for cry and throat clear report the rate.
2. **Measured, as a screen only:** energy and spectral flatness of the tag span against the surrounding speech; no extra spoken syllable inside the span (run22 heard syllables); tag span length against the real events' length.
   Not AST on rendered audio (section 2).
3. **No regression:** tag-free held-out sentences: syllable error rate with run22 within about 0.3 points of the current model; no event appears in tag-free renders (the same energy/flatness screen over the
   pauses). The old e/i issue is separate and is not mixed into this comparison.
4. **Leakage:** the tag must not carry the host speaker or the event speaker: render one tagged sentence with two voices and check that the event takes the voice (listening).

## 6. Pilot

Question: **can the text encoder learn to produce an event from a tag token?** (gates A and A2 only show that the decoder can render events and that rows can be built.)

| step | what | result needed |
|---|---|---|
| P1 | Event library from Emilia-NV shard 0 (already on disk): clips with exactly one non-lexical tag, a locator span, >= 0.5 s lead-in; `decoder_h` of the whole event clip, frames cut at the span +- margin. Hosts: MCE rows (real read speech, many speakers, `decoder_h`, `silence`) with a comma pause | a table: events per tag, lengths |
| P2 | Front end + vocabulary change (section 4b) with unit tests, tag-free text bit-identical | tests pass |
| P3 | Build the S rows (feature-level) and train the encoder (stage 1) from the set-C checkpoint on tag rows 10% + replay, on winrex2 (GPU 2, about 19 GB free) | training loss falls, tag-free validation loss within noise |
| P4 | Render held-out tagged sentences (encoder mean + frozen decoder, true and predicted durations), then ProsodyCFM on the event cache if the mean render is too blurred; ear page | section 5 gates |
| P5 | Decide: build R and token-level S rows at scale, or stop | the maintainer |

### 6.1 Pilot state, 2026-11-13 (P1-P3 done, P4 measured, ear check pending)

- **P1** event library from Emilia-NV shard 0 (`tmp/tagpilot/events.pt`): cough 111, laugh 489, breath 459, cry 67 (cry = the middle 1.4 s of the clip); 15% of the source clips are held out of every training row.
- **P2** front end, vocabulary (ids 97-101), embedding padding on load: 6 tests, tag-free text unchanged.
- **P3** one merged dataset (`tmp/tagpilot/data/pilot`): 2,400 spliced rows (cough 697, laugh 624, breath 605, cry 474; feature-level insertion of an event's `decoder_h` frames into the middle of a real comma pause
  of an MCE row, or into the trailing silence: 42% of the tags are at the end of the text) + 6,000 MCE replay rows; 100 MCE rows kept out as held-out sentences. The `event_span` column makes the alignment give the tag
  token exactly the inserted frames (`monotonic_align.fix_event_rows`, `tests/test_event_span.py`): `maximum_path` reads only the sizes of its mask, so a shaped mask cannot carry the constraint, and the problem is split at
  the span instead. Stage-1 recipe (`configs/event_tags_pilot.yaml`), warm start = the deployed encoder (epoch 014), 12 epochs on winrex2 GPU 2 (about 2 min per epoch). The `<throat>` symbol is untrained (no row has it).
- **Measured (`tmp/tagpilot/render_pilot.py`, encoder mean through the frozen decoder, 4 sentences per tag and slot):** the aggregate validation loss does not move (1.1667 -> 1.1630, prior 0.9424 throughout), because event
  frames are about 8% of the frames of a tag row and tag rows are 29% of the data; judge by renders. Event **length** is learned: predicted tag spans are 0.55 s (cough), 0.55 s (laugh), 0.53 s (breath), 1.23 s (cry),
  against 0.06 s before training and real medians 0.48 / 0.52 / 0.46 / 1.40 s. Event **level** is too low: span RMS in a held-out sentence is -34 dB (cough), -34 (laugh), -48 (breath), -41 (cry), against -18 to -22,
  -16, -39 and -23 dB for the real spliced events (untrained tag: about -52 dB). The same gap appears on training rows rendered with the forced alignment, so it is the encoder mean blurring the events, not a
  generalisation failure. The expected remedy is the one in section 7 (ProsodyCFM on event rows, stage 3).
- **Ear, page 1 (`ear1`, encoder mean only, raw levels):** the maintainer listened to 4 held-out tagged renders (cough mid, laugh mid, cry end, cough end) and rated all 4 "damaged", which on that page meant "the rest
  of the sentence is damaged" (not the event); stopped there. The untagged controls were not rated, so this does not yet say whether the tag or the render path is to blame. Checks made afterwards: (a) syllable error
  rate of the speech outside the event (run22, event span cut out, 32 sentences): tagged 29.0%, tagged with the event 28.5%, untagged control 31.7%, starting checkpoint 28.3 / 29.8%, starting checkpoint + deployed
  ProsodyCFM 30.3 / 29.1 / 28.9%: all at the same floor (code-mixed English sentences), so the tag does not change what is said and this recogniser cannot tell a damaged render from a plain one; (b) spectrograms
  of tagged against untagged renders show the same speech with a longer pause; the model's event spans look wrong (laugh = a harmonic comb, cry = a flat full-band block), the real spliced ones look right;
  (c) page 1 rendered without ProsodyCFM and without the API's loudness levelling (whole-render level varied from -20 to -34 dB), unlike every deployed voice. Page 2 (`ear2`) renders with ProsodyCFM fine-tuned on the
  pilot's rows, levels every clip to -20 dBFS and asks for a rating of the untagged control too.
- **Ear, page 2 (`ear2`, ProsodyCFM fine-tuned on the pilot rows: stage-3 cache of 8,232 rows, 20 epochs from the deployed `prosody_cfm_mix_en`, validation 0.2055 -> 0.2033; levelled to -20 dBFS):** 13 held-out tagged renders
  rated, **0 good**: cough 3 speech; laugh 4 speech, 1 weak; breath 3 weak, 1 speech; cry 1 missing (8 speech, 4 weak, 1 missing). No "damaged" this time, so the first page's verdict was the render path. Gate (60% good for laugh,
  breath, cough): **failed**. Measured span level with ProsodyCFM: cough -22.5 dB (real -18 to -22), laugh -28.8 (-16), breath -38.1 (-39), cry -44.5 (-23): cough and breath reach the real level, yet the maintainer hears
  speech-like sound, not the event, i.e. level is not the problem; the ProsodyCFM samples speech-like content in the span. An automatic screen (run22 syllables inside the span) cannot separate these from real events
  (real spliced events: 0.5-1.25 syllables per clip, the model's: 0.6-0.8), so only the ear judges.
- **Ear, page 3 (`ear3`, real held-out events inserted), first remark:** "all breath are sound like sigh" (the 8 breath items: 4 events labelled Sigh, 4 labelled Breathing). Library: `breath` = 317 Breathing + 142 Sigh clips. Original audio
  of the Breathing clips is mostly unvoiced and quiet (68% with under 10% voiced frames, median -30 dB; Sigh: 43%, -24.5 dB), but after speech tokens -> flow encoder -> frozen decoder two of the four Breathing events fall
  to about -50 dB (near silence) and two come out partly voiced and louder (voiced share 0.21 / 0.09, from 0.00): the frozen path turns a quiet breath into silence or a breathy sigh. Not heard by me, measured only
  (`tmp/tagpilot/breath_vs_sigh.py`). Reading: the class `<breath>` is a sigh in practice (sighs round-trip, gate A 3/3 and 10/10 original); a plain breath is the one event the frozen decoder does not keep. Open: rename `<breath>` to `<sigh>`.
- **Ear, page 3 (`ear3`, a real held-out event put into the tag's frames; ProsodyCFM speech around it), all 32 rated:** cough **8/8 good** (only 2 distinct events were used), laugh **7/8 good** (6 distinct events), breath 0/8 good (7 weak,
  1 damaged: they sound like sighs), cry 0/8 good (6 speech, 2 weak: the library's cry clips contain speech). The 4 untagged controls that were rated: fine. Gate (60% good for laugh, breath, cough): **cough and laugh pass by
  insertion, breath fails, cry fails; throat clear untested** (no events). The same tags failed 0/13 when the model made the sound itself (page 2), so the event audio and the frozen decoder are fine and the learned route is
  what fails. Caveats: only 2 distinct coughs; the sentences, speakers and event positions come from one small set; the events are from Emilia-NV (CC BY-NC-SA 4.0, see the licence note below).
- **Cantonese event library from the storytelling channels (user: "better find them in storytelling channels", 2026-11-13):** all 7,026 locator spans of the 7 story channels (5,297 clips; fetched from Genkai `bursts_v13/story_all/`,
  local `tmp/tags_real/story_all/`) scored with SenseVoice (span +-0.4 s) and AST (+-0.5 s) plus voicing, flatness, level (`score_all.py`). Rules as in section 2, lead-in >= 0.5 s: **laugh 168** (SenseVoice `Laughter`; 145 of them
  from 暴走的陳老C), **sigh 136** (AST max(sigh, gasp) > 0.3 or SenseVoice `Breath`), **cry 17** (AST cry > 0.3), **throat clear 18** (SenseVoice `Cough` or AST throat_clear > 0.3), **cough 0** (SenseVoice Cough 4 and AST
  cough > 0.3: none real; AST breath and cough never exceed 0.3). Median length 0.5 s (frames = span +- 0.1 s, `tmp/tagpilot/build_story_events.py` -> `events_story.pt/json`). On the 34 earlier ear-labelled story clips voicing
  does not separate sigh from filler (sigh 0.36-0.86, filler 0.72-1.0), so precision is only known by ear: ear page 4 (`ear4`, port 8798) inserts 10 events per tag, each once, into held-out sentences.
- **P5 state:** the learned route as built (tag token -> encoder mean -> ProsodyCFM, 2,400 spliced rows, one shard of events) does not pass; do not scale it up on Genkai yet. Alternative under test (page 3, `ear3`): the tag
  puts a **real** event's `decoder_h` frames in the tag's span at inference (retrieval from a small library, not learned; 1,126 events = about 7 MB fp16). `render_pilot.py --insert-real`. Caveats: the library's cry events
  are the middle 1.4 s of cry clips and may contain speech; held-out events are few (cough 16, cry 12), so some are reused; feature-level splice was the weaker splice method in gate A2.

### 6.2 Cantonese story-channel events, and what was built (2026-11-13)

- **Ear, page 4 (40 items, each event once, inserted into a held-out sentence):** laugh **10/10 good**; throat clear 4/10 good (the good ones: AST throat-clear score 0.65 or more, all 3 of them heard; all 5 events under
  0.5 were weak, whatever the slot); sigh 2/10 good, 8 weak; cry 1/10 good, 8 weak, 1 speech. So the story channels give a laugh library (168 events) and a small throat-clear library (5 events with AST >= 0.6,
  3 of them heard good, 2 not yet heard). Sigh and cry from these channels are not usable; Emilia-NV sighs sounded like sighs but are licence-bound; cough exists only in Emilia-NV.
- **Built (uncommitted):** the learned route is NOT used. `jyutvoice/text/events.py` (split a text at the five tags), `jyutvoice/utils/event_library.py` + `scripts/build_event_library.py` (a directory with
  `library.json` + `library.npz`: float16 flow-encoder frames, each event with its source clip; `tmp/tagpilot/library_v1`: laugh 168, throat 5, 718 KB), `jyutvoice.utils.onnx_infer.insert_events` and the
  `events=` argument of `synthesise_wave` (frames put into the acoustic model's output before the flow decoder; `trim_pad_edges` sees the event as a sound), the API (`Chunk.events_before/after`, `EVENTS_DIR` or
  `<ONNX_DIR>/events`, 400 for a tag the server lacks) and `infer_onnx.py` (`--events_dir`). The text encoder, ProsodyCFM and the duration model are untouched, so nothing is retrained and the deployed encoder (97 symbols)
  is the one used. Position: the text is cut at the tag; the sound goes behind the last token of the chunk before it (after its comma pause), or ahead of the first chunk. 13 tests (`tests/test_event_insert.py`,
  two in `tests/test_api.py`); the rest of the related suite still passes (318 + 216).
- **Ear, page 5 (the feature as used, 15 held-out sentences, several speakers; `tmp/tagfeat/ear5`, answers `ear5_answers.json`):** **13 of 15 good**: laugh 8 good + 1 seam (tag at the start), throat clear 5 good + 1 seam
  (after a comma). Gate (60% natural): passed. Measured at the two seams: not a sample click (the jump at the join, 0.066, is far below that file's 99.9th percentile of 0.241); the sound level and the silences around the event
  look like those of the good items, so what was heard is probably the restart of the speech after the sound (the speech after a tag is a separate chunk). Not fixed.
- **Not decided / not done:** deployment (the library has to be put into the API's model directory and the container restarted); ear check of the feature as used (page `tmp/tagfeat/ear5`, port 8801: tags at the
  start, after a comma and at the end, several speakers; the speech and the sound are now rendered in separate chunks, so the seams are what is judged); sigh / cough / cry / breath sources; `<breath>` is a sigh in
  the Emilia-NV audio; the text encoder's own tag symbols (ids 97-101, the pilot) stay in `symbols.py` for training but the deployed route does not use them.

## 7. Risks and open decisions

- **The encoder mean is deterministic:** it may render a blurred average event; ProsodyCFM (stage 3) is the planned fix and is part of P4.
- **Few distinct events:** shard 0 gives about 200 coughs and 70 cries. A pilot can show learnability, not diversity. The other 17 Emilia-NV shards (22 GB, not downloaded) would give about 3.7k coughs and 1.3k cries.
- **Feature-level splice is the weaker method** (7/13 against 10/14); it is used in the pilot only because it needs no host audio. Real builds should use token-level splicing.
- **Cry is the weak tag:** 3 of 6 survive the decoder copy intact, 2 are garbled.
- **Merged `<breath>`:** separate `<sigh>` later if a detector can split them.
- **Licences (not legal advice):** Emilia-NV audio is CC BY-NC-SA 4.0 (non-commercial, share-alike); the maintainer says JyutVoice is research-only. If that changes, drop the `source=emilia-nv` rows and the
  models trained on them have to be reconsidered. SenseVoice (FunASR Model Open Source License), AST (BSD-3), LAION locator (Apache-2.0) and VoiceCLAP (CC-BY-4.0) have no such limit. The Speech Event Detector
  (CC BY-NC-SA) was not used. Drama 3 outputs are excluded (section 2). The YouTube story-channel clips are part of `final_v13`, whose consent status is tracked separately.
