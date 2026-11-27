# Semantic prosody (branch `semantic-prosody`)

**Status (2026-10-21): the pipeline is written and tested; nothing has been trained on real data yet, and nothing in the deployed path (ONNX, API, playground) uses it.**
Two open problems that should be settled before the first real-data run are in [Plan and open issues](#plan-and-open-issues-2026-11-05): who owns word segmentation, and prosody that follows the speaker x-vector instead of the text. A third item, a learned (VAE / codebook) delivery code for emotion-like energy and pitch, is a proposal that waits on those two (section C). Section D (2026-11-06) is the direction for the next version: no pydips, and duration and prosody reading one shared latent built from a text encoder and the phone encoder.
Read [decisions-and-known-issues.md](decisions-and-known-issues.md) first for why: the model has no idea what the words mean. The text encoder gets phone ids, tone,
language and positions, nothing else; homophones are identical, `！` and `？` barely trained, and BERT features fed to the encoder (`bert_dim`) gave no measurable gain on
the metrics that exist (which cannot see expressiveness). This branch adds a way to say *how* a sentence is said, without touching *what* is said.

## Design

Two streams. The phone stream is unchanged (frozen `TextEncoder`: readings, `mu_x` anchor, intelligibility cannot regress). A second, small **semantic stream** reads the
text units and conditions the prosody stages only:

```
phones, tones, lang, positions --> TextEncoder (frozen) --> x_enc, mu_x ----------------------------------+
text units (character / English word / mark) --> SemanticEncoder --> per-unit vectors + sentence style --+--> ProsodyCFM (FiLM, zero-initialised) --> decoder_h
                                                       |
                                                       +--> heads: energy, pitch, stretch, pause (measured), valence, arousal, emphasis (LLM labels)
```

- **Unit** = one entry of g2p's `word2ph`: a Chinese character or mark, an English word, the `_` separator between English words, and a pad at each end.
  `jyutvoice/prosody/units.py` rebuilds the unit strings (`unit_strings`) and maps every phone position, with or without interspersed blanks, to its unit (`position_units`).
- **Targets are measured from real speech**, per unit, from the audio and the alignment the cache builder already has (`jyutvoice/prosody/heatmap.py`):
  energy (dB relative to the utterance's median speech level), pitch (semitones relative to the utterance's median F0, pyworld DIO + StoneMask), stretch (log of frames over the
  frames the phones usually take, relative to the utterance's own pace), pause (frames in silent runs of at least 100 ms; shorter dips are stop closures). Energy and pitch
  have what the phone (energy) and the tone (pitch) explain on average **taken out** (`fit_baselines`, shrunk toward 0 for rare symbols): the encoder already knows those, the
  targets keep only the part that depends on the meaning. Pads, separators and marks have no speech targets (they are silence) but do have a pause target.
- **Labels come from an LLM** (`jyutvoice/prosody/llm_labels.py`, `scripts/label_words_llm.py`): valence (-1..1), arousal (0..1), emphasis (0..1) per word, judged in context. A generic
  BERT does not carry this (probe on the user's Cantonese ModernBERT: polarity accuracy 0.61-0.74 on hand-written words, `唔` negation ignored, antonyms as close as synonyms), so the
  meaning has to be supervised. The labeller is any OpenAI-compatible endpoint (a local vLLM works; the text does not leave the machine unless the URL says so). The model segments the
  sentence itself; its words must spell the normalised text exactly (checked, wrong answers sent back with the error, then dropped).
- **Conditioning** is FiLM on ProsodyCFM's condition (`ProsodyCFM(sem_dim=...)`): `cond * (1 + gamma) + beta`, no bias and zero weights, so a warm-started model is **exactly** the
  old model at step 0 and `sem_y=None` (or all zeros) is exactly the old path. In training a share of the batch (`--sem-dropout`) gets zero semantic input.
- **Control** (`--ctrl`): the per-unit energy and pitch, standardised, plus known-flags, join the semantic frames as four extra channels. Training feeds the *measured* values
  (with `--ctrl-dropout` blanked rows); at inference they come from the heads' predictions or are overridden per word, which is the control surface ("this word louder").

Not done: conditioning the **duration sampler** (stretch and pause targets exist but only ProsodyCFM consumes semantics so far), the ONNX/API path, the control UI, and BERT features
as encoder input (`SemanticEncoder(feat_dim=...)` supports them; the cache builder does not produce them). pydips is not used.

## Plan and open issues (2026-11-05)

Nothing below is done or measured unless it says so. Order: A1 and B1/B2 need no training and only the already deployed models, so they come first; the first real-data run (Pipeline, step 3)
waits for their outcome, because both change what the run should feed or report.

### A. Word segmentation has three owners that can contradict

**Problem.** Three places derive word structure from the same sentence, independently:

| where | what it does with words | used for |
|---|---|---|
| pydips (`jyutvoice/utils/onnx_infer.py`, the dataset builders) | cuts Chinese into words; g2p looks each chunk up in ToJyutping and writes `word_pos` | **which phones exist** (readings); the phone stream is frozen, so this is the authority for what is said |
| the LLM labeller (`llm_labels.py`, prompt "Split the sentence into words") | cuts its own words, rates each | valence / arousal / emphasis targets, broadcast to every character of its word |
| `SemanticEncoder` | reads single characters, gets no boundary input | learns its own grouping, implicitly |

They can disagree. Example: the LLM calls `開會` one word (hold a meeting) while pydips cuts `開 會`, so g2p reads 會 as `wui5`. The labels then describe one meaning and the phones carry another, and the
pitch baseline (removed per tone, `fit_baselines`) is taken from the tone of the wrong reading. At inference there is no LLM and nothing compares the encoder's grouping with pydips's. Alignment itself does not
break (labels are per character), so the damage is silent. How often it happens is **not measured**: the development machine has no `pydips` and no `labels.jsonl` exists yet.
Related facts: the model ignores `word_pos` (flattening it changed nothing), so segmentation matters through readings only; `--segmentation clause` (cut at punctuation, let ToJyutping choose words) changes about
0.5% of readings with the real segmenter, direction unknown; pydips is a native dependency whose batch call segfaults under concurrency (see decisions-and-known-issues.md, front end not thread-safe).

**Proposal (awaiting the maintainer).** Make pydips the single segmentation for everything built from it, and let the labeller rate pydips's words instead of cutting its own.
**Superseded in direction by section D (2026-11-06): the next version removes pydips.** If D is adopted, A2 and A4 are not needed; A3 stays as the gate for removing pydips; A1 is only needed to size the readings the labeller's cuts and ToJyutping's chunking disagree on, and it matters less because the labels are per character.

| step | what | needs | decides |
|---|---|---|---|
| A1 | Measure. Label 2-5k sentences with the current prompt. Report (a) the share of sentences where a boundary of one segmentation falls inside a word of the other, (b) the subset where reading the LLM's words as the g2p chunks changes a reading, in syllables per thousand. | a machine with pydips and an LLM endpoint | whether A2 is needed: compare (b) with the 0.5% clause-vs-pydips figure |
| A2 | If it matters: `label_words_llm.py` passes the pydips words (English phrases whole) and asks for ratings per given word; `align_words` already checks that the words spell the text. Add the segmentation mode to the stored record, relabel (resumable). | A1 | labels agree with the phones by construction |
| A3 | Reading comparison `--segmentation clause` vs `pydips` with the **real** segmenter (never a stand-in, see evaluation.md): syllable error rate, then listen to the ~0.5% that differ. | pydips machine, `scripts/synth_compare.py` | whether pydips can leave the API image and the thread-safety workaround |
| A4 | Optional, later. Distil pydips's segmentation tags into the semantic model as a second head so one small model gives both the word cuts for g2p and the semantic vectors. pydips is an ELECTRA-small (6 layers, q4_0 GGUF, 3.5 MB) and the Python wrapper exposes only the 4-tag head, so this needs the original PyTorch checkpoint or a dequantised GGUF (the `gguf` package is third-party: ask first). | A1-A3, checkpoint | replace pydips only after tag agreement **and** identical readings on held-out text |

The semantic encoder does not replace pydips as built (it never chooses a reading); A4 is the only way the two merge.

### B. Prosody follows the speaker x-vector, not the text

**Symptom (maintainer, 2026-11-05).** With a reference whose delivery is less dramatic, the output has hardly any prosody: it sounds like the phone-level mean. Not yet measured by us on a controlled set.

**What the code and earlier measurements already say.**
- The x-vector reaches four places: the encoder (so `mu_y` and `h_text_y` already carry it), the duration sampler, ProsodyCFM (`spk_proj(g)`, a per-frame bias on the condition, `prosody_cfm.py`) and the decoder's
  affine layer. The semantic FiLM (`cond * (1 + gamma) + beta`) comes after that bias and its gamma/beta depend on the text units only, so the semantic path never sees the speaker but acts on a condition
  that already encodes the speaker's register.
- The x-vector is computed **from each row's own clip** (`jyutvoice/data/zjg_build.py`: `get_spk_embedding(a16, ...)`; the other builders use the same CAMPPlus model), and within one speaker it linearly predicts a
  held-out clip's delivery (F0 mean R2 0.87, speaking rate 0.68, level 0.67, F0 spread 0.50; analysis of 2026-10-24, actor set). So in training the condition tells the model how expressive *this clip* is, and the
  text does not have to explain it. This is the shortcut suspected here; it is consistent with the symptom but not shown to cause it.
- Earlier diagnosis (2026-10-21): a clip with flat delivery (`yue-low-2`) rendered monotone (pitch spread 2.1 st against 3.6-4.1 for corpus clips); giving the prosody stages a corpus speaker's x-vector fixed pace
  and pauses but **not** the flat pitch. So at least part of the flatness is not in the prosody stages (decoder or voice), or the encoder's own x-vector input carries it.
- `prosody_strength` (default 0.75, API maximum 1.0) blends the ProsodyCFM output towards the encoder mean `mu_y`: it can only take prosody away, never add it. `cfg_scale` > 0 inflates the movement a little
  (std ratio 1.13 at 0.5 according to the sampler's docstring) but was not validated for this.
- The control targets (`--ctrl`) are relative to the utterance's own median, so they are speaker-independent by construction; but a flat speaker's rows have small excursions, so predicted values for that voice
  will be small unless overridden.

**Hypotheses.** H1: ProsodyCFM uses the x-vector as an expressiveness lookup. H2: the clip-level x-vector leaks the target clip's own delivery in training (the mechanism of H1). H3: even with a working semantic
stream, the speaker bias caps the excursion it can produce. H4: the flatness is in the decoder/voice and the prosody stages are not the lever.

| step | what | needs | decides |
|---|---|---|---|
| B1 | Measure the symptom. References sorted by delivery range (the 24-ref actor set, corpus clips, the playground voices), the same sentences with sentiment contrast (好高興 / 好嬲) and fixed seeds. Per render: pitch spread, F0 liveliness, energy dynamics (`jyutvoice/prosody/heatmap.py`), and the same with `use_prosody=False`. Report render range against reference range, and the happy-minus-angry difference per reference. | deployed models, CPU | how strong the effect is, and whether the text effect shrinks on flat references |
| B2 | Decoupling probe, no training: feed the duration sampler and ProsodyCFM the x-vector of a dramatic clip while the encoder and decoder keep the flat clip's (and the reverse). Needs a separate x-vector argument per stage in `onnx_synth.py`. | B1 | H1 vs H4: if range returns, the lever is ProsodyCFM/duration; if not, it is the encoder input or the decoder |
| B3 | Training fixes for ProsodyCFM (and the sampler), chosen by B2: (a) a speaker-level x-vector (mean over the speaker's clips) instead of the clip's own, which needs a speaker id column the datamodule does not have yet (`episode` exists only for zoengjyutgaai); (b) x-vector swap and **independent condition dropout**: with probability p give a row another clip's x-vector of the same speaker, or zero only `spk_proj`'s term (today `cfg_dropout` zeroes the whole condition at once and `sem_dropout` zeroes only the semantic input, so neither pushes delivery from the speaker into the text), so within-speaker delivery has to come from the text. Dropout alone only makes the model work without the speaker; the swap is what removes the clip's own delivery from the condition. At inference, **guidance on the semantic condition**: `v = v_nosem + w * (v_sem - v_nosem)`, which `sem_dropout` already trains the null branch for (2 passes of the 3.6M-parameter ProsodyCFM); `w` > 1 amplifies the text-driven movement whatever the speaker bias does. Not implemented; the existing `cfg_scale` guides towards the whole condition, not the text; (c) a bottleneck on `spk_proj` (low rank or norm penalty); (d) `--ctrl` as the explicit expressiveness input. | B2, GPU | pick by the gate below |
| B4 | If H4: the prosody stages are not the lever. Options already on the table: the decoder prompt (open, see decisions-and-known-issues.md) and per-word control overrides beyond the speaker's own range (extrapolation is untested). | B2 | |

**Reference: how often others zero the condition (searched 2026-11-06).** Read from the source code unless marked "snippet" (a search-result summary, paper not read).

| model | what is dropped | rate | guidance at inference |
|---|---|---|---|
| [F5-TTS `cfm.py`](https://raw.githubusercontent.com/SWivid/F5-TTS/main/src/f5_tts/model/cfm.py) | `audio_drop_prob` drops the audio context only; a second, **independent** draw `cond_drop_prob` drops audio and text together (code comments call them Voicebox's `p_drop` and `p_uncond`) | 0.3 and 0.2, so the audio context is dropped about 44% of the time (derived: 1 - 0.7 x 0.8) and text 20% | `cfg_strength` 1.0: `pred + (pred - null_pred) * cfg` |
| [CosyVoice2 `cosyvoice2.yaml`](https://raw.githubusercontent.com/FunAudioLLM/CosyVoice/main/examples/libritts/cosyvoice2/conf/cosyvoice2.yaml) | `mu`, the speaker vector and `cond` zeroed **together**, one mask per row (our `flow/flow_matching.py` does the same) | `training_cfg_rate` 0.2 | `inference_cfg_rate` 0.7 |
| this repo (`prosody_cfm.py`, `flow_duration_predictor.py`) | the whole condition at once, one mask per row | `cfg_dropout` 0.15 | `cfg_scale` off by default |
| [Ho & Salimans, classifier-free guidance](https://arxiv.org/abs/2207.12598) | the conditioning, replaced by a null | snippet: typically 0.1 to 0.2, swept in the paper; the paper's own recommended value not read | |
| [Learnable CFG null embeddings for controllable speech](https://arxiv.org/pdf/2609.25411) | each condition dropped **independently**; speaker and text guided with separate weights | snippet: 0.1 each | separate weights per condition |
| [DMP-TTS](https://arxiv.org/pdf/2512.09504) | **chained**: style first, timbre only when style is already dropped, text only when both are; aimed at the timbre / style entanglement | snippet: probabilities not found | chained guidance, one strength per level |
| [VoiceLDM](https://arxiv.org/pdf/2309.13664) | description and content conditions dropped independently | snippet: not found | dual guidance |
| [Voicebox](https://arxiv.org/abs/2306.15687) | (original source of F5-TTS's `p_drop` / `p_uncond`) | not read: the PDF fetch returned no text | |

Also found: [ICLR 2025 "No Training, No Problem"](https://proceedings.iclr.cc/paper_files/paper/2025/hash/bf331c87e29f473b610336f00fe1cb51-Abstract-Conference.html) argues for independent condition guidance **without** dropout training (snippet only), and
[Towards Flow-Matching-based TTS without Classifier-Free Guidance](https://arxiv.org/pdf/2504.20334) changes the F5-TTS training target so inference needs one pass instead of two (relevant to the speed goal; not read).

What it means for B3 b: F5-TTS is the closest precedent for dropping one condition term more often than the whole condition (two independent draws, the audio context at 0.3 on top of the joint 0.2), which is the shape proposed for `spk_proj`'s term. Our 0.15 and CosyVoice2's 0.2 sit in the usual
0.1 to 0.2 range but zero everything at once. A starting value for the x-vector term is 0.3, **not validated for this model**; the rate is a B3 experiment. DMP-TTS (chained) and the independent-drop papers are the references for separating speaker from delivery; none of the sources measured the flat-reference symptom of B.

**Gate for any B3 candidate.** The semantic run must still satisfy `val < none` and `shuffle > val`, and this must now be **reported per delivery bucket** (flat / mid / dramatic references or speakers), not
only overall; the B1 curve must flatten (render range less tied to reference range) without losing speaker similarity (CAMPPlus cosine to the reference) and with syllable error within about 0.3 points.
Paired listening by the maintainer is the final judge.

**First real-data run.** Add the per-bucket report to `train_prosody_cfm.py` / `eval_semantic_prosody.py` before it, so the run answers B and not only the overall gate.

### C. A learned delivery code (VAE / codebook) as the emotion channel

**Idea (maintainer, 2026-11-06).** Speech is phones plus prosody, and emotion sits close to prosody, mostly as energy and pitch movement. Instead of hand-defining the control channels, learn a small set of
discrete (or low-dimensional) **delivery tokens** without labels: a posterior encoder reads the clip's prosody, a bottleneck quantises it, and ProsodyCFM is conditioned on the code. Status: **a proposal, nothing
written, nothing measured.** It is the unsupervised counterpart of the measured heatmap (`--ctrl`) and the LLM labels, and it is the cleanest way to give B3 a place to put within-speaker delivery.

**Why it fits.** Today delivery enters only through the clip's own x-vector (B above), so a flat reference gives flat output and no other voice can borrow a clip's delivery (emotion and voice are confounded; the
2026-10-24 style swap leaked identity, see the emotion-from-reference memory). A code gives delivery its own channel: in training it comes from the clip itself, at inference from a prior predicted from the text
(the semantic encoder's heads, extended), from a reference clip, or from the user. With delivery in the code, the x-vector can be made speaker-level (B3 a) and stop carrying the clip's expressiveness.

**Design sketch (not decided).**
- **Input to the posterior encoder: speaker-normalised prosody features only, never the mel.** Per-frame (50 Hz) F0 in semitones relative to the utterance median, energy in dB relative to the utterance's speech level,
  optionally spectral tilt for voice quality (energy and pitch alone miss breathy / pressed delivery), with voiced flags; the encoder also gets the phones and tones, so the code can hold only what the text does not already explain.
  `heatmap.py` already gives the speaker-relative per-unit versions; the per-frame contours are new.
- **Granularity.** Per-unit means are already in the cache and already exposed by `--ctrl`, so a code over those same numbers adds nothing. The new information is contour shape within a word or phrase, rhythm, and
  the combination of the knobs. Candidates: one code per word or phrase (matches the per-unit control design, composes with FiLM), plus an optional sentence-level code for arousal. Pick by the first experiment, not by argument.
- **Quantiser.** Plain VAE and VQ-VAE both tend to collapse (posterior collapse, dead codes). Prefer FSQ (a few levels per dimension, no codebook to collapse) or EMA-VQ with dead-code reset, with a deliberately small bottleneck (tens of codes, a few dimensions).
- **Where it plugs in.** As extra semantic channels into the existing FiLM path (`ProsodyCFM(sem_dim=...)`), like the `--ctrl` channels; `SemanticEncoder(feat_dim=...)` already takes per-unit features, so the per-unit posterior is a short step from
  existing code. The code gets its own dropout so a null branch exists for guidance (B3 b; rates others use are in the reference table in B).
- **Prior.** A head on the semantic encoder predicts the code distribution from the text; sampling from it gives text-driven delivery, a reference clip's code gives transfer, a hand-picked code gives control.

**Risks.**
1. **Leakage.** The code carries whatever is easiest to carry: the speaker's pitch level, the phone identity, or the clip's absolute loudness. Mitigation: speaker-relative inputs, the small bottleneck, phone conditioning on the encoder side, and a **probe**:
   train a classifier from the code to speaker id and to the phone sequence; both must be near chance.
2. **Shortcut stays.** If the x-vector still tells ProsodyCFM how expressive the clip is, the model can ignore the code. This is why C depends on B2/B3 (speaker-level x-vector or swap) and is not a replacement for them.
3. **Uninterpretable tokens.** (Section E proposes Drama 3 takes, verified by measurement, as a source of names and of range; blocked until its licence question S0 is answered.) Unsupervised codes will not be named "angry". Name them afterwards by correlating with the measured stats (pitch range, energy dynamics, rate) and the LLM valence / arousal labels. SenseVoice emotion tags are saturated on the actor domain
   (ANGRY for ~95% of clips), so they cannot name codes there.
4. **Data range.** The code learns only what varies in the data. Monologue and news style gives pace, range and emphasis variation, not anger or joy; the actor set (zoengjyutgaai) has the range but one speaker (and confounds speaker with delivery).
5. **Control vs code.** Per-unit `--ctrl` stays the explicit control surface; the code is for what the knobs cannot say. Do not remove `--ctrl` for it.

| step | what | needs | decides |
|---|---|---|---|
| C0 | Wait for B1/B2 (is ProsodyCFM even the place to fix flat delivery?) and for the first real-data semantic run. | B1, B2 | whether C is worth starting |
| C1 | Cheap offline probe, no change to ProsodyCFM: extract per-frame F0 / energy contours from the cache clips, train the posterior encoder with a small decoder that reconstructs those contours from (code, phones, tones, text units). Report code usage, reconstruction error against the per-unit-mean baseline (the bar the code must beat), leakage probes (speaker, phone), and code-to-measured-statistic correlations. | cached audio, a GPU, minutes of training | whether the code holds information beyond the knobs, and how much speaker it leaks |
| C2 | Condition ProsodyCFM on the code (extra FiLM channels, own dropout), train with the swap/dropout of B3 b. Compare with the `--ctrl` (measured-knob) run as the oracle. | C1, B3 | gate below |
| C3 | Prior: predict the code from the text (semantic heads), and the reference-clip path (encode a clip's contours, apply to another voice). | C2 | whether it is usable without a reference |

**Experimental items (C is research, not a feature).** Each row is an open choice with no known answer; none is decided by argument. Run them small (C1 scale, cached features, minutes on one GPU) and keep a one-line result per row in this table or in decisions-and-known-issues.md.

| id | question | variants to compare | measured by |
|---|---|---|---|
| E1 | Which quantiser survives? | plain VAE (KL), VQ-VAE with EMA and dead-code reset, FSQ; same bottleneck size | codebook usage / perplexity, reconstruction error, number of dead codes |
| E2 | How small a bottleneck? | 8 / 16 / 64 codes (or 2 / 4 / 8 FSQ dimensions) | reconstruction vs leakage probes; too big leaks speaker and phone, too small is the per-unit-mean baseline |
| E3 | Which granularity? | one code per sentence, per phrase (punctuation or pause cut), per word (unit), per 4-frame block | reconstruction error against the per-unit-mean baseline; then the C2 gate |
| E4 | Which input features? | F0 + energy; + spectral tilt; + voiced flag and pause; with / without phone and tone conditioning in the posterior encoder | leakage probes (phone accuracy from the code), correlation of codes with measured statistics, listening for breathy / pressed delivery |
| E5 | How to stop speaker leakage? | speaker-relative inputs only; + gradient-reversal speaker classifier; + swap training (code from another clip of the same speaker) | speaker-id probe accuracy from the code (target: chance), speaker similarity of renders |
| E6 | How to inject? (the duration sampler gets the code in every variant: pacing and pauses carry delivery, see D) | extra FiLM channels with the semantic path; additive on the condition like `spk_proj`; through the shared text vectors of D (both consumers read the same `T_u` and `z`) | gate of C2; whether stretch and pause follow the code (they are not in ProsodyCFM today) |
| E7 | Does the code beat the knobs? | code vs `--ctrl` measured per-unit energy / pitch vs both | `val` against the measured-knob oracle, per delivery bucket |
| E8 | Can a text-only prior predict the code? | semantic head as a classifier over codes vs a regression on the code embedding; sampling temperature | held-out code accuracy / log-likelihood; render range with the prior against with the true code |
| E9 | Does a code transfer between voices? | encode a clip, decode with another speaker's x-vector (needs B3 a); compare with the x-vector style swap that leaked identity | speaker similarity to the target voice, measured energy / pitch of the render against the source clip |
| E10 | How is the learned code related to emotion? | correlate each code with LLM valence / arousal labels and measured statistics; cluster the codes | which codes can be named; a code with no stable correlation is kept as "unnamed", not forced into a label |

**Gate for C2.** The existing gate carries over: real code must beat a shuffled code, which must beat no code (`val < none`, `shuffle > val`), per delivery bucket as in B. In addition: setting the code must move the *measured* energy and pitch of the render monotonically
(a controlled sweep), leakage probes stay at chance, speaker similarity is kept, and syllable error stays within about 0.3 points. The run with the measured knobs (`--ctrl`) is the bar the code has to add something over. Maintainer listening is the final judge.

### D. Next version: no pydips, and one shared latent for duration and prosody

**Direction (maintainer, 2026-11-06).** Remove pydips. Two **parallel encoders**: a **text encoder** (mainly semantic) and a **phone encoder** (mainly phones), each fed by the front end. Downstream, **duration and prosody** both read what the two encoders produce.
Status: **a proposal; nothing written or measured.** It folds section C's code into the shared side input and replaces most of section A. Naming here: "phone encoder" = today's `TextEncoder` class, "text encoder" = today's `SemanticEncoder`
(it reads units, not phones).

```
front end (normalise, g2p) --> units (character / English word / mark) + unit-to-phone map --> text encoder  --> T_u  (per unit)
                           '-> phones, tones, lang ----------------------------------------> phone encoder --> x_enc, mu_x  (per phone token)

T_u is expanded to phone-token rate once with the map (`position_units`), shared by both consumers:
  duration sampler (FlowDurationPredictor)  reads  x_enc  + expanded T_u + z + x-vector     (new: today it gets no semantic input)
  ProsodyCFM                                reads  mu_y, h_text_y + expanded T_u + z + x-vector   (as today, through FiLM)
```
The encoders never see each other; each consumer combines the two streams itself, with zero-initialised conditioning (FiLM, as ProsodyCFM has today). "Shared latent" here means both consumers read the **same two encoder outputs and the same delivery code `z`**,
so there is no fused tensor inside the phone encoder. Sampling order: `z` (a prior from the text, section C) -> durations given the streams and `z` -> frames given the streams, `z` and the durations. Pacing and pitch then come from the same text vectors
and cannot disagree about the meaning. The front end has to hand over the unit-to-phone map (`word2ph` already gives it); `word_pos` has no source once pydips is gone, so the phone encoder is fed a constant for it (flattening it changed nothing; `syllable_pos` is
not yet ablated, see decisions-and-known-issues.md).

**D1. Removing pydips.** What pydips decides today: (a) the Chinese word cuts that give ToJyutping its context, so the **readings**; (b) which words `colloquial.py`'s single-character-word rules see (the 2026-10-19 reading probe showed these rules fire inside
compounds when the segmenter is a character-level stand-in); (c) `word_pos`, which the model ignores (flattening it changed nothing); (d) the text of every training row (the builders cut with pydips before g2p). It does **not** decide the units: `word2ph` is per character, so
the semantic stream and the labels are unaffected. Without pydips, one owner of readings is left, as in A. Two ways to get readings:

| option | what | cost | state |
|---|---|---|---|
| R1 | ToJyutping on whole clauses (`--segmentation clause`, already in `synth_compare.py`): its own lexicon matching picks the words. No model. | removes the native dependency, its thread-safety workaround and the 3.5 MB model; about 0.5% of readings change against pydips (direction unknown); the colloquial rules that depend on word cuts must be rechecked | available now |
| R2 | The text encoder picks the reading of a polyphonic character from context among the lexicon's candidates, trained on **heard** Jyutping (run22 output for speech-dataset-final, see the heard-Jyutping memory). The chosen readings are the phone encoder's input; in training the phone encoder sees g2p / heard readings. | one more head; needs a per-character candidate list and an alignment of heard syllables to characters (neither checked) | later, only if R1's reading errors matter |

Recommend R1 first, gated by A3 (the real segmenter, on a machine that has it). Rows already cached were built from pydips readings: rebuild the phone ids with the new reader (text only, no audio) so training sees what inference will produce.
Under R2 the readings and the meaning labels come from the same encoder, so the A contradiction cannot arise; under R1 ToJyutping's chunking is the only owner of readings and the labeller's own cuts never touch them (labels are per character).

**D2. The shared latent.**
- **Consumer-side, zero-initialised fusion.** Each consumer applies its own FiLM (zero weights, no bias) from the expanded `T_u`, so the first step reproduces the shipped model exactly and, with the phone encoder frozen, intelligibility cannot regress. The phone encoder is unfrozen only if a gate fails. The alternative, fusing once into the phone encoder's output (`x_enc + W(T_u)`), makes one tensor but lets the text change what the phone stream means; it is X5.
- **Both consumers read the same text vectors.** The duration sampler gets the semantic input it does not have today; ProsodyCFM keeps its FiLM. The stretch and pause heads then supervise the same vectors that the energy and pitch heads do.
- **Training changes.** Today the sampler is trained on a frozen encoder and ProsodyCFM later on cached features, separately. Sharing the text vectors needs the text encoder, the two conditioning layers, the sampler and ProsodyCFM trained together on the cached frozen phone-encoder features (alignment durations are already in the cache). One new knob: the weight between the duration loss and the prosody loss.
- **The delivery code (C) is a side input to both consumers**, and the swap / dropout of B3 b applies to both stages.
- **Still to do for the API:** the text encoder and fusion in the ONNX graph, a `sem` input on the sampler, `onnx_synth.py`, and a pydips-free image.

**D3. Experiments and gate.**

| id | question | measured by |
|---|---|---|
| X1 | Does dropping pydips (R1) change readings and intelligibility? | syllable error and agreement with heard Jyutping, pydips against clause, held-out text; listen to the differing ~0.5%; run on a machine with the real segmenter (A3) |
| X2 | Does a sampler that reads the text vectors follow the text? | measured stretch and pause per unit against the sampler's output on the happy / angry sentence pairs; `val < none`, `shuffle > val` per delivery bucket (as in B) |
| X3 | Does one text encoder trained by both losses beat two separate ones? | joint training against a separate text encoder for the sampler and for ProsodyCFM: loss, the correlation of lengthening with pitch emphasis on stressed words, listening |
| X4 | How should the duration and prosody losses be weighted? | duration error and frame-level loss across a few weights; syllable error within about 0.3 points |
| X5 | Where do the two streams meet, and is the phone encoder frozen throughout? | consumer-side FiLM with a frozen phone encoder (default), against fusing once into `x_enc`, against an unfrozen phone encoder: intelligibility, speaker similarity, the X2 / X3 measures |

Order: R1 and the pydips-free path can be tried at any time, but A3 gates removing pydips from the deployed API. X2 to X5 wait for B1/B2, because the x-vector shortcut (B) would otherwise hide whether the text vectors are used at all.

### E. Synthetic delivery data from Drama 3 (proposal, 2026-11-10; nothing generated)

**Idea (maintainer, 2026-11-10).** Use Fish Audio's Drama 3 (`fishaudio/drama-3-int4`, served on the AISS pod, see the Drama 3 memory) to generate training clips with controlled delivery. The maintainer wrote "Drama4"; no model of that
name is on the Hub (org listing of 2026-11-10: drama-3, drama-3-int4, s2-pro, s1-mini, fish-speech-1.x), so this section assumes Drama 3. Our decoder stays HiFT (codec comparison of 2026-11-10: equal ASR round trip, mixed
objective metrics, Fish's decode path about 4.8x the compute, licence blocks the product). Only the Drama 3 **audio** would be used, resampled into our own 24 kHz mel pipeline.

**Why it might help.** B and C both need delivery that varies **within one speaker and one text**, which real data hardly has (C risk 4: the actor set has the range but one speaker and confounds speaker with delivery; the corpus gives
pace and range variation, not anger or joy). Drama 3 can render one sentence in one cloned voice under different style prefixes, point tags and scoped tags, so the pairs it gives (same text, same speaker, different delivery) are
direct material for the B3 b swap / dropout, the C1 leakage probes (a code that sees delivery, not speaker or phone, is exactly what such pairs test), the per-bucket gate in B and the X2 check.

**Control tokens: learned by a VAE, or taken from Drama 3? (maintainer, 2026-11-10: "we wanted a VAE to learn the control tokens, now we can use Drama 3 for it").** Section C learns an unlabelled delivery code, and its two weak points are risk 3 (the tokens
are unnamed) and risk 4 (real data lacks the range). Drama 3 addresses both, but its prompt is not the same thing as what the audio does, so there are three ways to use it:

| option | what | strength | weakness |
|---|---|---|---|
| V | C as written: unsupervised code (FSQ / VQ) over measured prosody features of real clips | learns what is actually in the audio; needs no labels | tokens unnamed; range limited to real data |
| T | Supervised tokens: the Drama 3 prompt is the label (plain, excited, angry, sad, whisper, slow, emphasis), ProsodyCFM is conditioned on the token | named from day one; controllable by name; matched pairs by construction | **the prompt is not the truth**: 65% to 80% of whisper takes are not whispered and `[amused]` showed no clear change in the one take tested, so failed takes carry the wrong label; the vocabulary is fixed by what Drama 3 does; its non-speech tags (`[sighs]`, `[laughs]`, `[gasps]`) are audio events, and the frozen phone stream has no tokens for them, so a prosody token cannot produce them |
| H | Hybrid: the code of V (FSQ over measured features), trained on real clips plus the **verified** Drama 3 takes; the prompts then name the codes (E10) and the paired takes are the swap / leakage pairs; optionally a small head that maps a prompt name to a code prior, so "angry" selects a code | truth comes from measurement, names from the prompts, range from Drama 3 | needs the same S0 licence answer; code naming can still be partial |

Recommendation (not decided): **H**, with T's label noise handled the same way in any option: a take keeps its prompt label only if its **measured** energy, pitch range and rate differ from the plain read in the expected direction by a margin (S2); otherwise it is
relabelled by measurement or dropped. T alone is a fallback if V's codes stay unnamed after E10. Non-speech tags are out of scope for any prosody token.

**Blocker: the licence (not legal advice; read before anything else).** The Drama 3 Community License (copy in `tmp/pod_drama3/model/LICENSE`, Use Restrictions) says: "You will not use the Fish Audio Materials or Derivative Works, or any output or
results of the Fish Audio Materials or Derivative Works, to create, train, distill, or improve any foundational generative AI model or any speech, audio, or voice generation model (excluding the Models or Derivative Works)". JyutVoice is a speech
generation model, so training on Drama 3 output is prohibited on its face, whatever our revenue. The same licence gives no right to offer a Hosted Service without a separate written agreement (III c), and forbids imitating an identifiable person's voice
without consent. The standing rule is no forging or bypassing of licences, so the only routes are: written permission or a separate licence from Fish Audio for training on outputs (the licence names business@fish.audio for notices; the maintainer decides whether to ask),
a different generator whose licence allows it, or dropping the idea. S1 to S5 are conditional on S0.

**Other constraints already known.**
- **Controls are weak and random** (measured 2026-11-10, one cloned voice): no `seed`, every take differs; `<whisper>` / `[whispering]` came out whispered in 20% (prefix) to 35% (scoped) of takes; `[angry]` gave +0.6 dB and +15% length; `[sad]` +38% length, lower pitch;
  `[amused]` no clear change. So every take has to be **measured** (energy, pitch range, rate: the heatmap statistics) and only takes that really differ from the plain read are kept; best-of-N is needed (N = 10 gives about 89% to 99% for whisper).
- **Teacher errors.** Random mispronunciations or dropped words (R8 read back four colloquial sentences almost exactly, one 嘅 dropped in a code-mixed one). Filters: R8 CER, agreement of the run22 heard Jyutping with the intended reading, one speaker (diarizer), level / DNSMOS.
- **Voices need consent.** References come from the playground voices, `zoeng` or the maintainer's own recordings. No speaker from the corpus (consent batches) and no identifiable person without consent.
- **Domain gap.** Synthetic clips carry the generator's own artefacts. Real data stays the base; synthetic rows are tagged `source=drama3`, capped in share, reported per delivery bucket, and **never** used in any evaluation set (recogniser, ASR, SER, listening references).
- **Compute scope.** The pod guide limits AISS compute to SpeakAble HK work and says corpus bulk work needs founder sign-off. The 2026-11-10 test was run on the maintainer's explicit request; a data-generation run needs the same OK.
  Throughput is known only at one request at a time (0.4 to 1.5 s per sentence); concurrency is untested.

| step | what | needs | decides |
|---|---|---|---|
| S0 | Licence decision: ask Fish Audio for written permission to train on outputs, pick another generator, or stop. No generation before the answer. | maintainer | whether S1 to S5 can exist at all |
| S1 | Pilot spec: about 100 sentences from the LLM-labelled text (varied valence / arousal), 2 consented voices, 4 delivery prompts (plain, style prefix, point tags, whisper), 3 takes: 2,400 requests, roughly 40 minutes at one request at a time (estimate from the single-request latency). | S0, a pod OK | cost and the take table for S2 |
| S2 | Measure each take: R8 CER, run22 Jyutping agreement, single speaker, heatmap statistics. Report per prompt and voice how many takes differ from the plain read by a stated margin (pick the margin from the real clips' spread), and how many are clean. | S1 | which delivery controls Drama 3 delivers reliably in Cantonese |
| S3 | Probe use (C1, small scale): compare V (real clips only), T (prompt-label tokens from the verified takes) and H (code trained on real plus verified takes, named by the prompts). Same-text, same-speaker pairs are the leakage and delivery test. Report reconstruction against the per-unit-mean baseline, speaker / phone probes, and for T and H whether the token / code moves the measured energy and pitch of a render in the labelled direction. No change to deployed models. | S2, C1 | which of V / T / H to carry into C2 |
| S4 | Training use (B3 b / C2): add the filtered clips to the delivery stages at a capped share; compare with real-only per delivery bucket (gate of B and C; kept clips' R8 CER no worse than the real corpus). | S2, B3 | whether synthetic delivery range transfers to real references; maintainer listening is the judge |
| S5 | Scale only if S4 beats real-only; otherwise stop. | S4 | volume |

## Pipeline

```
dataset (audio, text, lang, spk_emb, decoder_h)
   |-- scripts/label_words_llm.py      -> labels.jsonl                     (needs the front end and an LLM endpoint; reads no audio)
   |-- scripts/build_semantic_cache.py -> cache.pt   (prosody cache + units, measured prosody, labels)
   `-- scripts/train_prosody_cfm.py --semantic [--ctrl] [--init-from baseline.pt] -> prosody_cfm_best.pt (+ "semantic" in the checkpoint)
```

Dataset schema assumed: the standard training row (`audio` any rate, resampled to 24 kHz; `text`; `lang`; `spk_emb` 192-d; `decoder_h` (frames, 80); optional `id`, `phone`). Rows
without audio (teacher rows) work and simply have no measured prosody. Utterance-level columns of a new dataset (an emotion label, say) are not read yet; add them to the labelling
or the cache builder when they exist.

1. **Label** (optional but it is what carries meaning): `LABEL_API_KEY` in the environment only if the endpoint needs one.
   `python scripts/label_words_llm.py --dataset-path "<shards>/shard_*" --out labels.jsonl --base-url http://<host>:<port>/v1 --model <name> --workers 16 [--max-rows N]`.
   Resumable (rerun to continue), rows with the same text are asked once, rows that failed are recorded and retried only with `--retry-failed`.
2. **Cache**: `python scripts/build_semantic_cache.py --config configs/yue_en_encoder.yaml --ckpt <encoder.ckpt> --dataset-path "<shards>/shard_*" --labels labels.jsonl --out cache.pt --workers 8`.
   The frame energy and pitch run in the loader workers. Rows whose units cannot be lined up with the phones are skipped and counted. Smoke-tested 2026-10-21 on 24 rows of a local
   read-speech set: every row got measured prosody, 0 skipped.
3. **Train** three runs with the same seed and steps, to compare: baseline (no `--semantic`), `--semantic`, `--semantic --ctrl`; warm start the last two with
   `--init-from <baseline>/prosody_cfm_best.pt`. The epoch line of a semantic run shows `val shuffle` and `val none` (and `oracle` with `--ctrl`) next to the criterion.
4. **Evaluate**: `python scripts/eval_semantic_prosody.py --ckpt <dir>/prosody_cfm_best.pt --cache cache.pt --device cpu` prints the validation losses of the four conditions, the
   correlation of every head with its measured target on held-out units, and (with `--ctrl`) a calibration: set the energy, then the pitch control of the longest word to -d, 0, +d
   with the same noise and look at what is generated for it. Compare the heads' correlation with a context-free guess before believing a small one.

### Reading the validation line

| value | meaning |
|---|---|
| `val(ema)` | loss with the row's own text and, with `--ctrl`, the heads' predicted control (what inference does): the criterion for "best" |
| `none` | the same model with no semantic input: the baseline behaviour |
| `shuffle` | another row's semantics: the control |
| `oracle` (`--ctrl`) | own text and the *measured* control: an upper bound on what control can give |

The model reads the text only if `val < none` **and** `shuffle > val`. `val < none` with `shuffle ~ val` means extra input helps for a reason other than the sentence. These are
held-out losses on 50 Hz features; they say nothing about naturalness, which stays the maintainer's ears (paired renders, e.g. 好高興 vs 好嬲).

Two planted-effect tests show the machinery can learn what it is meant to. `tests/test_semantic_train.py`: frames of one character shifted in the targets, something only the text
explains; the semantic run reaches 0.87-0.93 of the baseline loss and the shuffled control is 1.3-1.6 times worse, over three data seeds. `tests/test_semantic_eval.py`: every unit spoken
at a random loudness (-6 / 0 / +6 dB) with the real features growing with it; after training with measured control, setting a unit's energy control from -1 to +1 standardised unit raises
the generated features of that unit in every held-out row (slope 0.27-0.31 per unit of control, three seeds) while the pitch channel, with nothing planted, does nothing. That is
a test of the chain (audio measurement -> control channel -> generation), not evidence about real speech.

## Code map

| file | role |
|---|---|
| `jyutvoice/prosody/units.py` | unit strings, position -> unit |
| `jyutvoice/prosody/heatmap.py` | frame energy, F0, per-token statistics, baselines, per-unit targets |
| `jyutvoice/prosody/llm_labels.py` | prompt, tolerant parsing, alignment to units, resumable labelling run, OpenAI-compatible client |
| `jyutvoice/prosody/semantic_rows.py` | cache fields, vocabulary, targets, batches, shuffle control |
| `jyutvoice/prosody/semantic_train.py` | `SemanticStream`: batch -> frame-level conditioning and aux loss; checkpoint state |
| `jyutvoice/prosody/semantic_eval.py`, `scripts/eval_semantic_prosody.py` | head correlations, control calibration, the evaluation command |
| `jyutvoice/models/semantic.py` | `SemanticEncoder` (pre-LN transformer over units, about 1.5M parameters at the defaults), heads, `unit_to_frames`, `aux_loss` |
| `jyutvoice/models/prosody_cfm.py` | `sem_dim` / `sem_dropout`, `sem_y` in `extract_cond`, `compute_loss`, `forward` |
| `scripts/label_words_llm.py`, `scripts/build_semantic_cache.py` | command-line wrappers |
| `jyutvoice/data/text_mel_datamodule.py` | `TextMelDataset.return_extras` / `audio_transform` (what the cache builder needs beyond the training tensors) |

Tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_prosody_units.py tests/test_prosody_heatmap.py tests/test_llm_labels.py tests/test_semantic.py tests/test_semantic_rows.py tests/test_semantic_train.py tests/test_semantic_eval.py tests/test_datamodule_extras.py`.

## Things to know

- Per-unit energy is noisy: the MAS alignment puts word boundaries within a frame or two and short units have few frames, so single-unit values vary by several dB. The signal is in
  the average over many rows; judge by the held-out gate, not by single units.
- Fit baselines and the vocabulary on the training rows only (the trainer does); they are stored in the checkpoint so inference converts text the same way.
- The labeller sees the *normalised* text; labels are only used when the stored record was made for exactly that text and unit count.
- Do not use the fine-tuned Cantonese CosyVoice2 as a teacher for English or code-mixed text (see [training.md](training.md)); LLM labels are for reading text, so English words are fine.
