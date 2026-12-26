# Phone-conditioned decision model (multitask BiQwen2) — design

Status 2026-12-26: first full run trained and evaluated (section 9). Choice head does not beat BiQwen2's own prior on the real verdicts; the sound head works.

## 1. Goal

One model that, for a span of a Cantonese (HK) transcript, takes the **heard Jyutping** of the clip (from the run22 recogniser; tones unreliable) and a list of **candidate strings**, and returns a probability for each candidate (the original is one of them). It replaces the stack "sound matcher → BiQwen2 gate → Clef → Qwen3.8 judge → multi-choice check" with one fast call, and keeps the old BiQwen2 per-character typo detector in the same weights (one model to maintain).

It is a text model. Audio decision models were tried and rejected: Jev-Tiny zero-shot is at chance (AUC 0.46 to 0.52 on 365 verdicts, asr-proposer.md 12.103), Qwen3-Omni is not a decision model, and the heard Jyutping already carries what the audio says. What the audio cannot settle (堂 / 棟 / 幢, names, standard written forms) needs knowledge, which the Qwen backbone has and BERT does not.

## 2. Base model and heads

- Backbone: `hon9kon9ize/Qwen3-4B-CV-KD`, bidirectional attention, LoRA r=32 (the BiQwen2 / "BiQwen3 v2 final" of biqwen3-typo-detector.md). Start from its checkpoint (`tmp/qwen3_typo_ft/ckpt_v2_final.tar`).
- Head A (existing): per-token binary typo probability. Unchanged interface.
- Head B (new): **choice head**. Input has the span replaced by a mask slot; each candidate is scored by pooling the hidden states of the slot after the candidate is written into it (candidate-conditioned pass, one pass per candidate, shared prefix cache not needed at 4B for K ≤ 8), then a softmax over the K options. A scalar "score" output (sigmoid per candidate) comes from the same pooled vector for the typed `/v1/systemone` format.
- Fallback if the shared LoRA interferes: two LoRA adapters on the same frozen base (still one base in memory, adapters swapped).

## 3. Input format

```
[clip text with the span replaced by <slot>]   (up to 128 chars each side)
<phones> heard Jyutping of the span and 4 characters either side, one syllable per char, with the span's syllables marked [ ... ]
<cand> candidate text
```
The whole-clip heard string (about 67 syllables) is available in the data (`heard`) and can be added as a longer prefix if the span window proves too small.

## 4. Data (no perfect labels needed)

Only the span under test has to be right; errors elsewhere in the sentence are context noise. Spans whose characters BiQwen2 scores at p ≥ 0.3 are dropped, which removes the likely-wrong originals; the remaining rate of wrong originals is well below 1% of spans.

1. **Synthetic span decisions** (`tmp/ws_group_detect/v108_pd/gen_pd.py`). A real final_v47 sentence, a random span (15–30% one character, else 2–6 characters that are a cohesive corpus string: PMI ≥ 2, in ≥ 2 recordings, edges not particles), the original plus 2–7 sound-near negatives:
   - `lex`: real corpus strings with the same toneless Jyutping key or one noisy syllable (the matcher of asr-proposer.md 12.89–12.91), the nearest one always included when it exists (hard negative);
   - `chr`: one-character homophone / near-homophone substitutions (often non-words, like real recogniser errors such as 假賜度).
   Output rows follow the existing decision format (`text, span, written, options, label`) plus `syl_span, syl_ctx, heard, counts, dsound, kinds`.
   **Shortcut guard:** the original is the most frequent option in about 74% of unbalanced rows, so a frequency-only model scores 74%. 60% of such rows are rejected, which brings the frequency baseline to about 53%. The `lex` hard negatives are only in about 29% of rows; the sampler must upweight them, and every metric is reported by kind (`lex` vs `chr`), by span length, and for rare originals (corpus count ≤ 5) separately.
2. **Real error pairs:** the 25,306 applied v47 fixes and the existing `tmp/decision_data/v3` set (66,877 train rows, homophone options). These are "original wrong, candidate right" rows, so the model also learns that direction. Rows of v3 are in the same format.
3. **Replay for head A:** the original BiQwen2 corrections data, plus the saved per-character scores of all 1.08M clips (`v37_biqwen2_u8.tsv.gz`) as soft targets, plus a KL term to a frozen copy of the old head.
4. **Held out, never trained on:** the maintainer's roughly 650 audited verdicts (name lane v105/v106/v107 cards, tone-lane ear checks 12.82/12.84/12.104; the set is `tmp/ws_group_detect/jev_eval/set.json`, 365 rows with audio ids and verdict) and the v54 1,000-clip test for head A.

## 5. Training plan

Mix per batch about 50% head-A replay, 50% head-B (60% synthetic, 25% real pairs, 15% v3). One short first run on a single 20 GB GPU (winrex2 GPU 2 or 3, LoRA, bf16, 4B weights 8 GB), 1–2 hours; the BiQwen2 original run used the H800 pod, Genkai is the alternative if 20 GB is too tight with the replay.

## 6. Pass criteria (set before training)

- **Head A unchanged:** v54 recall at 3% of characters flagged stays within noise of BiQwen2's 0.839; AUC on the fixed check sets within 0.01.
- **Head B:** on the 365 labelled verdicts of `jev_eval/set.json` (original vs proposal), AUC and precision at the operating point at least equal to the current judge stack (p ≥ 0.9 judge + multi-choice check, 12.101: 55 of 60 right at the strict tier; tone lane 93 of 100). Reported on the rare-original subset separately: a model that beats the stack only on frequent strings is not accepted.
- **Speed:** at least 20× faster per span than the Qwen3.8-27B judge call (both orders) for the same candidate list.
- A pass of the rule on held-out verdicts is still not a dataset change; applying anything goes through the usual pre-registered fresh audio audit and the maintainer's go.

## 7. Risks

- Learns frequency / non-word detection instead of context and phones (guards above).
- The synthetic negative distribution differs from real recogniser errors (written-form choices such as 堂/幢 are not sound errors at all). Real pairs (v47 fixes, v3) and the held-out verdicts are the check; spelling-variant cases are reported separately.
- Shared LoRA interference between heads (KL term, 50/50 mix, adapter fallback).
- Same knowledge ceiling as the base: training on the synthetic labels cannot add names the base does not know. A win means "same precision as the 27B judge stack at a fraction of the cost", not better knowledge.

## 8. Status and files

- `tmp/ws_group_detect/v108_pd/gen_pd.py` (usage `python gen_pd.py N_CLIPS SEED OUT.jsonl`; builds the lexicon indices in about 100 s; needs about 20 GB, run under `systemd-run --user --scope -p MemoryMax=30G`). Pilots: `pilot_400.jsonl`, `pilot_600.jsonl` (866 rows; 424 single-character, 442 multi-character; 5–8 options; original most frequent in 53%; a homophone negative in 87%; lexicon negative in 29%). `pilot_50k.jsonl` (seed 11, 36,000 clips) is being generated in the background (log `gen_50k.log`).
- Not built yet: the training script (head B on BiQwen2), the replay loader, the evaluation script over `jev_eval/set.json`.

## 9. First full run (2026-12-26): results

Setup actually used (differs from the plan above in places): `tmp/ws_group_detect/v108_pd/train_pd.py` on winrex2 GPU 2 (`~/projects/jev/pd`, checkpoint `out_pd2/ckpt`, heads in `heads.pt`), 800 steps, 3 tasks per step (choice head B, typo head A replay with KL to the cached initial logits, sound head C), 10,778 s, peak 12.1 GB. Data: B = 36,018 rows (27,018 character-balanced synthetic with real-word negatives only and a 50/50 frequency balance, 6,000 real v47 lane-A fixes, 3,000 decision v3), A = 20,000 replay rows, C = 98,891 windows. Generator v2 (`gen_pd2.py`) is per-character quota based: 102,955 rows, 4,303 of 4,311 target characters at 30 correct-option examples. **Frequency shortcut found and fixed:** with the quota the original was the most frequent option in only 22.7% of rows (rare characters have commoner homophones), so a "pick the rarer one" shortcut was possible; the B set is rebalanced to 50.0%. Sound head: Qwen tokens are not characters (55% one token, 35% inside a multi-character token such as 政府, 10% split into byte tokens such as 嘅 and 哋), so head C reads each character from its token plus an embedding of its position in the token.

| Check | Result |
|---|---|
| Head A drift (mean abs change of p on 20,000 replay rows) | 0.006 (old head intact) |
| Sound head, dev windows (36,510 tokens), syllable / tone accuracy vs heard | 86.6% / 77.9%; chars seen >= 50x: 86.7% / 78.2%; 10-49x: 85.0% / 55.9%; < 10x: 33% (only 21 tokens, too few); 0.2% at step 0, 81% at step 200, 86.4% at step 600 (still creeping up) |
| Choice head, synthetic real-word dev (1,148 rows), top-1 | 0.956 (BiQwen2 prior alone 0.944 / 0.963 on the earlier dev set: no headroom) |
| **Verdict test, 428 audited proposals (393 right, 35 not right), AUC of s(proposal) - s(original)** | **0.757 (BiQwen2 prior alone, untrained: 0.788)**; tone40 0.874 (0.863), tail 0.794 (0.776), name105 0.779 (0.795), name106 0.534 (0.673), name107 0.578 (0.545) |

**Reading.** The multitask machinery works (one backbone, old head intact, sound head learns character sounds). The choice head adds nothing measurable on the real verdicts: 0.757 against 0.788 is inside the noise of 35 negatives, and the name-lane groups stay near chance, as for every judge so far. Two reasons it cannot be tested better with the current labels: (1) of the 35 not-right verdicts, 25 are cases where the written text was also wrong, so preferring the proposal over the original is arguably correct there; only 10 are clean "text was right" negatives; (2) the synthetic corruptions are sound-near strings, while the real failures are written-form choices and rare names that sound identical (堂/幢, 頭炷香), which the training data does not contain. The sound head does not help those either: the confusions are same-sound by construction.

### 9.1 Sound head used as a candidate scorer (2026-12-26, option A)
`eval_sound.py`: score of a candidate = sum over the span characters of log P(heard syllable | sentence with the candidate written in), from head C. On the 428 verdicts: syllable only AUC 0.575, syllable + 0.3 tone 0.636, tone only 0.632 (tone cards 0.79 to 0.84 with tone, tail 0.32 to 0.56, name105 0.75 to 0.78, name106 0.76 to 0.82, name107 0.36 to 0.62; groups of 5 to 11 not-right cases, so only the tone-card and overall figures are readable). Not a usable judge on its own (BiQwen2 prior alone 0.788). On the 393 right fixes the heard toneless syllable equals the predicted reading of the written (wrong) character 84.9% of the time and of the corrected character 88.9%: the errors are almost all same-sound, which is why no sound-based signal separates them. **Decision (maintainer, option A): the choice head is shelved; the sound head is kept as a character-to-sound module** (checkpoint and scripts copied to `tmp/ws_group_detect/v108_pd/ckpt_pd2`; also on winrex2 `~/projects/jev/pd/out_pd2`).

