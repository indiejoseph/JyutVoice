# Phone-conditioned decision model (multitask BiQwen2) — design

Status 2026-12-25: design + synthetic generator built, pilot data running. Nothing trained.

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
