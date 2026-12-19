# ELECTRA-style sound-alike error detector: full record (written 2026-12-08, updated through 2026-12-19)

A per-character "was this mis-recognised?" classifier for Cantonese ASR transcripts, built on a few of the 28 layers of
[`hon9kon9ize/ModernCantoneseBert-Large-Char`](https://huggingface.co/hon9kon9ize/ModernCantoneseBert-Large-Char). It marks positions; it does not propose corrections.

## 1. Status

Names: **BiQwen2** (experiment notes) = **BiQwen3 v2 final** (`dataset-correction.md`, code comments): `hon9kon9ize/Qwen3-4B-CV-KD` made bidirectional with LoRA ([biqwen3-typo-detector.md](biqwen3-typo-detector.md)). **v54** = 1,000 fresh clips marked by two blind Claude raters: 342 errors listed by either rater (EITHER), 219 by both (BOTH) (`tmp/ws_group_detect/v54_n1000/`, [`prereg_v54.md`](../tmp/ws_group_detect/v54_n1000/prereg_v54.md), [`result.md`](../tmp/ws_group_detect/v54_n1000/result.md)).

State by date:
- **2026-12-08/09, original model:** `12layer/` (12 layers, 161M parameters) fine-tuned on v39 corrections; `6layer/` (87M) is the smaller option. On v54 it is below BiQwen2 (0.743 vs 0.839 at 3% flagged, section 6 and 10). Why it is below is not known (section 8).
- **2026-12-19, proposer state (sections 12.41-12.60; the detector above only marks positions):** the broad correction proposer is a REVIEW AID, not an auto-fixer. Best frozen version, v91 (BiQwen2 re-score ranking, Clef meaning judge, Qwen3.8-27B second judge): on 450 fresh clips tier A (second judge >= 0.8) was 25 right of 28 decided by the maintainer's audio (89%, Wilson 90% lower bound 0.76; bar 0.90 not met), section 12.58. v92 development (cohesion gate replacing the flawed count gate, need-audio list) reproduces 18/18 right on the same clips but is in-sample and unfrozen, section 12.59; wider candidate generation did not help, section 12.60. Applied to the dataset only through audited narrow lanes (repeated-error rules, 體品->啟稟 and similar), never from the broad proposer. Nothing built: no `final_v46`.
- **2026-12-13, default changed again (maintainer's decision):** `28layer/` (= D28C, 28 layers, 356M, distilled from BiQwen2, sections 12.7-12.8) is now the default of `score.py` (threshold 0.26 = the same share of characters flagged on real ASR text as `12layer_v2` at 0.27, about 0.8%). Confirmed on the fresh v55 set: 0.841 vs BiQwen2 0.859 at 3% flagged, +0.061 [+0.032, +0.080] over `12layer_v2`; about 2.2x its cost (3090: 572 vs 1,256 clips/s). `--model 12layer_v2` stays available as the cheaper option.
- **2026-12-11, default changed:** `12layer_v2/` (= E12R, distilled from BiQwen2, section 12.1) is now the default of `score.py` (threshold 0.27). It is better on v54 (0.787 at 3%) but **much worse on the v39 labels** (AP 0.33 vs 0.62, section 12.1), so the two models are not interchangeable.
- **2026-12-09, work stopped** (section 11): the cut base was found damaged and one pass of MLM repairs part of it (section 10).
- **2026-12-12, distillation, a Qwen3.5 student and a multitask decision model** (section 12). Cheapest useful detector: **E12R alone** (0.787, CPU-capable). The best accuracy is a 50/50 blend of E12R with the Qwen3.5-0.8B student (0.807 with the multitask student Q35B, 0.816 with the first student Q35A, against BiQwen2 0.839) but the Qwen student runs at about BiQwen2's speed, so the blend is **not cheaper than BiQwen2 alone**.

## 2. Where things are

`tmp/asr_electra/` on `.50` (git-ignored; `SHA256SUMS` covers all files). `score.py` thresholds: `28layer` 0.26 (default since 2026-12-13; files copied from `tmp/electra_12l_distill/out_v6_28l_last`), `12layer_v2` 0.27, `12layer` 0.19, `6layer` 0.205 (about 0.5% false alarms on clean v39 text):

| path | what | sha256 of `detector.pt` |
|---|---|---|
| `12layer_v2/` | **default of `score.py` since 2026-12-11**; = E12R, byte-identical to `tmp/electra_12l_distill/out_v2/detector.pt` | `ce3ab317b301ac42c3d29b38b7b531bb8b2db49d643dd90f46bc682198b3230a` |
| `12layer/` | original fine-tuned model (`--model 12layer`; sections 4-10) | `90d48cbfbff4bc25d5d75fc1be2dac0d8efc9311a61bee2151828c6c45cdee82` |
| `6layer/` | smaller fine-tuned model | `73805fecd18e00035b14cca9c8b8ef568332ca5990b880bc9951117b7a09eac2` |
| `12layer_pretrain/` | synthetic pretraining only; start here to fine-tune again | `a54d558a211af3ea843cedcacb7b71fad5b81f6ffc1524c13ee3ae2bfcab16c3` |
| `score.py`, `tokenizer.json` | self-contained scorer | |
| `code/` | data and training scripts as of the last run (includes `--mask`) | |
| `code/analysis/` | analysis scripts, kept as records: they hold paths of the machine and session that ran them | |
| `logs/` | split sizes, pod logs (`podlogs.tgz`), two gap breakdowns, extra training logs. Fine-tune logs are also beside each model | |

Elsewhere:
- `tmp/asr_electra_mask2/`: the masked retrain (`run12_mask2/` with its `log.jsonl`, sha256 `a94d5067f88cdd881f273c860b227834bdddd93815123fa27926ecfd8e917632`), `eval_m2.py` / `eval_m2.out`.
- `tmp/ws_group_detect/v53_fresh_sample/`: the head-to-head with BiQwen, `result.md`, `gap_analysis.md` (with review corrections appended).
- `tmp/electra_12l_distill/`: the distillation (section 12.1): `prepare_distill_data.py`, `repair_12l.py`, `pretrain_synth_on_repaired.py`, `train_distill.py`, `out_v1/out_v2/out_v3` (E12D / E12R / E12RS, each with `detector.pt` and `log.jsonl`), `data/report.json`, `pod_tool.py`.
- `tmp/asr_electra_tok/`: `eval_arms.py` and its outputs; `run_char/`, `run_single/` and `run_b_28l/` hold local `detector.pt` copies (section 10).
- `tmp/qwen35_distill/` (`bi35.py`, `bi35_mt.py`, `prep_char.py`, pod helpers), `tmp/decision_data/`, `tmp/decision_audit{,2,3}/`, `tmp/proposer_test/`, `tmp/ws_group_detect/v54_n1000/` (section 12). Pod copies of the Qwen3.5 checkpoints (`~/work/q35/out_a`, `out_mt`) are on the AISS pod, which does not persist.
- `.51` (blackbox2) `~/orca/projects/nlp`: **the detector checkpoints there were removed on 2026-12-09 (section 11)**; what remains is the fine-tune data `artifacts/electra_ft/{data,data_mask2}/`, synthetic data `artifacts/electra/` (2.9 GB), and the scripts in `scripts/` and `artifacts/electra_ft/tok/` (**not committed**).
- The 2026-12-08 ELECTRA work left nothing on the AISS pod; the 2026-12-12 Qwen3.5 work did (see above).

## 3. Run it

Needs torch, transformers 5.x and tokenizers; no download. Checked on `.50` on CPU with `~/projects/jev-test/.venv` (transformers 5.3.0, torch 2.10.0). The GPU path of `score.py` has not been run.

```bash
cd ~/projects/JyutVoice/tmp/asr_electra
~/projects/jev-test/.venv/bin/python score.py "偉員會今日開會討論呢件事。"          # default model (28layer since 2026-12-13) prints  偉@0:0.97;  --model 12layer prints  偉@0:0.81 員@1:0.58
~/projects/jev-test/.venv/bin/python score.py --threshold 0.5 < transcripts.txt
```

```python
from score import Detector
probs = Detector("12layer_v2").score(texts)   # default; pass "12layer" for the original model   # one list per text, one value per character; None = not judged
```

CPU time about 39 ms per 80-character clip on 16 threads of `.51` (6 layers: 20 ms).

**Unknown characters (fixed).** A Chinese character outside the vocabulary becomes `[UNK]`. Earlier versions of `score.py` scored it from context alone (of 100 unknown characters tried in short frames, 40 were flagged at 0.19 and none at 0.5); the current `score.py` skips tokens whose id is `[UNK]` (they return `None`). Rare in the data (7 of 889,659 test tokens; 644 of 78M train).

## 4. Training

**Synthetic pretraining** (`prepare_electra.py`, `train_electra.py`): whole words and single characters replaced by others of the same or a near Jyutping, new on every read; binary head on every token
plus an auxiliary loss predicting the original character (weight 0.2; the input is never `[MASK]`ed). Text: `.51` `artifacts/pt_seg` corpus plus Wikipedia. 1 pass, 20,028 steps, batch 64 x 512, lr 5e-5, seed 42.

**Fine-tune on real corrections** (`finetune_asr.py`): `.51` `~/data/genkai_backup_20261203/v39_r9/final_clean_5-25s_v39.parquet` (1,085,601 clips; `text_orig` -> `text`). Substituted Chinese
characters are positives (203,337 in train); unchanged characters are negatives at weight 0.3; variant forms, Simplified, insertions, deletions, digits and English are ignored. 25% of batches stay synthetic.
2 epochs, 11,810 steps, batch 64, lr 2e-5, best by dev average precision. No `[MASK]` / language-model loss. Split by recording `group`, seed 0: train 1,056,710 / dev 8,017 / test 12,008 clips.

| run | base layers kept | notes |
|---|---|---|
| 6-layer pretrain | 0,5,11,16,22,27 | ~55 min, 199k tokens/s, 11 GiB |
| 6-layer fine-tune | same | ~25-30 min |
| 12-layer pretrain | 0,2,5,7,9,11,14,16,18,22,25,27 | 149k tokens/s, 21.8 GiB |
| 12-layer fine-tune | same | `12layer/` |
| 12-layer masked fine-tune | same | section 7. First started on the `.50` 3090 (50k tokens/s), stopped, rerun on the pod |

Pretraining validation (synthetic replacements, threshold 0.5):

| | 6 layers | 12 layers |
|---|---:|---:|
| average precision | 0.972 | 0.986 |
| recall | 0.891 | 0.928 |
| false-alarm rate | 0.56% | 0.41% |
| recall, word swaps | 0.626 | 0.709 |
| recall, single characters | 0.912 | 0.946 |
| recall, in names | 0.820 | 0.863 |

**Speed** (AISS pod, H800 MIG 3g.40gb, 12 layers): bf16, fused AdamW, loader workers, pinned memory were already in use (101.5k tokens/s). TF32 and removing the per-step GPU sync: 101.7k.
`torch.compile(dynamic=True)` on the encoder: 148k (+46%). Fixed-shape compile: 150k, not worth it. Batch 128 crashed (apparently out of memory). FlashAttention not installed (pod has no internet).

## 5. Results on the v39 test split

12,008 clips from recordings kept out of fine-tuning, 2,350 corrected characters among about 809k judged. Labels are the corrections already in the dataset.

| errors caught | 6 layers, synthetic only | 12 layers, synthetic only | 6 layers | **12 layers** | 12 layers masked |
|---|---:|---:|---:|---:|---:|
| at 0.5% false alarms | 0.29 | 0.38 | 0.75 | **0.80** | 0.79 |
| at 2% false alarms | 0.51 | 0.59 | 0.90 | **0.94** | 0.94 |
| average precision | 0.12 | 0.17 | 0.56 | **0.62** | 0.51 |
| each clip alone, at 0.5% | 0.25 | 0.35 | 0.73 | **0.79** | 0.77 |
| threshold for 0.5% false alarms | 0.72 | 0.72 | 0.21 | **0.19** | 0.51 |

Fine-tuning kept the synthetic skill (its synthetic validation set, average precision: 6 layers 0.957 -> 0.961, 12 layers 0.975 -> 0.976).

Operating points, 12 layers:

| threshold | errors caught | flags that match a correction | unmatched flags per clip |
|---:|---:|---:|---:|
| 0.5 | 64% | 54% | 0.11 |
| 0.19 | 80% | 32% | 0.34 |
| 0.02 | 94% | 12% | 1.34 |

The corrections are partial, so some unmatched flags are real errors. Nobody has read a sample of flags for true precision.

## 6. Analyses

### 6.1 Why the synthetic-only model missed real errors (6 layers, `logs/synthetic_only_gap_6layer.txt`)

2,459 substituted characters (labelling of that first pass). Recall at threshold 0.5: 0.28 alone, 0.36 packed; at 0.5% false alarms 0.24 / 0.28.
- Synthetic errors put into the **same transcripts** were caught at 0.90 (0.93 at a realistic error rate): the gap was the kind of error, not the speech text.
- The exact replacement in the synthetic table: 0.40; not in it: 0.17. Pairs with 1,000+ expected examples: 0.51; with none: 0.18.
- Errors per clip 1 / 2 / 5+: 0.47 / 0.31 / 0.07. Single-character fixes 0.44, longer 0.24 (packed). Extra (inserted) characters about 1%.
- The backbone's own guess among sound-alikes did about as well as the detector (0.28 vs 0.27 at 0.5%); its best sound-alike was the right character at 47% of error positions.

This led to the fine-tune on real corrections.

### 6.2 What the fine-tuned 6-layer model still misses (`logs/gap_breakdown_6layer.txt`)

Recall at 0.5% false alarms, synthetic-only -> fine-tuned: all 0.29 -> 0.75; same sound 0.32 -> 0.82; tone only 0.27 -> 0.71; merger 0.20 -> 0.50; different sound 0.21 -> 0.59; fixes of 2+ characters 0.17 -> 0.68.
Same wrong character after the same previous character seen 10+ times as a training error: 0.93; never: 0.55. Misses read were mostly names, places, historical terms and idioms (賈似道, 希西家, 戀棧, 孤注一擲).
Not repeated on 12 layers.

### 6.3 Against TypoBERT `run3`

The 7,483 test clips TypoBERT did not train on (825 errors, each clip alone):

| errors caught | TypoBERT run3 | 6 layers | 12 layers |
|---|---:|---:|---:|
| at 0.1% false alarms | 0.13 | 0.48 | 0.52 |
| at 0.5% false alarms | 0.33 | 0.69 | 0.75 |
| at 2% false alarms | 0.59 | 0.88 | 0.93 |
| average precision | 0.10 | 0.46 | 0.50 |

TypoBERT had less and older correction data, and these labels come from the same process as our training data: not a comparison of architectures.

### 6.4 Against BiQwen on a fresh sample (v53)

600 clips from the test split with no text in BiQwen's training data; candidate errors proposed by Qwen4, some confirmed by reading. Recall at 1% / 3% of clean characters flagged:

| set | 12 layers | 6 layers | BiQwen |
|---|---:|---:|---:|
| confirmed errors (35) | 0.69 / 0.83 | 0.69 / 0.80 | 0.91 / 1.00 |
| judge-passed (20) | 0.70 / 0.75 | 0.65 / 0.85 | 0.80 / 0.85 |
| all reader flags (675, about 24% real) | 0.26 / 0.42 | 0.24 / 0.38 | 0.32 / 0.49 |

12 layers minus BiQwen on the 35 at 3%: -0.17 (95% -0.30 to -0.06).

Review of the 35 (context and heard Jyutping only, no audio):
- **龍尾果欄 is not an error** (normal traffic report; 219 occurrences in v39). BiQwen's hit on it is a false alarm. Without it: 29 of 34 against 34 of 34.
- Wrong proposed fixes where the error is real: 硬性 (韌性, not 強勁), 再踢 (再聽, not 再睇), 新委成成 (辛偉誠), 鄭克爽 (鄭克塽), 加士居道進發返… (近駿發花園). 馬尼嘅力度更猛 is a doubtful item.
- The first gap analysis's conclusion ("detection by understanding, not a missing label type") is **not established**. Its "language model prefers the fix" probe used wrong or doubtful fixes, on a head that never saw `[MASK]` in training.
- Differences by name / sound type are not detectable at this size.
- The target favours BiQwen's model family: a Qwen reader found the errors.

### 6.5 Hand-written examples

我哋聽朝去陰茶 (飲茶): 0.16, just under threshold. 我想賣兩張戲飛今晚睇戲 (presumably 買): near zero. 偉員會: flagged, but the correct 員 too. Three examples measure nothing; both misses are tone-only swaps of common words.

## 7. Masked retrain (not adopted)

Question: did labelling uncorrected errors as correct cause the gap? The 2% of unchanged train characters that BiQwen scores highest (1,410,932; `p_u8 >= 14`) were ignored (`finetune_asr.py prepare --mask`).
Same start, clips, seed, steps; dev and test files byte-identical.

- Confirmed errors without 果欄 (34), at 3%: 29 before, 29 after, BiQwen 34. At 1%: 24 -> 25, BiQwen 31.
- The one extra hit on the 35 as labelled is 果欄: it picked up BiQwen's false alarm.
- Test split: section 5. The lower average precision may partly be uncorrected errors now counted as false alarms (not checked).

So these negatives are not shown to be the main cause, in this form and at this sample size. It does **not** test whether better labels in general would close the gap.

## 8. Open: where is the gap?

Still not isolated. On v53 the shipped `12layer` catches 29 of the 34 confirmed errors at 3% of clean characters flagged (BiQwen2 34; 24 against 31 at 1%) and 0.42 against 0.49 on the 675-candidate set (section 6.4). The MLM-repaired arm of section 10 had 28 of 34 (23 at 1%) and 39% on the 675 set (difference -0.107, bootstrap 95% -0.149 to -0.063; `tmp/asr_electra_tok/eval_pretrain.out`). BiQwen2 is 4B parameters, ours 161M.

**Update 2026-12-12:** on the larger v54 set (342 errors) distillation (section 12.1) cut the gap at 3% flagged from -0.096 to -0.053, and the 28-layer model, a Qwen3.5-0.8B student and more data did not close it (section 12). The dataset-versus-model question below is still open.

**Changes tried so far** (details in sections 5, 7 and 10):

| Change | Effect |
|---|---|
| 6 -> 12 layers | +5 points recall @0.5% FA |
| Ignore 2% of unchanged characters that BiQwen2 scores highest (masked retrain, §7) | no change (29 of 34 again) |
| Character vs BPE tokenization (§10) | tie |
| Whole-word vs single-token masking (§10) | tie |
| One pass of MLM on the cut base (§10) | +5 points recall @0.5% FA; 23 -> 28 of 34 at 3% flagged |

**Confound found:** cutting 28 -> 12 layers breaks the base as a masked LM (76% -> 7.5% hidden characters right). All earlier detectors, and the gap analysis built on them, started from this cut, so part of the gap was ours to fix; the rebuild closed about 5 of the 11 missed errors (of 34) on the verified set.

**Remaining candidate causes, untested:**
1. *Dataset*: BiQwen2 catches errors the corrections never teach (those that need the whole sentence). Test: distillation. **The planned test below was not the one run (2026-12-11):** the run used t37 text and BiQwen2 soft targets *with the 227,349 gold corrections overriding them* and 250,927 clean minimal-pair twins added, started from a separately repaired base (`repair_12l.py`, KL to the 28-layer model) instead of `tok/keep_single`, and was scored on v54, not v53 (section 12.1). The fixed-in-advance reading (33-34 of 34 -> dataset) was therefore never applied. Original plan: Same 12 layers, rebuilt start (`tok/keep_single`), same clips and steps; the target for real clips is BiQwen2's stored score only (`full_biqwen2_v37.parquet`), no v39 labels; synthetic batches unchanged. Reading, fixed in advance, on the 34 errors at 3% flagged: 33-34 caught -> mainly the dataset; 30 or fewer -> mainly the model; 31-32 unclear. Also measure, on all 12,008 test clips, how many of BiQwen2's top-flagged characters the student also puts at the top.
2. *Model size and depth*: Test: fine-tune all 28 layers (no cut) on the same corrections. Close to BiQwen2 -> depth is the limit, and the 12-layer model can be tuned for speed. **Run 2026-12-09 (§10): 0.737 against BiQwen2 0.839 at 3% on the 342 v54 errors, not close, so depth alone is not the limit.**
3. *Labels*: the 34 errors came from a non-Qwen reader and one was false. Recheck with audio or another reader; read about 200 flags for true precision.

Limits of the distillation test: failure would not separate "too small" from "lacks knowledge"; success could include copying BiQwen2's mistakes.

**Run since:** rebuilt base -> synthetic pretraining -> distill is E12RS (section 12.1): +0.003 over E12R, so the two gains did not add up on v54. **Not run:** tests on the ASR you intend to check.

## 9. Before relying on any number here

- **Contamination with BiQwen's older eval sets:** v39 corrections probably include fixes from `v37_res` and other held-out sets; no clips were banned. Check by `seg_id` and text before scoring E1 / E3 / E4 / `v37_res`. (v53 clips are from the test split and are not affected by training.)
- 5 of 500 sampled test sentences (1%) also occur in the pretraining text.
- Thresholds are read off the test split's own scores. On v54 each model's 1% / 3% operating point is also read off that model's own scores on v54's clean characters (a fixed flag budget, fair between models, but not a held-out threshold; "clean" includes errors the raters did not list).
- **v54 has now selected among about ten models** (E12, E6, E12MLM, E12CUT, E28, E12D, E12R, E12RS, Q35A, Q35B and blends), so small differences and the blend's lead (gap interval touching 0) are selection-biased and not final. A fresh sample is needed for a final claim.
- **Holdout ban in the 2026-12-11 distillation data:** `prepare_distill_data.py` removed every clip, recording group and text of v52 test, v53, v54, `v37_res` and v44 (12,207 ids / 401 groups / 12,905 texts) from training, which answers the first bullet for E12D / E12R / E12RS and the Qwen3.5 students (same split). The original `12layer` was not trained with this ban. The decision data (section 12.3) was not checked against v54.
- One dataset and one correction process; no other ASR system or audio domain tested.
- Out of scope: inserted or missing text, digits, English.

## 10. Tokenization and extra pretraining (2026-12-08/09)

All arms: 12 layers, **no synthetic stage**, fine-tuned on the real corrections only (same clips, batches, 2 passes, lr 5e-5, negative weight 0.3, seed 0), scored per character. One run per arm. Not comparable one-to-one with the current model, which also had synthetic pretraining.

| v39 test (2,350 errors) | char | BPE | char + 1 pass single-token MLM | char + 1 pass whole-word MLM | current 12L (synthetic + ft) |
|---|---|---|---|---|---|
| recall @0.1% FA | .513 | .517 | .558 | .528 | |
| recall @0.5% FA | .724 | .717 | .778 | .776 | .80 |
| recall @2% FA | .888 | .879 | .924 | .926 | .94 |
| AP | .567 | .554 | .610 | .600 | .62 |

| v53, 34 confirmed errors caught | char | BPE | + single | + whole-word | current 12L | BiQwen |
|---|---|---|---|---|---|---|
| 1% of clean chars flagged | 21 | 22 | 23 | 20 | 24 | 31 |
| 3% flagged | 23 | 25 | 28 | 28 | 29 | 34 |

- **Tokenization:** BPE (`ModernCantoneseBert-Large`) and character tie.
- **Cutting 28 -> 12 layers breaks the base as a masked LM:** hidden characters right 76% (full) -> 7.5% (our 12 layers; small CPU sample of 4 windows); first 12 layers 13%, first 20 20%. **Every detector so far, including the current one, started from this damaged cut.**
- **One pass of MLM on the cut model** (590M tokens, lr 5e-5) rebuilds much of it: single-token arm 72% right on single hidden tokens, word arm 54% on hidden words. It adds about 5 points at 0.5% FA, and on v53 at 3% flagged 28 against 23 (+0.147, bootstrap 95% +0.036 to +0.282).
- **Whole-word masking adds nothing over single-token masking** here. This does not test a model pretrained with whole-word masking from the start (as `hfl/chinese-bert-wwm`).
- **Not run:** rebuilt base -> synthetic pretraining -> fine-tune (do the two gains add up?).
- **28 layers, uncut (2026-12-09, `tmp/asr_electra_tok/run_b_28l`, scores in `tmp/ws_group_detect/v54_n1000/`):** same recipe as the 12-layer arms (real corrections only, no synthetic stage, 2 passes, lr 5e-5), 357M parameters, one run. v39 test: AP .628, recall @0.5% FA .804, @2% .957. v54, 342 errors at 3% flagged: **0.737** against E12 0.743, E12MLM 0.678, E12CUT 0.605, BiQwen2 0.839 (28L - BiQwen2 -0.102 [-0.168, -0.070]; 28L - E12 -0.006 [-0.049, +0.045]). Depth does not close the gap to BiQwen2; synthetic pretraining on top of 28 layers and a second seed are not run.

Files on `.51`, `nlp/artifacts/electra_ft/tok/`: the scripts `tokcmp.py`, `mlm.py`, `go.sh`, `go2.sh`. The checkpoints there (`run_{char,bpe,single,wwm}/`, `keep_{single,wwm}/`) were removed (section 11). Here, `tmp/asr_electra_tok/`: `eval_arms.py`, its outputs and the v53 scores; `run_char/` and `run_single/` still hold their `detector.pt`, and `run_b_28l/` the 28-layer run.

## 11. Where this stopped (2026-12-09) and what was not done

Work on this detector stopped here by decision. The shipped model is `tmp/asr_electra/12layer` (verified checksums in `SHA256SUMS`); `12layer_pretrain`, `6layer` and `asr_electra_mask2/run12_mask2` are kept here as well.

**Removed on `.51`** (`nlp/artifacts/electra_ft/`): all detector checkpoints, including the tokenization and extra-pretraining arms of §10 (`tok/run_*`, `tok/keep_*`, `tok/base12_*`), the 28-layer base used for the cut tests, and the older 6-layer pretrain. Not kept anywhere: the rebuilt 12-layer bases (`keep_single`, `keep_wwm`). They are reproducible with `tok/mlm.py` (one pass, ~2.5 h on the pod) from `ModernCantoneseBert-Large-Char` and the 12-layer cut; the scripts (`tokcmp.py`, `mlm.py`, `go.sh`, `go2.sh`) stay on `.51`.

**Ideas listed on 2026-12-09, and what happened (section 12 resumed the work on 2026-12-11/12):**
1. Rebuilt base -> synthetic pretraining -> fine-tune: run as E12RS (repaired base + synthetic stage + distillation); +0.003 over E12R on v54, so the gains did not add up.
2. Distillation from BiQwen2 scores and a full 28-layer fine-tune: both run (E28 in section 10, distillation in section 12.1), but neither is the clean dataset-versus-model test planned in section 8.

**Still not run:**
3. Would this model, fine-tuned with tags, beat `mt8`? Expected no: the earlier `kdA` student (6 of mt8's 28 layers) kept segmentation and POS but lost on names (NER F1 0.929 vs 0.950). A 12-layer student should match mt8 on words and POS at about a third of the compute and still lose on names. Direct test: `train_multitask.py` from the rebuilt base against the `kdA` numbers.
4. Continued pretraining of the full 28-layer base with whole-word masking (single-token masking as control), then the mt8 fine-tune, scored on segmentation / POS / names against mt8. Expected little: the full base is not damaged (the cut one was), and whole-word masking tied single-token masking in §10. Possible exception: word segmentation. Smaller first check: half a pass per arm (~4-5 h total with the fine-tune; 28 layers need batch 32 with accumulation on the 40 GB pod).

## 12. Distillation, a Qwen3.5 student, and a multitask decision model (2026-12-12)

All numbers: v54 (section 1), 342 EITHER errors unless a BOTH column is shown (219 errors), instance recall at 1% / 3% of clean characters flagged, paired cluster bootstrap over 293 recordings (1,000 draws). Gaps are against BiQwen2 (EITHER 0.681 / 0.839; BOTH 0.758 / 0.895). **Each model's threshold is the 1% / 3% point of that model's own scores on v54's clean characters** (a fixed flag budget, not a held-out threshold; "clean" includes errors the raters did not list). v54 has now selected among about ten models (section 9), so small differences are selection-biased. Scripts and logs: `tmp/ws_group_detect/v54_n1000/` (`eval_v54_distill.py`, `eval_v54_q35.py`, `eval_v54_q35b.py` and their `.log` / `results_*.json`).

**12.1 Distilling BiQwen2 into ELECTRA-12L** (idea 2 of section 11, 12-layer half; not the test planned in section 8). Checkpoints under `tmp/electra_12l_distill/` (`out_v1` = E12D, `out_v2` = E12R, `out_v3` = E12RS).

Data (`prepare_distill_data.py`, `data/report.json`): 1,214,380 training rows (90.6M tokens; t37 text 1,064,185 rows, `text_orig` 115,949, v39 clean pair twins 34,246). Targets per character: BiQwen2's stored score `p_u8` (soft, 0-254) by default; **227,349 confirmed real corrections override it with 1.0**, and 250,927 clean minimal-pair characters (the fixed text and its +-3 context) with 0.0. Variants, Simplified, digits and English are ignored. Holdout ban: clips, recordings and texts of v52 test, v53, v54, `v37_res` and v44 removed (12,207 ids / 401 groups). Dev/test are the same v39 splits as section 5 (8,017 / 12,008 clips).

Loss (`train_distill.py`): weighted BCE against the soft/gold target, plus 0.15 x MSE between the logit and the target's logit, plus 0.15 x smooth-L1 on the clip-maximum logit (keeps clip-level calibration); 2 epochs, batch 16,384 tokens. The three arms differ in start and mix (inferred from the step-0 dev metrics, `log.jsonl` and the scripts; the init paths are not in the logs):

| arm | start | data mix | lr, steps |
|---|---|---|---|
| E12D (`out_v1`) | `12layer_pretrain` (cut base + synthetic pretraining; step-0 dev AP 0.15, like the synthetic-only 12-layer model of section 5) | real only | 3e-5, 19,568 |
| E12R (`out_v2`) | repaired 12-layer base (`repair_12l.py`: masked-token CE + KL to the 28-layer model; fresh head, step-0 AP 0.004) | real only | 4e-5, 19,568 |
| E12RS (`out_v3`) | repaired base + synthetic pretraining on it (`pretrain_synth_on_repaired.py`; step-0 AP 0.18) | 20% synthetic batches mixed in | 4e-5, 24,460 |

| Model | @1% | @3% | BOTH @3% | gap at 3% (EITHER) |
|---|---|---|---|---|
| E12 (section 5) | 0.564 | 0.743 | 0.804 | -0.096 [-0.172, -0.069] |
| E12D | 0.588 | 0.772 | 0.845 | -0.067 [-0.134, -0.041] |
| **E12R** | 0.632 | 0.787 | 0.858 | -0.053 [-0.118, -0.026]; +0.044 [+0.006, +0.089] over E12 |
| E12RS | 0.605 | 0.784 | 0.845 | -0.056 [-0.117, -0.025]; vs E12R +0.003 [-0.024, +0.024] |
| E12R + E12RS blend | 0.623 | 0.798 | 0.858 | -0.041 [-0.110, -0.018] |
| BiQwen2 | 0.681 | 0.839 | 0.895 | |

Distillation helps (+0.044 over E12) and closes about half the gap; it does not close it. The synthetic stage on the repaired base (E12RS) adds nothing (+0.003): idea 1 of section 11 is answered. The 342 errors split WORD 216, NAME 101, missing/extra 11, other 9, particle 5.

**Trade-off on the v39 labels** (test split, each clip scored alone, `log.jsonl` of each model):

| model | AP | recall at 0.5% false alarms |
|---|---:|---:|
| `12layer` (section 5) | 0.62 | 0.79 |
| E12D | 0.35 | 0.68 |
| E12R | 0.33 | 0.66 |
| E12RS | 0.36 | 0.69 |

Switching the default to E12R trades v39 performance for v54 performance. The likely reason (not tested): E12R imitates BiQwen2's soft scores, which put weight on many characters the v39 corrections never list; those flags count as false alarms against v39 labels (v39 positives are only the corrections that were made), while v54's raters did list such errors. Do not compare E12R with section 5 numbers.

**12.2 Qwen3.5-0.8B-Base student** (`tmp/qwen35_distill/bi35.py`). 18 of its 24 layers are Gated DeltaNet (causal), made bidirectional as `fwd(x) + a * flip(fwd(flip(x)))` per layer (learnable scalar `a`, init 0.5; flip reverses only valid tokens); full-attention layers get an explicit non-causal mask. bf16 + LoRA r64, per-character head, the same loss and soft/gold targets as section 12.1 (BCE + 0.15 logit MSE + 0.15 clip-max), same data split and holdout ban, 300k rows / 19M tokens, 1 epoch on the AISS pod (about 44 min). Self-test: a future token changes earlier states, pad leak 0, batch invariance about 0.

| Model | @1% | @3% | gap at 3% |
|---|---|---|---|
| Q35A | 0.579 | 0.757 | -0.082 [-0.138, -0.056]; vs E12R -0.029 [-0.060, +0.009] |
| 0.5 E12R + 0.5 Q35A (best blend) | 0.617 | 0.816 | -0.023 [-0.090, +0.000] |

Speed: 288 clips/s on the pod slice, about the same as BiQwen2 (252), so **there is no speed gain**: any blend that includes this student costs at least as much as BiQwen2 alone (LoRA unmerged, torch conv fallback, two DeltaNet passes). Not tested: full 77M tokens, full fine-tune, the 2B model.

**12.3 Multitask: detector + option scoring in the decision format** (`tmp/qwen35_distill/bi35_mt.py`; format from the [Hugging Face "decision" post](https://huggingface.co/blog/decision): `choice` question, one logit per option, cross-entropy). Each step is one detection batch plus one batch of decision items. An option's cost is the detector's maximum error logit over the substituted span; the answer is `softmax(-scale * cost)` over the options, loss = CE + 0.3 * BCE(span logit, option != label).

Decision data (`tmp/decision_data/v3/`): train 66,877 / dev 1,421 / test 1,843. Types: G gold fix (written + fix + homophone distractors), CW clean random 2-4 character word, CC clean random character; alternatives are homophones by Jyutping with a variant filter (fold-equal pairs removed; 枝/支 and 僱/雇 added after audit). Clean-item alternatives were kept only if BiQwen2 flags the substituted span at >= 0.5 (scored on the pod, 211,353 sentences). **Gold fixes are never filtered by the teacher.** In audit 3 (two blind Claude raters, 300 items) the raters accepted the label on 99 of 100 fixes the first BiQwen2 filter kept and on 48-49 of 50 in each group it dropped (96-98%), so that filter discarded good fixes, including the errors the teacher cannot see. Clean items 100% correct. Residual gold-fix error about 1-4% (e.g. 宣 -> 選 should be 孫). Audit files: `tmp/decision_audit{,2,3}/`.

Run B (`out_mt`, 600k detection rows, 2,389 steps, 125 min): dev choice accuracy 0.977, test 0.973 (G 0.953, CW 1.000, CC 1.000; CW/CC are easy by construction). On v54:

| Model | @1% | @3% | gap at 3% |
|---|---|---|---|
| Q35B | 0.579 | 0.746 | -0.094 [-0.156, -0.062]; vs Q35A -0.012 [-0.040, +0.017]; vs E12R -0.041 [-0.076, 0.000] |
| 0.5 E12R + 0.5 Q35B | 0.629 | 0.807 | -0.032 [-0.089, -0.003]; vs E12R +0.020 [-0.006, +0.053] |

Doubling the detection data and adding the choice task did not move the detector (tie with Q35A): it plateaus near 0.75. Which of model knowledge (0.8B), LoRA capacity, or the bidirectional DeltaNet adaptation limits it is not tested; a full fine-tune, the 2B model, or a plain-attention Qwen3 would separate them.

**12.4 Proposer test** (`tmp/proposer_test/`). 310 of the 342 errors have a same-length rater fix. Candidate pools are vocabulary words / characters (from 150k train clips) with the same Jyutping (exact) or the same toneless syllables (loose) as the written span.
- **The pool misses most real fixes:** the rater's fix is in the pool for 43 of 310 (exact reading: 22). Only 98 of 310 fixes have the written span's Jyutping; 159 differ by one syllable, 50 by two. Real errors are mostly near-homophones, so homophone-only decision data covers about 14% of them.
- **Ranking, with the fix always added to the options** (an oracle test, mean 2.7 options, mostly close to two-way): fix ranked first, Q35B 0.742, BiQwen2 0.894; fix scored better than the written text, 0.784 vs 0.858. Pool hits only (n = 43): 0.837 vs 0.953. The student is behind the teacher at choosing the fix, not only at detecting.
- **Not checked:** whether v54 clips leaked into the decision training data (would inflate Q35B); the rater span may not be the exact error boundary.

**12.5 Where this stands.** The **cheap** detector is E12R alone (0.787 at 3%, BOTH 0.858 vs BiQwen2 0.895; CPU-capable). The most accurate cheap-ish option, a 50/50 blend of E12R with a Qwen3.5-0.8B student, reaches 0.816 (Q35A) or 0.807 (Q35B) at 3%, 2-3 points under BiQwen2 with the gap interval touching zero, but it costs at least as much as BiQwen2 (the student runs at BiQwen2's speed), so it is an accuracy result, not a cost result, and v54 selection bias applies (section 9). The multitask idea is not ruled out (it costs the detector nothing), but its proposer needs near-homophone candidates and training negatives (one-syllable initial / final / tone changes kept if they form vocabulary words), a leakage check against v54, and a fresh holdout for final claims. Next steps, in order: near-homophone pool and rerun of 12.4; leakage check; full fine-tune or 2B to test the detector plateau.

**12.6 Proposed next steps (outside review pasted 2026-12-12; figures re-checked against the v54 files, the reasoning is the reviewer's plus the notes below).**

Gap on v54 at 3% flagged, in errors caught of 342: BiQwen2 287 (0.839), E12R 269 (0.787), E12 254 (0.743); the remaining gap is about 18 errors. By type (E12R vs BiQwen2): WORD 0.796 vs 0.861 (about 14 of the 18), NAME 0.851 vs 0.861 (about 1), and 25 other errors (11 missing/extra, 9 other, 5 particle) carrying the rest. 42 errors (12%) were missed by both E12 and BiQwen2 (counted for E12; not re-counted for E12R). Not re-checked: the claim that 23% (E12R) vs 25% (BiQwen2) of flags land on a labelled error.

Proposed order, with checks:
1. **Fix the measurement.** Build a fresh test set (v55, 300+ errors); v54 has selected among about ten models and its gap intervals are about +-5 points. Then run the fidelity check planned in section 8: how closely E12R reproduces BiQwen2's top flags on training clips versus held-out clips (poor on training clips = capacity or optimisation; good on training but not held-out = needs more or broader data). Not run.
2. **More teacher-scored data**, since BiQwen2 can score any text (5M clips is about 5.5 h at 252 clips/s on the pod slice): more ASR transcripts, and clean text with near-sound-alike errors added (one initial / final / tone change that still forms a word; section 12.4 found real errors are mostly near-homophones).
3. **Model size under distillation:** the 28-layer run (section 10) had no teacher targets. A distilled 28-layer run and a full (non-LoRA) Qwen3.5 fine-tune on the full 77M tokens have not been run.
4. **Weight disagreements:** unlabelled positions BiQwen2 scores high and E12R low (the 46 BiQwen2-only hits are of this kind).
5. **Cheap win now:** E12R + E12RS blend 0.798 at 3% (recovers about a fifth of the gap, two CPU models of about 39 ms per clip each). The Qwen blends (0.807-0.816) are not cheap (section 12.2).
6. **To pass BiQwen2:** audio or ASR confidence; the 42 errors neither model catches look out of reach from text alone.

Cascade (`cascade_v54.log`, E12 as the filter, not E12R): re-scoring only the top 50% of clips by ELECTRA score keeps 90% of BiQwen2's recall for a 1.4x / 1.7x / 1.9x speed-up if ELECTRA costs 1/5, 1/10, 1/25 of BiQwen2. 26% of v54 clips contain errors, so on cleaner traffic it could do better; not tested on unselected data.

Notes added when recording this: (a) "all students stop at 0.75-0.79, so it is the training signal" mixes runs with different training: the 28-layer model had no teacher targets, and the Qwen3.5 student had LoRA and 19M tokens (Q35A). (b) **Doubling the teacher-scored detection rows for Q35 (300k to 600k, same kind of data) gave no gain**, so more data of the *same* kind is not shown to help; step 2 should add different data (near-homophone errors, other text), and step 1 decides whether data or capacity is the limit.

**12.7 Closing the detector gap: fidelity check, heavier logit loss, distilled 28 layers, cascade (2026-12-12/13).** Files: `tmp/fidelity/`, `tmp/electra_12l_distill/{train_distill_v4.py,out_v4,out_v4_last,out_v5_28l_last}`, `tmp/ws_group_detect/v54_n1000/{eval_v54_r2,eval_v54_d28,cascade_r2}.{py,log}`.

*Fidelity to the teacher* (share of BiQwen2's top-3% characters that the student also ranks in its top 3%; 3,000 random t37 training clips with gold-override positions excluded, vs the 1,000 held-out v54 clips):

| model | training clips | v54 |
|---|---:|---:|
| E12 (never saw BiQwen2) | 0.50 | 0.51 |
| E12R | 0.69 | 0.67 |
| R2 (below) | 0.75 | 0.71 |

E12R copies the teacher no better on clips it trained on than on unseen ones: it underfits the teacher, so more data of the same kind is not the lever (matches Q35A vs Q35B). Strong teacher flags are copied (teacher >= 0.5: 98% / 94% caught); the miss is in weak flags (v54 errors with teacher score 0.02-0.10: E12R catches 65%; 0.10-0.30: 87%; >= 0.6: 98%). On v54 at 3%: both 256, BiQwen2-only 31, E12R-only 13, neither 42. The 31 are mostly rare-vocabulary word errors (入味 -> 入寐, 立鋒 -> 立錐, 夫子之道 -> 夫子自道) with a low teacher score (median 0.075); E12R would catch 45% of them at 5% flagged and 94% at 10%. Teacher scores are stored in 1/254 steps and BiQwen2's own 3% threshold is 0.016 (step 4), so targets are coarse exactly where the gap sits (full-precision re-scoring not tried).

*Runs* (`train_distill_v4.py` = `train_distill.py` plus saving the final weights as `last.pt`; the original keeps only the checkpoint that is best on v39 dev labels):
- **R2** = E12R + 1 more epoch, lr 2e-5, logit-MSE weight 1.0 instead of 0.15 (`out_v4_last`; `out_v4` = best on v39 dev, R2B).
- **D28** = all 28 layers (357M) from the uncut base, same data, logit weight 1.0, 2 epochs, lr 3e-5, final weights (`out_v5_28l_last`; about 55 min on the pod at 60k tokens/s).

| Model | @1% | @3% | BOTH @3% | gap to BiQwen2 at 1% | at 3% | v39 test AP |
|---|---|---|---|---|---|---|
| E12R | 0.632 | 0.787 | 0.858 | -0.050 [-0.094, -0.006] | -0.053 [-0.118, -0.026] | 0.33 |
| R2 | 0.640 | 0.795 | 0.863 | -0.041 [-0.084, +0.006] | -0.044 [-0.109, -0.021] | 0.46 (best-on-dev checkpoint) |
| **D28** | 0.667 | 0.807 | 0.868 | -0.015 [-0.052, +0.023] | -0.032 [-0.094, -0.006] | 0.44 (best-on-dev checkpoint) |
| 0.5 D28 + 0.5 R2 | 0.661 | 0.801 | 0.872 | -0.020 [-0.060, +0.017] | -0.038 [-0.095, -0.011] | |
| BiQwen2 | 0.681 | 0.839 | 0.895 | | | |

R2 - E12R at 3%: +0.009 [-0.007, +0.027]. D28 - E12R: +0.020 [-0.015, +0.057] at 3%, +0.035 [-0.006, +0.080] at 1%; D28 - R2 +0.012 [-0.026, +0.050]. No single step is significant on v54, but the direction is consistent: the 28-layer model without teacher targets scored 0.737 (section 10), with them 0.807, and at 1% flagged its gap to BiQwen2 is no longer distinguishable from zero. D28's CPU speed was not measured (about 2.3x the layers of the 12-layer model). One run each, same seed; v54 selection bias applies (section 9).

*Cascade* (cheap model picks the clips BiQwen2 re-scores; `cascade_r2.log`): re-scoring the top 50% of clips keeps 0.90 / 0.92 / 0.93 of BiQwen2's recall with E12 / E12R / R2 as the filter (speed-up 1.4-1.9x); top 30% keeps 0.79 with R2. A better filter barely changes it; 26% of v54 clips contain an error, so v54 is a hard case and cleaner traffic was not tested.

*Third pass for D28 (D28C, 2026-12-13).* One more epoch from D28's final weights, lr 1.5e-5, logit_w 1.0, new batch order (`tmp/electra_12l_distill/out_v6_28l_last`, pod `~/work/electra_distill/out_v6_28l`, final weights; `eval_v54_d28c.log`). v54 EITHER 0.675 / 0.816, BOTH 0.740 / 0.872, WORD 0.833 and NAME 0.842 at 3%. D28C - D28: +0.009 [-0.019, +0.024] at 1%, +0.009 [-0.014, +0.024] at 3% (3 errors of 342; not significant). Gap to BiQwen2: -0.006 [-0.052, +0.028] at 1%, -0.023 [-0.097, +0.003] at 3%; both intervals now include zero, but the 3% interval is wide and v54 has selected among many models. D28C - E12R: +0.044 [+0.000, +0.081] at 1%, +0.029 [-0.012, +0.066] at 3%. 0.5 D28C + 0.5 R2: 0.667 / 0.816, BOTH 0.881 at 3%. On the v39 dev split the pass did not help (final rec@0.5% 0.705 vs 0.692, AP 0.355 vs 0.365; train logit MSE 0.38 -> about 0.35), so more passes over the same data are unlikely to add much.

*Not run:* D28 with more varied teacher-scored text (a train / held-out fidelity difference opened for R2: 0.75 vs 0.71); full-precision teacher logits; a fresh test set (v55).

### 12.8 Confirmation on a fresh test set (v55, 2026-12-13)

`tmp/ws_group_detect/v55_n1000/` (`prereg_v55.md` written and checksummed before any rater output or scoring; `eval_v55.log`, `results_v55.json`). Same protocol as v54: 1,000 new clips from the same held-out test split (seed 20261213, none in v53/v54; 279 recording groups, most shared with v54), two blind Claude raters per sheet, rater files frozen (`rater_md5.txt`) before scoring, models fixed in advance. 555 errors (EITHER), 465 listed by both raters; clip-level kappa 0.89 (higher than v54).

| v55, EITHER (555) | @1% | @3% | gap to BiQwen2 @1% | gap @3% | BOTH @3% |
|---|---|---|---|---|---|
| E12 | 0.560 | 0.753 | -0.150 [-0.192, -0.106] | -0.106 [-0.136, -0.053] | 0.774 |
| E12R (score.py default) | 0.643 | 0.780 | -0.067 [-0.108, -0.043] | -0.079 [-0.101, -0.032] | 0.809 |
| R2 | 0.649 | 0.811 | -0.061 [-0.092, -0.029] | -0.049 [-0.067, -0.004] | 0.832 |
| D28 | 0.681 | 0.840 | -0.029 [-0.052, +0.012] | -0.020 [-0.041, +0.025] | 0.867 |
| **D28C** | 0.679 | 0.841 | -0.031 [-0.056, +0.002] | -0.018 [-0.039, +0.026] | 0.869 |
| BiQwen2 | 0.710 | 0.859 | | | 0.888 |

Pre-registered questions:
1. D28C vs BiQwen2: at 3% it **matches** by the rule (within 0.03, lower bound -0.039 >= -0.06). At 1% it is **undecided**: the lower bound passes but the point estimate (-0.031) is just outside 0.03.
2. E12R vs BiQwen2: **below** at both rates (upper bound < 0), as on v54.
3. D28C - E12R: +0.036 [+0.012, +0.084] at 1%, +0.061 [+0.032, +0.080] at 3%: **better** than the current default at both rates. D28C - E12: +0.119 / +0.088, both significant.
4. D28C - D28: -0.002 / +0.002 (the third pass adds nothing, as the v39 dev split suggested). R2 - E12R: +0.005 [-0.010, +0.043] at 1%, +0.031 [+0.011, +0.051] at 3%.

By type at 3%: WORD (392) D28C 0.857 vs BiQwen2 0.878; NAME (137) 0.832 vs 0.839. The fixed BLEND (0.5 E12 + 0.5 BiQwen2) is below BiQwen2 on v55 (0.834).

*Speed* (`v54_n1000/speed_d28.log`, local 3090, fp32 weights, the box was also serving other jobs): E12R 1,256 clips/s at batch 32, 8.3 ms one clip at a time; D28C (356M) 572 clips/s, 17.9 ms; CPU, 4 threads: E12R 136 ms/clip, D28C 313 ms/clip. D28C costs about 2.2-2.3x E12R. CPU times are about twice the 2026-12-09 measurement of `12layer` (80 ms at 16 threads) because of load on the box; read the ratio, not the absolute figures. BiQwen2 (4B) was not timed on the same hardware.

*What this settles:* the distilled 28-layer model is the best cheap detector and is better than `12layer_v2` on unseen clips; at 3% flagged it is within 2 points of BiQwen2. Limits as v54 (Claude raters, no audio, same source and mostly the same recordings). `score.py` still defaults to `12layer_v2`; switching it is a decision for the maintainer.

### 12.9 BiQwen2 scores brought up to final_v39 (2026-12-13)

The stored BiQwen2 table `full_biqwen2_v37.parquet` scores the v37 text; v38/v39 changed the text of 35,085 clips (same 1,085,601 ids). Those rows were re-scored on winrex2 (RTX 3080 GPU 2, `vllm/vllm-openai:v0.25.1` image with torch 2.11 / transformers 5.13 plus `peft` 0.22, 8.1 min, 75 clips/s; job folder `winrex2:~/projects/bq_rescore_v39`, local `tmp/bq_rescore_v39/`). Parity on 1,000 unchanged control rows scored in the same run: 98.4% of characters byte-identical to the stored scores, 99.6% within 1/255, max difference 8/255 (bf16 batching). Result: **`tmp/qwen3_typo_ft/full_biqwen2_v39.parquet`** (same columns; every row outside the 35,085 identical to v37). On the changed rows the clip-max score fell from a median 0.79 to 0.23 (clips >= 0.5: 85% -> 37%), so most fixes removed what BiQwen2 flagged; the 37% still >= 0.5 have not been looked at. Dataset-wide, clips with a max >= 0.5 fall from 21.6% to 20.0%.

### 12.10 What is still flagged in the changed clips (2026-12-13, one reader, no audio)

12,795 of the 35,085 changed clips still have a BiQwen2 clip-max >= 0.5 (§12.9). A random 100 of them (`tmp/bq_rescore_v39/sample100.json`, seed 13; top-scoring character, context, the v37->v39 edit) were read by me against the text only, knowing which character BiQwen2 flagged (so anchored on it, and no heard Jyutping or audio used). Reading: about 86 of 100 look like a real remaining error (wrong character in context: transliterations such as 互級, 論剛, 肖澤宇, 職田信孝; garbled phrases; misread terms), about 4 look acceptable (正途, 一揸人, 底下, 階下囚), about 10 are unclear. This overstates precision because of the anchoring; it says that the flagged set is mostly not noise, not that 86% would survive a blind rating.

Cause, in at least 15 of the 100: **the fix was applied to one occurrence and the same wrong string was left elsewhere in the clip** (尹錫月 vs 尹錫悅, 基顛 vs 基甸, 扁薦 vs 扁鵲, 織田信孝, 瑪嘉烈, 議息 vs 意識, 殘 vs 蠶, 解鈴還需係靈人 and others). Counting only edits whose wrong string is >= 2 characters (9,001 edits): in **473 clips the wrong string still occurs in the final_v39 text and BiQwen2 scores it >= 0.5** (list in `tmp/bq_rescore_v39/incomplete_fixes.json`; top: 文慧->旻憓 30, 思培->詩蓓 15, 意識->議息 13, 波嘢->般若 11, 喉糾->猴痘 8). This is a lower bound (single-character edits not counted) and some are legitimate uses (家政, 意識, another person called 文慧), so it needs the same context judging as the other term fixes. Nothing was changed in the dataset.

### 12.11 Fix list for the partial fixes (2026-12-13; built, NOT applied)

`tmp/bq_rescore_v39/fixlist/` (`build_req.py`, `run_clef.py`, `fixlist_v39_partial.parquet`, `audit_sheet.tsv` + `audit_key.json`). Candidates: an edit v37->v39 that replaced a >= 2-character string, where the same wrong string still occurs elsewhere in the clip's v39 text and BiQwen2 (full_biqwen2_v39) scores that occurrence >= 0.5 (guard 1): 529 occurrences in 473 clips (95 more were dropped by the BiQwen2 gate), 323 distinct (wrong, fix) pairs. Judge: clef (`/v1/systemone`), two options (written vs the fix already used elsewhere in the clip), the occurrence marked in the whole clip, heard Jyutping, one request per occurrence, no errors. Result: p(fix) >= 0.9 for 438, 0.5-0.9 for 72, below 0.5 for 19. Tiers by (clef, how often the wrong string occurs in the whole v39 text, a real-word guard): **tier 1** clef >= 0.9 and the string occurs <= 20 times in the dataset (garbles, rare names): 248 occurrences / 227 clips; **tier 2** clef >= 0.9 but the string is a common word (意識 10,358 times, 各自, 安裝, 神經, 碩士, 家政, 港紙, 信譽, 鼓動...): 190 / 175 clips; **tier 3** clef below 0.9: 91 / 77 clips. Blind audit sheet of 150 (60 tier 1, 60 tier 2, 30 tier 3, shuffled, tier hidden, key in `audit_key.json`): rate y / n / u in the last column. Rule to apply, as for the earlier term fixes: a tier is applied only after its audit sample passes (lower bound >= 90%); nothing was written to the dataset or the manifests.


### 12.12 Partial-fix delta (tiers 1 and 2), built 2026-12-13, NOT applied

Audit of the 150-row sheet (§12.11) rated by an Antigravity worker (agy, blind: sheets only, key files set to mode 000 meanwhile; `tmp/bq_rescore_v39/fixlist/agy_rater/`, md5s in `agy_rater_md5.txt`): tier 1 60/60 fix right, tier 2 60/60, tier 3 27/30 (3 u; lower 90% bound 77.4%, not applied). agy answered B on 147 of 150, so it separates nothing; my own unblinded-to-key but text-only read of 22 tier-2 and 30 tier-3 rows agreed (no clear false fix; doubts only on the u rows and #146 敎宗 variant). A model rating, not a human audit; the sample had no bad fixes, so it cannot estimate the false rate of tier 2.

Delta: `tmp/ws_group_detect/v39_layer/v40_partial_delta.parquet` (script `build_v40_partial_delta.py`, md5 f2821ae62f87a2ae6647aefb369c715b): 402 clips / 438 edits, same schema as `v39_delta.parquet`, base = `final_clean_5-25s_v39.parquet`, all edits same length (tags/offsets unchanged, text_tagged rebuild asserted), note gets `+partial1`. Top edits: 文慧>旻憓 27, 思培>詩蓓 18, 意識>議息 13, 波嘢>般若 9. No apply script run; Genkai untouched.

**Applied 2026-12-13 on the maintainer's go:** new Genkai layer `diar_run/final_v40` = `final_v39` + `v40_partial_delta.parquet` (402 clips, 438 edits). `_apply_v40_check.json` ok (110 shards, 1,085,601 rows, 402 delta rows, 0 other columns changed, digest `12cfeaf83ea2764b51831b5cbfd29b20` = expected), job 7821725 (job 7821503 wrote the shards but was killed for memory in the diff phase on b-batch-mig; rerun with `--workers 2`; the a-batch queue was 3 days). Manifest `final_clean_5-25s_v40.parquet`, ledger `text_ledger_v40.parquet`. `final_v39` is still on Genkai (not deleted, waiting for the maintainer). Scripts: `tmp/ws_group_detect/v39_layer/apply_v40.py`, `apply_v40_a.sh`. Genkai hand-off line added (backup `speech_dataset_handoff.md.before_v40`).

final_v39 DELETED on Genkai 2026-12-13 on the maintainer's yes; final_v40 is the only layer (manifest v39 and ledgers kept).

### 12.13 Proposer pilot with the BiQwen2 flag (agy gemini-4-neon-low), 2026-12-13 — measurement only

`tmp/ws_group_detect/v57_flag_proposer/` (prereg_v57.md + md5s written before any proposal; build.py, run.sh, sheets/, proposals/, props.json, unlisted.json). Population: the 222 of 1,000 v54 clips where BiQwen2 has max p >= 0.5; 5 sheets; hint line marks chars p >= 0.5 in 【】; one agy neon-low session per sheet, all 5 valid (~0.6% of the weekly Gemini quota). These clips hold **183** known v54 errors with a same-length rater fix (132 clips). A first count of 95 was wrong (I indexed the instance list by clip number instead of index; `inst['clip']` is the 0-based index into S).
- Proposals 221 (1.0 per clip). **Span found 153/183 = 83.6%; exact known fix 124/183 = 67.8% (Wilson 60.7-74.1%)** against 40/61 = 65.6% for the blind run (v46 pilot, other clips): no real gain from the hint. Several misses are acceptable alternatives (小鴻灣 -> 蠔 only the char, 循回 -> 循環 vs 輪迴, 移併 -> 夷平 vs 移平).
- 60 proposals are not on the known list. My text + heard-Jyutping reading, approximate: about 45 right or plausible (亞外 -> 額外, 省候 -> 稍後, 屋住 -> 屋主, 收禮 -> 修例, 照乎 -> 似乎, 英經輪 -> 英京輪, 歐比 -> RB, 岸 -> 按, 百 -> 或, 兌 -> 意 ...), about 8 names I cannot check, about 7 doubtful (師承一 -> 詩成泣, 有殼 -> 遊學, 方意 -> 方姨, 細物 -> 細密 ...). Raw precision of unlisted proposals about 75%, below the 90% bar in the prereg; the clef/qwen judge step (rule R', which gave 96/96 right on the blind run) was NOT run here.
- Reading by the prereg rule: the hint does not help (recall within noise of blind; raw precision under 90%). The blind format stays; the judge step is what makes proposals safe. Next step if wanted: run the judge (both orders, p >= 0.7) on these 221 and read the passers.

**12.13b Clef judge on the 221 proposals** (`v57_flag_proposer/judge.py`, `judge_out.json`; self-hosted clef, two options in both orders, p = probability of the proposed fix, rule = min over both orders; 442 calls, 0 errors). Min p >= 0.5: 195; **>= 0.7: 172 (0.77 per flagged clip)**; **>= 0.9: 112 (0.50 per clip)**. Of the 131 proposals equal to a known rater fix, 115 pass 0.7 and 79 pass 0.9 (judge misses some real fixes, e.g. 城報->成報 0.51, 功分->功勳 0.58). Passers at 0.7 not equal to a known fix: 37 unlisted + 20 on known errors with a different fix; my text-only read of the unlisted 37: about 32 right or plausible, doubtful 標準呢->標準嘅 (0.95, would break 標準呢一個月期), 細物->細密, 方意->方姨, 長晉->詳盡, 大喺->但係; at 0.9 the 19 unlisted look right except 標準呢->標準嘅. Caveat for the 12,000 changed-but-still-flagged clips: this population is a random sample of v37-era flagged clips, whereas those 12k already had fixes tried, so the yield there is probably lower. Not applied; no audit run.

### 12.14 Pilot on the real still-flagged changed clips (agy neon-low proposer + clef judge), 2026-12-13 — measurement only

`tmp/ws_group_detect/v58_real12k/` (prereg_v58.md + md5s before any proposal; build.py, run.sh, judge.py, rater/, rater_key.json). Population: 11,614 clips changed v37->v39, BiQwen2 (v39) max >= 0.5, heard available, not in v40 delta. 250 random (seed 58), 5 sheets, blind format. Proposals 368 (1.47/clip). Clef judge, both orders: **min p >= 0.7: 316 (1.26/clip); >= 0.9: 215 (0.86/clip)**.
Precision: all 316 passers rated blind by an agy worker (A keep / B fix / u), judge scores hidden, plus 40 reversed decoys (transcript already carries the fix; right answer A): **decoys 40/40 A (rater is not biased to B)**; real passers **315 B / 1 u / 0 A** (0.997, Wilson 90% lower bound 0.986); band 0.7-0.9 101/101, band >= 0.9 214/215 (u: 音宅->陰宅). My own text-only read of a random 32 passers: about 28 right, 4 unsure (淋碩->冧石, 雕時->刁時, 細城->勢成, 禮韻->麗灣), 0 wrong. Proposer, judge and rater are all LLMs (correlated); the independent read is small. Projection to 11,614 clips: about 14,600 fixes at 0.7, about 10,000 at 0.9 (sample of 250, so wide); cost about 233 sheets = ~28% of one weekly agy quota (80% left on 2026-12-13) + about 34,000 judge calls. Not applied; a full run would still need the dataset audit (150 changes + 20 controls, new blind rater, Wilson lower bound >= 0.90).

### 12.15 Full run on the still-flagged changed clips: proposals, judge, delta, audit (2026-12-14) — delta built, NOT applied

`tmp/ws_group_detect/v59_full12k/` (prereg_v59.md + md5s: run rules before the run, delta/audit rules before the delta was built). Proposer: agy gemini-4-neon-low, v46 driver with the weekly floor set to 50% (maintainer: "stop when <50%"): **176 of 228 sheets = 8,800 of 11,364 clips** (the 250 pilot clips of §12.14 excluded) before the floor (49% left; started at 78%, about 41K tokens/sheet); sheet 79 failed 3x (invalid output), 167 stopped, sheets 179+ never started (about 2,500 clips left for a later week). 13,378 proposals (1.5/clip). Clef judge both orders (26,756 calls, 0 errors, ~5/s): min p >= 0.5 12,274; **>= 0.7 11,192 (1.27/clip, pilot 1.26)**; >= 0.9 7,708.
Delta `v41_prop_delta.parquet` (script `build_v41_delta.py`, md5 14c8cc55bd005013a6119eaad1b4be73): guards Han-only, same length, span >= 2 chars (81 single-char dropped), old string unique in the clip (937 dropped); 156 length-changing + 112 non-Han dropped; **9,906 edits in 6,639 clips** (3,034 in band 0.7-0.9, 6,872 >= 0.9), no clip with laugh tags, note suffix `+prop1`, base text = v39 = v40 for these clips.
Audit (new blind agy worker, sheets only, scores hidden): 150 random changes (75 per band) + 20 reversed decoys: **decoys 20/20 A; real changes 150/150 B** (band 0.7-0.9 75/75, lower 90% bound 0.965; band >= 0.9 75/75, 0.965; all 150: 0.982). My own text-only read of a random 40 of the 150: about 38 right, 2 unsure (非水->非常, 成族長->贈族長), 0 wrong. Proposer, judge and rater are all LLMs (correlated); the independent read is small. Needs the maintainer's go to apply as `final_v41` on top of `final_v40`.

**Applied 2026-12-14 on the maintainer's go:** `diar_run/final_v41` = `final_v40` + `v41_prop_delta.parquet` (6,639 clips, 9,906 edits). `_apply_v41_check.json` ok (110 shards, 1,085,601 rows, 6,639 delta rows, 0 other columns changed, digest `f720b24b491b9029992dbda4f96a1940` = expected), job 7828414, 476 s. Queue lesson: a **short, small a-batch job (8 cores, 30 min) started within a minute** while the 3 h b-batch-mig copy showed a start estimate of 12-27; for a CPU-only apply submit `rscgrp=a-batch`, `vnode-core=8`, `elapse=00:30:00`, `--workers 2`; delete any duplicate queued copy before the first one writes. Manifest `final_clean_5-25s_v41.parquet`, ledger `text_ledger_v41.parquet`. `final_v40` is still on Genkai (waiting for the maintainer to say delete). Hand-off line added (backup `speech_dataset_handoff.md.before_v41`).

final_v40 DELETED on Genkai 2026-12-14 on the maintainer's yes; final_v41 is the only layer (manifest v40 and ledgers kept).

### 12.16 Fresh error-rate measurement on final_v41 (2026-12-14) — measurement only
`tmp/ws_group_detect/v60_errrate_v41/` (prereg_errrate_v41.md, result.md, score.log). 200 random clips of the v41 text (minus the v37-residual and v44 clips), two fresh blind Claude readers, my third pass. **Rater 1 16.5% (12.0-22.3), rater 2 20.5% (15.5-26.6) of clips with >= 1 wrong written word; union 24.0%, intersection 13.0%, kappa 0.64; confirmed by my reading 47/200 = 23.5% (18.2-29.8), about 255,000 of 1,085,601 clips.** 57 distinct errors, 54 real / 3 unsure / 0 false; WORD 37, NAME 17; about 1.0% of characters wrong. v44 on v39: 26.0 / 28.0 (union 30.5, intersection 23.5, kappa 0.82); the lower figures are not a measured improvement (v40+v41 touch 0.65% of clips, 3 of these 200; raters differ, interval about +-6 points). The sample is sealed: its errors are not fed into a fix list.

### 12.17 Name lane: propagation, Clef-2, final_v42 (2026-12-15)
- BiQwen2 catches only 5/17 name errors of the sealed v60 sample (>= 0.5); a rare/common sound-pair miner covered 1/14 (not useful).
- **Propagation lane:** the 1,918 audited v40/v41 fixes (old >= 3 chars) repeated at their other occurrences (31,203 places), decided per occurrence by Clef-1 (Genkai c-batch, 1 H100, 5.4 req/s) and Clef-2 (pod :8012, ~6 req/s; corr 0.89): 19,600 places pass both at 0.7. Audit 1 (170 items, agy Gemini) was void: decoys 18/20; the failures sat in band C (old occurs 201-1000 times: 美國家->美國嘅, 為主要->為咗要). Audit 2 (bands A <= 50 and B 51-200 occurrences, 100 new items + 20 shuffled decoys, Claude Sonnet 5.5 via agy): A 49/50, B 49/50 (Wilson 90% lower 0.915), decoys 20/20; my read of 40: 0 clearly wrong. Applied as final_v42 (11,765 edits / 11,435 clips, digest 77eac088..., note `+prop2`); final_v41 kept. Files: tmp/ws_group_detect/v61_names (prereg_prop_audit*.md), v39_layer/build_v42_delta.py, apply_v42.py.
- **Clef-2 vs Clef-1:** as judge on the 310 v54 known errors (both orientations) 92%/98% vs 87%/93% (3 vs 11 would-break-right-text). As detector (clip level, 1,000 v54 clips) AUC BiQwen2 0.850, Clef-2 0.844, Clef-1 0.753; per error found: BQ 43%, Clef-2 55%, union 64% (names 40/53/59). Clef-2 flags ~2.4x more clean-looking clips.
- **v63 pilot (Clef-2-flagged, BQ-unflagged clips):** 32.5% of 4,000 random clips flagged; 250 -> 114 agy proposals, 0.32 passers/clip; audit (Claude rater, shuffled rerun) real 53/56, decoys 13/14 + 1 u, lower bound 0.873 < 0.90: not approved. The first sheet (decoys at positions 1-14) was void.
- Gemini weekly quota was 17% on 2026-12-15; agy Claude models (claude-sonnet-5-5-medium) use a separate quota and served as blind raters.

### 12.18 Error-rate measurement on final_v42 (2026-12-15)
Fresh sealed sample of 200 clips (tmp/ws_group_detect/v64_errrate_v42, excludes the v37, v44 and v60 samples). Raters: 21.5% / 19.0% (union 25.0%, intersection 15.5%, kappa 0.71). My read of the 59 distinct errors: 45 real, 12 unsure, 2 not (有騙徒, 冇錯 valid). Confirmed clip rate 19.5% (14.6-25.5). Pooled with v60 (47/200 on v41): 86/400 = 21.5% (17.8-25.8), about 233k of 1,085,601 clips (193k-280k). Types: WORD 48, NAME 9 of 59 (v60: NAME 17 of 57). v42 changed 1.05% of clips, so v60 vs v64 is within sampling noise, not a measured improvement. Not used for any fix list.

### 12.19 Fable proposer on the leftover flagged clips -> final_v43 (2026-12-15)
- Fable (lean headless `claude -p`, no tools/settings/session, instructions + sheet inline) as proposer: 24k tokens vs 83k as a Claude Code subagent; on the 222 v54 clips / 183 known errors exact fix 63.4% (neon-low+hint 67.8%, Opus 54.1% and Sonnet 41.0% on sheets 1-2/all), span found 86%. Dirs v65-v67.
- v68: 52 sheets / 2,564 leftover BiQwen2-flagged clips of v59, $27.61, 3,786 proposals; Clef-1 (Genkai) + Clef-2 (pod) both orders: both >= 0.7 -> 2,685 edits / 1,760 clips after guards. Blind audit (Claude subagent, shuffled decoys 19/20 + 1 u): band >= 0.9 75/75 (0.965), band 0.7-0.9 71/75 (0.886, not built).
- Sound check (from the 偽元 -> 會員 case, heard ngai6 jyun4 = 藝員): the audit judged "plausible and better", not "matches the sound". Added a guard: drop an edit when the old text's toneless Jyutping occurs in the heard Jyutping and the fix's does not (263 of 1,759). Result: final_v43 = final_v42 + 1,496 edits / 1,173 clips (`+prop3`), digest 5cc080a2..., job 7836636 (438 s). final_v42 kept.

### 12.20 Tags, word lists and rarity as error signals (2026-12-15, measurement only)
Full report: [tagger-error-signal-report.md](tagger-error-signal-report.md). On the 310 known v54 errors (wrong vs fixed text): an impossible-POS check flags 24 vs 8 (about 6 to 8% of errors); a 78k-word list plus rarity flags 37% vs 24% with 43% of ordinary clips flagged (too noisy); Votee document-frequency rarity (T = 5) flags 18% vs 5% with 14% of ordinary clips flagged (precise, low recall). About 88 to 90% of the 23,569 audited fixes had a rare or unknown wrong form; sense-only homophones are about 6% of known errors. Lean (GaakziKG) was not used: its clause builder gave no edges on these clips.

### 12.21 Retry of the 3,353 flagged-but-uncorrected clips with Clef-2 (v70, 2026-12-16)

`tmp/ws_group_detect/v70_retry_c2/` (`prereg_v70.md` before any request; `analyse.py`). Population: the 11,364 BiQwen2-flagged clips of v59 minus every clip with an applied edit in v41/v42/v43 = 3,353 (2,127 agy-proposed, 1,226 Fable leftover); 8,011 flagged clips were already corrected. Only 1,436 agy proposals exist for those clips (the rest got none); scored with Clef-2 on the pod in both orders (2,872 requests, 0 errors); the 1,380 Fable proposals on them reuse the v68 Clef-2 scores. Clef-2 min p >= 0.7 on 1,139 of the 1,436 agy proposals (79%, against 41% for Clef-1). After the v43 guards (Han-only, same length, span >= 2, old string once, sound guard): **1,187 proposals on 986 clips survive**, of which Clef-2-only passes (Clef-1 below 0.7, never double-judged) are 741 proposals (agy 467: 328 at >= 0.9, 139 at 0.7-0.9; Fable 274: 190 / 84), and Fable proposals both judges passed but that sat in the unaudited-fail 0.7-0.9 band of min(c1,c2) are 446. The agy Clef-1 passers (585) were all dropped earlier by the guards (old string not once, single character), which is why none of them was applied. Nothing built or applied: single-judge Clef-2 passes are an unaudited class (the v68 0.7-0.9 band failed at 0.886) and need a blind audit first.
Audit (2026-12-16, pre-registered in `prereg_v70.md`, one blind Sonnet rater, 75 real + 20 reversed decoys from the Clef-2 >= 0.9 / Clef-1 < 0.7 class of 518): decoys 19/20 A + 1 u (rater valid); real **68/75 B = 0.907, Wilson 90% lower bound 0.836 < 0.90: FAIL, not built** (agy 42/47, Fable 26/28). The 7 misses were 6 `u` and 1 `A`, all on names or rare words (長埋浩園, 偉能工程, 雅礱, 阿甲, 禤惠儀, 普縉; 柏林寺 rated A), where a text-only rater cannot decide. Not re-tuned; the sealed samples were not used.
Maintainer note on the misses (2026-12-16, not used to re-score the audit): 長埋浩園 is the verb 長埋 plus the noun 浩園, and 阿甲 is 阿根廷足球甲級聯賽 (Argentine Primera Division), so two of the seven `u` answers are very likely correct fixes the text-only rater could not know. The heard-sound check does not separate old from new for any of the seven (four are exact homophones, three match neither). Next: a fresh pre-registered audit of the remaining 423 proposals of the class with a rater that can look names up.
Votee n-gram check of the 7 misses (df = documents in the 6.7M-doc index, `v70_retry_c2/votee_out.tsv`, descriptive only, not used to re-score): 長埋號院 0 -> 長埋浩園 90; 阿夾 1 -> 阿甲 467; 禤惟怡 0 -> 禤惠儀 1,227; 雅龍 7 -> 雅礱 91 (four fixes clearly supported); 偉能工程 0 / 0, 柏林子 1 -> 柏林寺 2 (uninformative); 普進 3,014 -> 普縉 353 (old is the commoner string). Rater accuracy by count class over all 75 real items: new >= 5x old 43/47, new <= old 18/20, between 7/8.
Audit 2 (2026-12-16, pre-registered in `prereg_v70.md`; fresh 75 + 20 decoys from the remaining 423, rater shown Votee document counts of both options alone and next to the neighbouring characters, no web): decoys 20/20 A; real **70/75 B = 0.933, Wilson 90% lower bound 0.869 < 0.90: FAIL, not built** (agy 42/45, Fable 28/30; misses 2 `A`: 龍獅頂尖, 展玉; 3 `u`: 嘴着/墜着, 修園/修元, 宣流/休閒). Audits 1 and 2 are separate samples (68/75 and 70/75); pooled 138/150 = 0.92 is a post-hoc figure, not a pre-registered pass. The class (Clef-2 >= 0.9, Clef-1 < 0.7, 518 proposals, about 440 clips) is not applied.

### 12.22 Sound-near candidate proposer test on the known errors (v71, 2026-12-16)

`tmp/ws_group_detect/v71_proposer_test/` (`prereg_v71.md` before the lists were built; `step1.py` alignment + candidates, `evaluate.py`; evaluation only, nothing applied). Data: the 291 known errors with heard Jyutping; 270 in scope (span of 2-4 characters, same length as the fix). Method: align the clip's heard syllables to the text's Jyutping (DP), take the heard window of the span, brute-force the 56k-word list (words.hk + segmentation lexicon) with a weighted syllable distance, keep the 50 nearest.
- **Vocabulary is the limit:** the true fix is a word of the list for only 84 of 270 (31%); for those the sound list contains it in the top 50 for 89%. So the candidate list holds the fix for 75 of 270 = 28% (top-10: 25%, top-1: 18%). Names, rare words and transliterations are absent (the Votee `auto_words.txt`, 53k words, lacks them too).
- **Sound scorer:** hand-set costs and a phonetic-feature scorer (`sound2.py`: vowels as height/backness/rounding targets, diphthongs as two targets so au~ou 0.25, n~l 0.25, ng~null 0.25, coda classes) give the same recall (75 vs 72 in the top 50). Costs learned from heard-vs-reference confusions on 12,368 clips (`learn_sound.py`) saturate (the recogniser rarely confuses au/ou), so they were not used.
- **Ranking the 75 items where the fix is in the list** (written string included as a competitor), top-1 / top-3: sound only 31% / 77%; Votee context counts (two characters each side) 37% / 72%; masked-LM gain (ModernCantoneseBert) 41% / 63%; Clef-2 pairwise against the written form 65% / 91%; sound + context counts 57% / 84%; sound + masked-LM 63% / 85%; **logistic regression on all signals, 5-fold by item: 84% / 99%** (weights: sound 2.97, Clef-2 logit 0.70, context counts 0.29, masked-LM 0.05, written-string prior -1.37). Votee count of the string alone is useless (5% top-1).
- Clef-2 as one 80-way choice (item 77) was poor (樞紐 0.06); pairwise against the written string works.
End to end this is 63 of 270 in-scope errors found at rank 1 (23%), capped by the vocabulary. Next: a name/rare-word vocabulary mined from text (dataset corpus + Votee counts) so the pool covers the 69% of fixes that are not list words.

### 12.23 Mined vocabulary + sound-near proposer, end to end on the known errors (v72, 2026-12-16)

`tmp/ws_group_detect/v72_vocab/` (`prereg_v72.md` before the build; `mine.py`, `pool.py`, `evaluate2.py`). Vocabulary: every 2-4 character string of the dataset texts (v39 text, minus the 6,515 sealed / evaluation base clip ids) with count >= 3 and PMI >= 4 at every split point: 1,859,500 strings (62k / 489k / 1.31M of 2 / 3 / 4 characters). Sound pool: vectorised weighted syllable distance (`sound2.py`) over the 56k list words plus the mined strings (ties broken by corpus count).
- **Coverage of the 270 in-scope known fixes:** list 31%, mined vocabulary 48%, either 56%; of the 186 fixes that are not list words, 37% are in the mined vocabulary (e.g. 蕭澤頤, 黃碧如, 費茲傑羅, 小蠔灣).
- **Recall by sound alone:** fix at rank 1 28.5%, top-10 45.9%, top-50 49.3% (list only: 27.8%), top-500 52.6%.
- **Ranking the 133 items with the fix in the top 50** (written string included as a competitor), rank 1: sound only 30%; Votee context counts 37%; masked-LM 40%; Clef-2 pairwise 77%; sound + context counts 53%; **logistic over all signals (5-fold by item) 89% (top-3 98%)**; weights: sound 3.05, Clef-2 logit 0.84, context counts 0.33, written-string prior -1.22, list-word -0.64. Corpus count alone 11%, Votee count of the string alone 9%.
- **End to end over all 270:** right fix at rank 1 for 44% (top-3 49%), against 23% with the word list alone. Limits: the span is given (this is not detection); 44% are still out of reach of the vocabulary (counts < 3, low cohesion, or the string never appears elsewhere in the corpus); the model is trained and cross-validated on the 133 in-list items only; 50 Clef-2 pairwise requests per span.

### 12.24 Sound-near proposer on the 3,353 waiting clips (v73, 2026-12-16)

`tmp/ws_group_detect/v73_live_proposer/` (`prereg_v73.md` before the run, audit rules appended after the counts and before sampling). Spans = BiQwen2 characters with p >= 0.5 (runs of 2-4 characters as one window; a single character gives 2- and 3-character windows); heard window by DP alignment; 10 nearest by sound over list + mined vocabulary; stage-1 (sound + Votee context + corpus count, frozen on the v72 items; 5-fold check 91% top-3, bar 85%), top 3 per clip to Clef-2 pairwise (10,047 requests, 0 errors), frozen final logistic; guards as v43.
- Counts: 9,560 windows over 3,349 of the 3,353 clips; 5,085 windows with a candidate; guards dropped 1,302 (sound) + 643 (old not once); 2,364 clips with a proposal; P >= 0.5 1,589, >= 0.8 1,049, >= 0.9 815, >= 0.95 644.
- **Audit (seed 73, 75 real + 20 decoys from P >= 0.9, blind text-only rater, Votee counts shown): real 54/75 = 0.720 as B (13 u, 8 A), Wilson 90% lower bound 0.628 -> FAIL (bar 72/75). Decoys 17/20 as A, below the pre-registered 19/20, so the rater is void by the rule as well.** Not applied, nothing proposed for a delta.
- Misses are mostly garbled or heavily wrong sentences where the span is not the real error (啦嚇毀->啊委聘, 個囪->哥羅, 耍名->寫明) and plausible-looking one-character fixes the rater would not commit to (動話->動畫, 案危->安危, 巡市->巡視 answered A/u). Known-error ranking (89% at rank 1) does not transfer because there the span was the true error; on the live set the span is a BiQwen2 flag and a good share of those flags are not errors or are not 2-4 character word errors.

### 12.25 v73 proposals with three gates (v74, 2026-12-16)

`tmp/ws_group_detect/v74_gated/` (`prereg_v74.md` before sampling; gates chosen after the v73 audit and its post hoc diagnosis, disclosed). Gates on each window's best candidate, before one proposal per clip: written string matches its heard window (d_old <= 1.0), new string has Votee neighbour support (context score > 0), Clef-2 pairwise >= 0.5 alone. 5,085 window bests -> 3,140 after guards -> 361 clips after the gates (P >= 0.9: 316; 39 of them were in the v73 audit and were excluded). Audit: fresh seed 74, 75 real + 20 reversed decoys, Opus blind rater, Votee counts on the sheet.
- **Real 60/75 = 0.800 as B (12 u, 3 A), Wilson 90% lower bound 0.714 -> FAIL (bar 72/75). Decoys 20/20 (rater valid).** Not applied.
- Misses: the three A answers are name variants (漆鹹->漆咸, 埃菲->艾菲 twice); the 12 u include proposals that look right to me (案哋->我哋, 共共->公共, 沙號->稍後, 莉沙->莉莎) and some that are not (惡高->角度, 馮嘅->放假, 區釣->機構, 家顛->階段). Up from 0.72 (Sonnet rater, ungated) to 0.80, still short of the bar.

### 12.26 Strict filter + two-order judge, whole-set audit (v75, 2026-12-16)

`tmp/ws_group_detect/v75_strict/` (`prereg_v75.md` before the judge run). Filter chosen post hoc from the 150 audited items of v73/v74 (context score >= 3, Clef-2 pairwise >= 0.9, P >= 0.99, not audited before): 54 clips; the reversed-order Clef-2 judge (p >= 0.9 in both orders) dropped none. Audit: all 54 + 20 reversed decoys, Opus blind rater.
- **Real 54/54 as B (Wilson 90% lower bound 0.952), decoys 12/20 as A (4 B, 4 u) -> by the pre-registered rule the rater is VOID, so the 54/54 does not count.**
- Why the decoys failed: I drew them from the other gated proposals, whose "right" side is a proposal, not a verified fix. The four B answers are 電話 vs the simplified-character form 电话, 人士/人事, 一本/日本 and 只係/資係, i.e. at least three are ambiguous or arguably right as shown. A rater that answers B to everything would also score 54/54, so the result cannot be read until decoys with known truth are used.
- Not applied. Next (pending the maintainer): re-rate the same 54 with 20 decoys taken from the known-truth set (known310 corrections, fix shown as the transcript's own writing).

### 12.27 Re-rating the v75 set with known-truth decoys (v76, 2026-12-16): PASS for this set

`tmp/ws_group_detect/v76_rerate/` (`prereg_v76.md` before the sheet). Same 54 proposals; 20 decoys from the 133 known-error corrections of v72 (fix shown as the transcript's own writing); a fresh Opus rater.
- **Decoys 20/20 (rater valid). Real 53/54 as B = 0.981, Wilson 90% lower bound 0.921 >= 0.90: PASS.** The one miss is a "can't tell": 腳事 -> 各自.
- Scope: the pass covers exactly these 54 clips (whole-set audit, none of them in the v73/v74 audits; the filter that selected them was chosen post hoc from those two audits, which is disclosed in `prereg_v75.md`). It says nothing about the other flagged clips: the broader P >= 0.9 classes failed (v73 0.72, v74 0.80).
- Not applied. If the maintainer says go: delta of 53 edits (drop 腳事->各自), apply script with the v43 guards, as the earlier layers.

### 12.28 final_v44 delta built, NOT applied (2026-12-16)
`tmp/ws_group_detect/v39_layer/`: `build_v44_delta.py` -> `v44_prop_delta.parquet` (md5 7df5f85c1af917543ccc392d91c72716) = **53 same-length edits / 53 clips** (the v76-audited set minus 腳事->各自; note `+prop4`) on the final_v43 text; the local reconstruction of v43 reproduces the recorded digest 5cc080a2... (check passed), expected digest after v44 **02aa30646f66e282453c58dd876233ee** (`v44_digest.txt`). `apply_v44.py` (copy of apply_v43 with the layer names changed, compiles) and `apply_v44_a.sh` (a-batch, 8 cores, 30 min, `--digest` set). Nothing copied to Genkai, nothing submitted.
- My own read of the 53 (context printed): most are clearly right (港匯弱勢觸發弱方兌換, 財經事務及庫務局, 言之鑿鑿, 華維迪, 譚德塞, 梵蒂岡, 福岡, 何漢權, 推翻); a few I cannot confirm from the sentence alone and would check or drop: 步足->捕捉 (probably 競步), 金將->今仗, 雲漢->環看, 人時->人士, 法嚟->法例.

**final_v44 APPLIED 2026-12-17 02:12 JST on the maintainer's go ("apply all 53"):** Genkai job 7843412 (a-batch, 8 cores, 519 s). `final_v44/_apply_v44_check.json` ok = true, 110 shards, 1,085,601 rows, delta_rows 53, other_cols_differ 0, wrong 0, changed_not_in_delta 0, manifest_differs 0, digest `02aa30646f66e282453c58dd876233ee` = expected. Files copied with equal md5 (delta 7df5f85c..., apply_v44.py 0d152dfb..., apply_v44_a.sh 5f29dff8...). Manifest `final_clean_5-25s_v44.parquet`, ledger `text_ledger_v44.parquet`. `final_v43` (62 GB) kept; the hand-off file was not updated.

### 12.29 Alignment gap and Qwen3-ForcedAligner on Genkai (2026-12-17)
- Known-error check (270 in-scope items): written string far from its DP heard window (cost > 1.0) in 31; in 18 of those the true fix matches that window (real different-sound errors such as 話哋->我哋, 個人性->冇人性), so the gate `d_old <= 1.0` of v74 removes some true fixes; a local re-search around the DP window moved only 3 windows. The window must come from somewhere other than DP against the 1-best phone string.
- **Qwen3-ForcedAligner-0.6B set up on Genkai** (`$DATA/aligner/`: venv python 3.12 with qwen-asr, torch 2.15.0+cu132 works on the c-batch H100; weights in `model/`; `setup_aligner.sh`, `prep_audio.py` + `prep_audio.sh` (final_v44 audio -> 16 kHz wav by seg_id), `align_known.py` + `align_known.sh`). Known-error clips: 222 distinct clips found of 291 items. Run: 291 items, 0 errors, 54 s on one H100 (job 7843632); output is character-level timestamps (268/291 clips all single-character units, the rest merge digits/Latin), unit text equals the clip text in 291/291, monotonic in 291/291. Output `tmp/ws_group_detect/v77_aligner/align_known.json`.
- Not yet done: run22 on the time slice of each span and the comparison with the DP window (fraction of true fixes whose sound matches the window).
- **Aligner slice test (2026-12-17, `tmp/ws_group_detect/v77_aligner/`: `slice_run22.py`, `eval_slice.py`).** Span time range from the aligner, audio slice (+0.5 s each side) recognised by the local run22 (:8090), sub-window of n syllables chosen by the written string. On the 270 known errors it is NOT better than the DP window: true fix matches the window (<= 0.5) 198 vs 201, candidate pool top-50 recall 125 vs 133; with +0.15 s padding it is worse (173 / 117). On the 103 live windows of the v73 P >= 0.9 band that were far from the heard sound (DP: written far in all 103): in the slice the written string becomes near (<= 1.0) for 18 (e.g. 係道->杜拜: slice `hai6 dou6` = the written 係道, so the proposal was bogus), the new string still matches the slice (<= 0.5) for 47 (DP 80), the window changes for 60. Many far cases do not change (夾縫->甲午, 至甚甚->至甚高, 狗賜人->九泉之: sound agrees in both windows), so for those alignment is not the cause. Use: as a consistency check, not a replacement.
- **Gate test on the 150 audited items (pre-registered `prereg_v77_gate.md`, post hoc, 2026-12-17):** keep a proposal only if the new string matches both the DP window and the aligner slice (<= 0.5) and the slice does not prefer the written string by more than 0.3. Kept 128: 102 judged B (80%) vs 114/150 (76%) overall; dropped 22: 12 judged B, 10 misses (11 "new far in slice", 9 "new far in DP", 2 "slice prefers written"). It removes 10 of the 36 misses but loses 12 of the 114 right fixes (練考->技巧, 唔喐->唔郁, 複核->覆核, 做成->造成, ...): an even trade, not worth a fresh audit. The audited misses are mostly not alignment problems; the aligner stays a diagnostic.

### 12.30 Sound scorer v3 (2026-12-17)
`tmp/ws_group_detect/v71_proposer_test/sound3.py`: the rime is compared as a sequence of segments (vowel, glide i/u, nasal, stop) by edit distance with phonetic-feature costs (vowel substitution weight 0.6, nasal~stop 0.35 for same place, nasal~glide 0.55, glide deletion 0.35, coda deletion 0.45); syllabic `m4`/`ng5` parsed as such; onsets and tone as in `sound2.py`. Pairs (distance, old `sound2` -> v3): lau4~lou5 0.35 -> 0.38, gaam1~gaau3 1.00 -> 0.65, hung4~hou4 1.04 -> 0.71, wai2~wiu2 0.50 -> 0.68, ng5~m4 2.4 -> 0.40, aa1~a1 0.15 -> 0.10. Effects: candidate pool recall of the true fix unchanged (top-1/10/50: 77/124/133 -> 77/124/132 of 270); written string "far" from its heard window (> 1.0): known errors 32 -> 28, live P >= 0.9 band 103 -> 83. Not wired into the v73 pipeline (v73/v74 used `sound2`); a future run would pick it up by setting `sound2.syld = sound3.syld`.

### 12.31 Can't-tell / keep sheet and ear-check page (2026-12-17)
`tmp/ws_group_detect/v78_cant_tell/`: 37 items from the v73 / v74 / v76 audits that the blind rater answered "can't tell" (26) or "keep" (11); `sheet.md` (text sheet), `key.json`, and an ear-check web page (`build_page.py`, `server.py`, run `python3 server.py 8816`, page `pub/`): per item the sentence with the written text marked, the proposal, heard Jyutping, Votee counts, an audio player for the span +-0.8 s (times from the Qwen3 forced aligner) and for the whole clip, buttons R (proposed is right) / K (keep) / ? (cannot tell). Answers append to `answers.jsonl` as they are clicked. Not yet answered.

### 12.32 伊利沙伯 spelling decision -> final_v45 delta built, NOT applied (2026-12-17)
Maintainer decision (2026-12-17): the Hong Kong form is 伊利沙伯 and must be consistent. final_v44 text had 伊莉沙伯 369, 伊莉莎伯 169, 伊麗莎伯 153, 伊麗沙伯 17, 伊利沙伯 155 (the Queen, the hospital, school, a hall, Tudor Elizabeth all appear). `tmp/ws_group_detect/v39_layer/build_v45_delta.py` -> `v45_name_delta.parquet` (md5 b5bcb7bdcdef7c4fab06a0181243e77c): **708 same-length replacements / 615 clips** (every `伊[莉利麗][沙莎]伯` -> 伊利沙伯; note `+name2`), the local rebuild of final_v44 reproduces the applied digest 02aa3064..., expected digest after v45 **63cde96ec8d6e0d3b9bac106dc958b0b**; `apply_v45.py` + `apply_v45_a.sh` (compile; not copied to Genkai, not submitted). Not touched: the 白 forms (伊麗莎白 81, 伊莉莎白 33, 伊莉沙白 21, 伊麗沙白 7, 伊利沙白 1) and 伊莉莎 / 伊麗莎 without 伯.
- Why the blind rater could not decide 漆鹹/漆咸 (v74 item #12): the Votee counts on the sheet come from a simplified-character index, so both options collapse to the same string (漆咸) and show identical counts (2480 / 0 / 1109). Check: 2 of the 150 audited items and 24 of the 5,085 window bests have this property (8 of the 815 in the v73 P >= 0.9 band); for those the sheet and the proposer's context score carry no evidence. The 4-character name 伊利沙伯 (S4) was never in the counts either, because the sheet shows the 2-character neighbours only.
- **Ear check done by the maintainer (2026-12-17), all 37 answered** (`tmp/ws_group_detect/v78_cant_tell/answers.jsonl`, scored copy `answers_scored.json`). Of the 37 items the blind rater did not accept: proposal right 10 (樣處->喺處, 埃菲->艾菲 x2, 沙號->稍後, 漆鹹->漆咸, 班令->頒令, 共共->公共, 從亮->叢亮, 謝漁->謝瑜, 楊代斯->楊代思), partly right 1 (案哋->我哋 inside 早我哋), keep the written text 5 (雷寶 is the robot's name, 下晝, 底想, 似水 in 陳兵似水, 巡市), cannot tell 5 (names), **proposal wrong while the span is a real error, with the real words typed by the maintainer: 16** (個囪->籮柚, 耍名->二十名, 家顛->次按危機 / 三十五加, 區釣->區要, 動話->孫東話, 蓮話->蔡若蓮話, 勝規->十四五規劃 ...). So my reading ("many of these look right") was too generous: only 10-11 of 37 were right.
- **True precision of the broad proposer** (rater B plus the maintainer's R): v73 59/75 = 0.787 (Wilson lower 0.700), v74 65/75 = 0.867 (0.789), pooled 124/150 = 0.827 (0.770). Still below the 0.90 bar, but about 7 points better than the rater scores. The 16 wrong-proposal items are real errors with known correct words: a small gold set of failures for the proposer (vocabulary and span extent: the right word is often longer or shifted).

### 12.33 Analysis of the ear check: where the proposer fails (2026-12-17)
Rater "can't tell" (26) vs the maintainer: proposal wrong 13, right 6, keep written 3, can't tell either 3, partly 1; rater "keep" (11): wrong 3, right 4, keep 2, can't tell 2. So about two thirds of the rater's "can't tell" were bad proposals (the maintainer's reading agrees with the rater's doubt), not rater weakness.
The 16 wrong proposals (the maintainer typed the real words) by failure type:
1. **One character wrong inside the window (8):** 耍名 (true 二十名: 耍->十), 家顛 (家->加), 勝規 (勝->四), 惡高 (惡->岳), 區釣 (釣->要), 騸雞 (騸->蒜), 案危 (案->按), 莉沙 (莉->利 in 伊利沙伯). The proposer replaces the whole 2-character window with another word, so it never proposes the one-character substitution; these characters are homophones or near-homophones of the true one (rank 2-60 among ~5,200 characters by sound).
2. **True error is next to the flagged span (3):** 龐 (after 啦嚇毀), 國 (before 蓮話; 蔡若蓮), 選 (before 動話; 孫東話): windows only cover the flagged characters.
3. **Different length or not recoverable (5):** 借購到 -> 即係較早, 冚棒 -> 冚棒冷 (missing character), 個囪 -> 籮柚, 腳事, 乒鈴嘭唥 (onomatopoeia).
Also: 5 "keep" cases where the proposer changed text that was valid (雷寶 a robot name, 似水 in the idiom 陳兵似水, 巡市, 下晝, 底想): no check that the written string is already a word or a fixed phrase. 5 cannot-tell cases are person names.
**Character-slot test** (8 single-character cases, `tmp/ws_group_detect/v78_cant_tell/char_test.py`): candidates = characters within sound distance 0.45 of the heard syllable, scored by the masked language model (ModernCantoneseBert) at that position: the true character is in the sound-near set for 5 of 8 (the heard syllable differs more for 耍/十, 惡/岳, 釣/要); among those the language model ranks it 1 (騸->蒜), 1 (莉->利), 2 (案->按), 7 (勝->四), 68 (家->加). So a character-slot candidate generator plus a context scorer is a viable direction, but the language model alone is not enough (top-1 in 2 of 8): it needs Clef-2 pairwise or counts on the top few, and a wider sound set for 1/3 of the cases.

### 12.34 Character-substitution + extended-window proposer test (v80, 2026-12-17)
`tmp/ws_group_detect/v80_char_proposer/` (`prereg_v80.md` before running; `gen_score.py`; Clef-2 stage run on Genkai because the pod portal was unreachable). Test set from the ear check: 12 wrong-proposal items with a one- or two-character true error, 9 items the maintainer judged right, 5 keep-written items. Generator: single-character substitutions at positions a-1..b-1 (variant `pre`) or a-1..b (`plus`; adds the character after the span, needed for 龐->謗) with characters whose reading is within sound distance 0.45 of the HEARD syllable (<= 100 per position), plus whole-word windows (2-4 characters, mined vocabulary + list) that contain the span. Stage A = masked-LM gain - 3 x sound distance; stage B = Clef-2 pairwise vs the written region (changed region +-1 character).
- **Generation:** the true fixed text is among the candidates for 17 of 21 (`plus`; 16 for `pre`), 14 of 21 inside the top 60 of stage A. About 200-440 candidates per item.
- **Selection is the bottleneck:** stage A puts the fix first for 2 of 21 (top 8: 6). With Clef-2 on the top 60: top-1 6/21, top-3 8/21 (`plus`); pre-registered top 8 only: top-1 5/21 (`plus`), 4/21 (`pre`). Per group (top-1): wrong-proposal items 3/12 (S17, S20, S32 found at rank 1; S21 at rank 4), right items 3/9 (S10, S29, S15 first; S14, S19 third). Clef-2 pairwise ranks easy cases badly (莉->利 rank 30, 惡->岳 34, 騸->蒜 34): many sound-near candidates pass it with high probability, so the order among them is noise.
- **Keep items:** no change reached Clef-2 p >= 0.9 (best 0.50 / 0.67 / 0.80 / 0.89 / 0.58), so false changes were not a problem here (5 items only).
- Compared with the old proposer on the same 12 wrong-proposal items (it proposed a wrong word for every one of them), the new generator finds 3-4. Not good enough to apply; next step identified: score candidates with evidence that discriminates among the many sound-near ones (Votee counts of the region with its neighbours, corpus counts), and/or a pairwise tournament among the candidates that pass Clef-2.

### 12.35 Votee context counts + head-to-head round (v81, 2026-12-17)
`tmp/ws_group_detect/v81_rerank/` (`prereg_v81.md` before running). Same 26 items / 60 candidates per item as v80. Round 1 = Clef-2 p + 0.5 x delta of mean log1p Votee counts (region alone, +2 left, +2 right, +-1; simplified index); keep top 10. Round 2 = Clef-2 pairwise between all pairs of the top 10 (both orders, 2,340 requests on Genkai), ranked by mean win probability.
- Gold (21 items) top-1 / top-3: Clef-2 alone (v80) 6 / 8; counts alone 2 / 3; round 1 (Clef-2 + counts) 3 / 8; **round 2 head-to-head 7 / 8** (wrong-proposal items 3/12, right items 4/9).
- Counts do not help: as a ranking signal they are weaker than Clef-2, and the blend lowers top-1 (6 -> 3) and loses a gold from the top 10 (10 -> 9 of 21). Head-to-head works as intended inside the pool: gold is in round 1's top 10 for 9 of 21 and wins first place in 7 of them.
- With a live gate (winner Clef-2 p >= 0.9 vs written and delta counts > 0): only 2 of 21 gold fixes pass, 8 other items would receive a wrong change; the 5 keep items stay unchanged. So the gate is not usable: the confidence of the winner does not separate right from wrong.
- Reading: after sound candidates are generated, the rest of the problem is the choice among near-homophones, which needs knowledge of the specific entities and phrases (蔡若蓮, 孫東, 次按危機); neither Clef-2 nor mined counts have it. 12 of the 21 error spans have no fix reachable in the top 10 even with all the machinery.

### 12.36 Evaluation plan for the next proposer test (2026-12-17, from an outside review; plan only, nothing run)
The v80/v81 numbers (generator 17/21, top-1 7/21) come from a development set of 21 items picked from known proposer failures and successes. They show failure modes, not reliability. Next test, to be pre-registered (md5) before any sampling:
1. **Frozen fresh set**, separate from the 21 and from the 150 audited items: detector-flagged clips plus a uniform random sample of clips, stratified by failure type; correct text and audio reviewed by the maintainer BEFORE the proposer is scored (uncertain gold = excluded and counted, not scored as a win or loss).
2. **Four outcomes recorded separately per item:** (a) error found and localized (incl. next to the flagged span, wrong alignment); (b) correct fix generated, and if not why (span length, vocabulary gap, name/phrase absent, sound cutoff, needs different heard transcription); (c) rank of the correct fix, whether the written text stayed in the pool, whether other candidates were indistinguishable by sound/context; (d) abstention on valid originals and uncertain cases (false proposals and "cannot tell" separate from missed fixes).
3. **Report** candidate recall, top-1, false-proposal rate, abstention rate, overall and by category.
4. **Automatic changes** need the existing bar on the exact final decision rule, fresh data, no tuning on the audit set: blind audit, Wilson lower bound >= 0.90, "cannot tell" = miss. Abstain rule: propose only when signals agree; ambiguous homophones and names go to human review.
5. A curated name/phrase list needs its own coverage and false-match evaluation before it counts as evidence. Interim use of the proposer: human-reviewed suggestions (ear-check page).

### 12.37 Homophone-pair gate test (v83, 2026-12-17)
`tmp/ws_group_detect/v83_homophone_gate/` (`prereg_v83.md`, md5 in `md5.txt`, written before computing). Items: the 150 audited items with corrected labels (ear-check answers replace the rater). Homophone pair = same length and summed sound distance <= 0.15 (identical or tone-only difference): 116 of 150, of which 103 right (89%). Gate (fixed in advance): proposed-region count >= written-region count AND max(+2 left, +2 right) context count of the proposed >= 3 x (written's + 1).
- Gate pass: 56 pairs, **54 right (96.4%, Wilson 90% lower bound 0.898)**; gate fail: 60 pairs, 49 right. So the gate lifts precision from 89% to 96% but keeps only 54 of the 103 right pairs (52%), and its lower bound (0.898) is just under the 0.90 bar.
- The two wrong passes are 動話->動畫 (true: 孫東話, a name) and 下晝->下週 (valid colloquial word, the more frequent word wins). The gate fails right pairs mostly because the written side's context count is 0 and the proposed side's is also 0 (names, rare words): 49 of 60 failures are right.
- Non-homophone items (34): the same gate passes 18, of which 12 are right (67%): the gate does not transfer to different-sound pairs.
- Caveat: the 150 items were drawn from proposals already filtered by v73/v74, and the audit set was used to design these checks (the gate itself was fixed before computing, but the population is not fresh). Next valid test: the v82 fresh set.

### 12.38 Fresh evaluation set v82 and the tone-shape measurement (2026-12-17)
- **Fresh frozen set** `tmp/ws_group_detect/v82_fresh_eval/` (`prereg_v82.md`, md5 `3903e1d751dec0234728593a0b4df491`): 150 clips of final_v44 outside every earlier test set, 75 detector-flagged (BiQwen2 pmax >= 0.5, three strata of 25 by pmax tertile, cuts 0.695 / 0.863) + 75 uniform random, seed 20270117, shuffled, arm in sealed `arm_key.json`. Review page `pub/` served by `server.py` on port 8817 (OK / ERR + typed correct text / cannot tell); audio extracted on Genkai (job 7849432). Answers in `answers.jsonl`. The maintainer has no time for all 150; so far only chat answers: F001 知乎 -> 至富 (`zi1 fu1`; 有錢/富有 context), F002 先活 -> 鮮活 (Votee 11,729 vs 187; 空運鮮活 209 vs 空運先活 0). Proposer NOT yet run on this set; its rule must be pre-registered separately first.
- **F001 shows the tone cost is wrong:** `sound3` gives every tone mismatch 0.1 (知乎 0.1 vs 至富 0.2 on heard `zi1 fu1`).
- **Recogniser tone confusions** (`v82_fresh_eval/tone_conf.py`, 4,000 random clips, 236,843 same-base syllables, text g2p tone vs heard tone): exact tone 93-97%; largest confusions 3>6 3.4%, 5>6 3.1%, 1>3 2.4%, 4>6 2.1%, 5>2 1.8%, 6>3 1.4%. Distance schemes vs the 30 off-diagonal confusion rates (Spearman): maintainer's shape classes (level 1/3/6, rising 2/5, falling 4; within 0.3 / across 1) rho -0.36 (p 0.053); Chao start/end pitch (55,25,33,21,23,22; Euclid) rho -0.56 (p 0.001). Conclusion: a pitch-distance tone cost fits better than a flat cost; tones are not "unreliable" (the prompt wording was too pessimistic). Not yet wired into the scorer or tested for pool recall.
- Text-side noise: the measurement includes real text errors and g2p errors, so true recogniser confusion is somewhat lower.
- **Final-particle mismatch rate** (`v82_fresh_eval/particle_rate.py`, 20,000 random clips from the v46 table, v37 text): 3,289 clips end in a particle and have the heard final syllable aligned to it; in **424 (12.9%)** the heard syllable is > 0.15 (sound3) from every reading of the written particle. By particle: 喎 35.6%, 咩 25%, 啊 21.7%, 嘛 15.1%, 呢 12.8%, 啦 10.5%, 嘅 10.3%, 喇 5.5%, 㗎 5.4%. Largest written>heard pairs: 呢>laa1 68, 嘅>gaa3 60, 啊>laa3 41, 啊>laa1 19, 嘅>aa3 18, 啦>aa3 13, 啦>ne1 9. This counts recogniser errors, trailing noise and spoken-form variation as well as real wrong particles (F005 喇>呀 is one); precision of the 12.9% as a text-error rate is NOT measured (needs an ear check of a sample of the mismatches).

### 12.39 Manual check of 11 fresh clips: what kinds of errors the proposer cannot fix today (2026-12-17; maintainer stopped the manual check)
Of the 150 v82 clips the maintainer read the first 16 in order (no time for more; answers in `v82_fresh_eval/answers.jsonl`; 10 clips typed in chat: F001, F002, F005, F008, F009, F010, F011, F014, F016; the others were fine or not reached). Findings per clip; "judge" = Clef decision model on meaning only (`clef_sense.py`):
- **F001** 知乎->至富 (heard `zi1 fu1`): tone mismatch; flat tone cost makes 知乎 win; context (有錢) supports 至富; judge 0.78 right.
- **F002** 先活->鮮活: identical sound; counts decide (Votee 11,729 vs 187; 空運鮮活 209 vs 0); judge 0.95 right. Fixable today.
- **F005** 喇。->呀。 (heard `aa1`): final particle; sound decides; judge ignores sound and prefers written 喇 (0.96). Particle lane missing; 12.9% of particle-final clips disagree with the heard syllable (not precision-checked).
- **F008** 私組->C組: spoken letter written as a Han homophone; the proposer only allows Han candidates, so it can never output a letter.
- **F009** 唔主福特->吾主福特: counts useless (吾主福特 has 0 documents everywhere, 唔主 inflated by 唔主張/唔主動); masked LM cannot tell (-37.0 vs -38.7) but the judge can (0.75-0.78). Wikipedia (`.51:~/projects/gaakzi-workbench/workbench/wiki`, zh 64k + yue 27k titles, article text) does not contain the phrase either.
- **F010** 以莉莎: written 以 matches the heard `ji5` exactly and is the standard Elisha spelling (以利沙); rest of the name cannot be told: abstain.
- **F011** three homophone errors in one clip: 放英->放鷹 (judge 0.91), 太空遊->太空油 (judge 0.02: niche slang, judge picks the wrong common phrase), 引軍->癮君 (0.55-0.65, weak; heard `jan4`, tone 4 for 5).
- **F014** 梁正拖->梁正滔: reporter name; dataset itself has 梁正滔 2,499 clips vs 1; Votee 0 for both; heard `tou1` (滔 exact, 拖 `to1`).
- **F016** 體品->啟稟: systematic ASR error: 體品陛下 in 81 clips vs 啟稟陛下 in 10 (210 clips with 體品); judge 0.97 right; place names 禪州 / 偉城縣 unverified.
**Conclusions (maintainer's, accepted):** most errors seen are knowledge errors (niche slang, novel/drama names, spelling choices of translated names) or fall outside the current design (particles, letters, repeated recogniser errors); the proposer cannot fix them now. Reachable with changes already identified: (1) meaning-only judge for content words after sound candidates; (2) particle lane by heard final syllable; (3) letter candidates; (4) dataset-internal counts for names (reporters); (5) repeated-error lane (a string frequent next to a rarer same-sound string, e.g. 體品陛下); (6) pitch-distance tone cost (Chao) instead of flat 0.1. None of these is built or tested on a fresh set; rates remain unmeasured (11 clips).

### 12.40 Repeated-error audit: 體品 -> 啟稟 (v84, 2026-12-17): PASS
`tmp/ws_group_detect/v84_tipin/` (`prereg_v84.md` + erratum, md5s in `prereg_md5.txt`). Population: 210 clips containing 體品 in final_v44 (1 skipped: two occurrences). Rule: meaning-only Clef judge (clef.argmax.tech) p(啟稟) >= 0.9 in both option orders AND heard-sound guard <= 0.6, Han-only, once per clip. Judge: 174 of 209 at p >= 0.9; the guard as first written (reading `kai2` only) passed 68 and failed 106 because 79 heard windows are `hai2 ban2` (啟 is commonly read `hai2`): erratum 1 (made after judging, before sampling, rating or key) accepts `kai2`/`hai2` -> **148 changes** (68 `tai2 ban2`, 79 `hai2 ban2`, 1 `hei2 ban2`); 29 clips have no heard string and 29 judged-below-threshold clips are not changed. Following words: 陛下 68, 大 9, 太 8, 父 7, 皇 6, 殿 4, 晉 4, 黑 3, 萬 3, 經 3.
Audit (all 148 changes + 20 reversed decoys from clips whose text has 啟稟, seed 84; blind Opus text-only rater, sheet = sentence + heard Jyutping, no counts, key chmod 000): **decoys 20/20 answered A (rater valid); real changes 148/148 B, Wilson 90% lower bound 0.982** (bar 0.90): PASS. My re-read of a random 30 changes: all read as 啟稟 + an address to a ruler/title; the rater finished the 168 items in 7.5 s, so its answers are a claim; the decoy result is what supports validity.
Not applied, not built into a layer. Outside the rule: the 29 no-heard clips and the 29 judged-low clips (e.g. 整體品牌), 63 clips of 體品 not followed by a court word were left alone.

### 12.41 Proposer scored once on the frozen fresh set (v85, 2026-12-17)
`tmp/ws_group_detect/v82_fresh_eval/prop/` (`prereg_v85.md` + erratum 1, md5s in `../prereg_md5.txt`), scoring `score_v85.py`, results `score_v85.json`. Gold: maintainer's typed answers (10 errors on 8 clips; F010 excluded as cannot-tell; his clips' extra reader items such as 禪州 counted disputed) + errors listed identically by BOTH blind Opus readers (45 errors); 29-30 clips with one-reader-only or conflicting items are DISPUTED; 87 clips neither reader flagged. Rater-labelled except the maintainer's clips. Rule frozen before running: Lane A (BiQwen2 spans p >= 0.5, v80 `plus` candidates, stage A top 8, meaning-only Clef judge in both orders, propose at >= 0.9 and sound guard <= 0.6), Lane B particle (0 proposals: the F005 particle 呀 and 啊 tie at the same distance, so it abstains by rule), Lane C 體品 (F016).
**Result (55 gold errors in 46 clips):** localized by a Lane A span 37 (67%); correct fix in the kept top 8 candidates 9 (16%); judge's top-1 = gold 6 (11%); **proposed and correct 4 (7%)**: 體品->啟稟 (F016, lane C), 流民外交->流氓外交, 弱兒罪->虐兒罪, 前排代表->持牌代表. By arm (gold errors / proposed-correct): D1 8/1, D2 16/1, D3 15/1, R 16/1. By type: WORD 41/4, NAME 11/0, PARTICLE 1/0, LETTER 1/0, MISSING-EXTRA 1/0; maintainer's 10 errors: 1 (lane C). Abstained on 132 of 150 clips (9 have no heard string). 
**Proposals: 20** (19 Lane A + 1 Lane C): 4 correct, 5 wrong fix on a gold error, 7 wrong where the readers found no error, 4 on disputed items; precision on scored proposals 4/16 (Wilson 90% lower bound 0.12); false-proposal count 12 of 20.
**My own reading of the 7 'wrong, no gold error' proposals (NOT gold):** F136 啲加載徵->啲膠袋徵 and F134 及同亮計->及棟樑計 and F149 以載益->以助益 read as plausible real fixes the readers missed; F004 敍->敘 is a variant character (harmless, not an error); F102 度共江化->度杠杆化 uses simplified 杠杆; F097 and F081 unclear. Even counting the plausible three, precision would be about 7/16 (44%), far below the 0.90 bar.
**Conclusions:** (1) the full proposer is NOT usable as an automatic fixer on fresh clips; (2) the audited lanes are narrow (體品: 1 of 10 maintainer errors); (3) the bottleneck is candidate coverage first (16% of gold in the kept top 8; 33% not even localized by a flagged span), then selection (6 of 9 generated were ranked first by the judge, but the wrong-fix proposals show the judge at p >= 0.9 is still often wrong). (4) Speed note: the generator ran on the AISS pod (H800 slice, 101 spans in 225 s; top-8 lists identical to the CPU run in 88 of 89 overlapping spans, max score difference 0.0004) instead of 85 s per span on CPU; a Genkai copy of the bundle was deleted.

### 12.42 Repeated-error scan and audit (v86 + v87, 2026-12-17): PASS, not applied
`tmp/ws_group_detect/v86_repeat_scan/` (`prereg_v86.md`, `prereg_v87.md`, md5s in `prereg_md5.txt`). **Scan (v86):** all 2-4 character Han n-grams of final_v44 (3- and 4-grams only if both shorter parts have >= 15 clips): 3,368 suspects with >= 15 clips and BiQwen2 flag rate >= 0.5 (many are parts of the same string; 2,464 after merging); a same-length same-sound alternative Y (sound3 <= 0.15, g2p reading of X, top 3 by dataset count) exists for 1,501 of them: 2,619 (X, Y) pairs. Screen: Clef meaning-only judge on one sampled occurrence (both orders): 362 pairs >= 0.9; full test on 3 occurrences: **197 rule candidates** (all >= 0.9). Known positive found again: 體品 family (品陛下>稟陛下, 啟品>啟禀). **Per-occurrence judging (v87):** every occurrence of the 197 X strings (6,063 unique edits; 394 clips with two different fixes and 592 multi-edit clips skipped): 4,230 occurrences judged, 3,499 at p >= 0.9 in both orders, heard-sound guard <= 0.6 (51 fail, 191 have no heard string): **3,304 changes in 157 rules** (largest: 目嘅係礦>目嘅係鄺 151, 近住進發>近住駿發 119, 宗新官>宗新冠 98, 挑人>挑釁 95, 萬英磅>萬英鎊 74, 老窩>老撾 72, 首羅各地>搜羅各地 65).
**Audit** (random 150 of the 3,304, seed 87, covering 88 of the 157 rules, + 20 reversed decoys from clips that naturally contain a Y string; blind Opus text-only rater; key locked): **decoys 20/20 A (rater valid); real 149/150 B (1 'u': 礦贊欣同>鄺贊恩同), Wilson 90% lower bound 0.971**; no rule with 2+ sampled misses. My re-read of 30 random changes from the whole pool (not only the audited sample): all 30 read as right (e.g. 長程由>詳情由, 先卑>鮮卑, 儲局意識>儲局議息, 老網>魯莽). Caveats: 69 of the 157 rules were not in the sample (covered statistically only); the rater finished 170 items in 23 s, so its answers are a claim, supported by the decoy result; the pool may contain real names in X that the judge and rater cannot verify (e.g. 蕭澤頤-type names were suspects but none passed as rule candidates in the top list; not checked exhaustively).
Not applied. Needs the maintainer's go to build `final_v46` (base question from 12.40 still open; the 148 體品 edits of v84 overlap this pool in the 啟品/品陛下 rules and must be merged without double edits).

### 12.43 Exploratory spoken-letter lane on v82 (post-hoc, not an independent evaluation)
The v85 proposer forbade non-Han candidates, which made the known F008 `私組 -> C組` error unreachable. I added an experimental A-H group-letter lane in `tmp/ws_group_detect/v88_letter_lane/run.py`: require a detector span on the Han character before `組`, align that character to heard Jyutping, require a match within sound3 distance 0.15 to a Cantonese letter name, then require the meaning-only Clef judge to assign the Latin-letter candidate p >= 0.9 in both option orders. This scans every frozen v82 item; it emits one candidate: `F008 私組 -> C組`, aligned `si1`, judge p = 0.904 in both orders. It touches **0 of the 87 reader-clean clips** and fixes the maintainer-confirmed F008 error.

Retrospectively adding this single proposal to v85 changes generated gold fixes 9/55 -> 10/55 (16% -> 18%), proposed-correct 4/55 -> 5/55 (7% -> 9%), and scorable proposal precision 4/16 -> 5/17 (25% -> 29%; Wilson 90% lower bound 0.151). This is one recovered known error, not evidence that the lane is reliable: the lane was designed after seeing F008, and the same 150 clips were already examined. Keep it in review-only status until a frozen evaluation on new clips measures both coverage and false proposals. No dataset edits were built or applied.

### 12.44 Coverage work, round 1: where the 55 known errors are lost, and sound-first ranking (v89, 2026-12-18, DEV ONLY)
`tmp/ws_group_detect/v89_coverage/` (`funnel.py`, `gen_a_full.py` = pod generator keeping all ~400 scored candidates per span, `rank_sweep.py` by Codex, `judge_new.py`). The v82 clips were already inspected, so everything here is development diagnosis, NOT validation; names are reported separately (not resolvable without reading the name).
**Funnel** (49 testable errors with heard string and equal-length fix): inside a flagged span 36; right fix in the candidate pool from the detected spans 27 (22 non-name); with the span known exactly 39; wider sound limit (0.8, 400 per position) adds only 1; in the old stage-A top 8 only 9. Pool misses: tone cost 0.5 on 體品->啟稟 (above the 0.45 limit), 4-character windows missing from the vocabulary (晴霜眼壁->呈雙眼壁, 位置嘢格->餵飼野鴿), char freq < 5 (私->C, 焰->焱), pool.P top-20 cut (知乎->至富).
**Ranking** (full pool, 22 non-name errors with the fix in the pool, rank of the fix; weight = penalty on sound distance in `gain - weight*d`): weight 3 (the v85 rule) top-8 9 / top-1 4; weight 8: 13 / 8; weight 40: 17 / 12; **sound distance first, BERT gain only as tie-break: top-1 10, top-3 14, top-8 17, top-16 19 of 22** (gain only: top-8 8). 19 of the 22 fixes have sound distance 0.0 and the median span has 85 candidates within 0.1, so BERT gain is a tie-breaker among homophones. Names: 1 of 5 in top 8, no improvement.
**Judge on the new top 16** (same frozen decision rule: p >= 0.9 both orders, sound guard <= 0.6, Han only): gold fix in the judged top 16 for 21; judge's top-1 is the gold fix for 15; proposals 19, correct 7 (v85: 4 of 20); gold errors fixed 7 of 53 (non-name 7 of 43; v85: 4). The 12 wrong proposals include variant characters (敍->敘), one-character-off fixes inside a longer error (各勇強->各用強, 體品陛->體禀陛, 器體->器梯) and fixes on text the readers called clean. Reading: ranking is largely repaired (15 of 21 top-1); what remains is (a) 8 correct top-1 choices that do not clear 0.9 or the guard, (b) false proposals that need an abstain rule, (c) localization (13 of 49 errors outside any flagged span) and window vocabulary.

### 12.45 Abstention-rule probes on v89 (same development set; not validation)
`tmp/ws_group_detect/v89_coverage/abstain_analysis.py` checks the suggested judge margin and localization gates on the same 101 spans / 19 baseline proposals. The 15 top-ranked gold choices and 7 accepted correct proposals leave 8 correct choices unproposed. A judge-probability margin is a weak separator: keeping only baseline proposals with margin >= 0.15 leaves **5/10 correct** (90% Wilson lower bound 0.269); margin >= 0.20 leaves 4/6. It drops correct changes as well as wrong ones, so it is not a justified automatic threshold.

Requiring every changed position to fall inside its flagged span leaves **7/15 correct** (lower bound 0.277), removing four non-correct baseline proposals and none of the seven correct ones on this set. This is promising as a conservative review filter, but remains far below the 0.90 bar. The Han-only check also needs narrowing: it currently applies to the judge's marked region (which includes an unchanged character on either side), and therefore rejects correct choices such as `，跌序 -> ，秩序` because of the punctuation in the context. Testing Han-ness on changed characters, then requiring all changed positions inside the flagged span, gives **8/19 correct** (11 non-correct), a one-item gain over the original rule; still not safe to apply. One false proposal, `敍 -> 敘`, is a harmless variant; a general variant-only gate was not tested because the available normalizer does not identify this pair reliably. No threshold or gate is selected from this analysis; all results are post-hoc on v82 and need a fresh set.

### 12.46 Coverage work, round 2: localization and vocabulary (v89, 2026-12-18, DEV ONLY)
`tmp/ws_group_detect/v89_coverage/` (`loc_vocab.py`, `loc_bq.py`, `vocab2.py`, `why_miss.py`); same 49 testable known errors, so diagnosis only.
**Localization by sound mismatch does not work:** spans from written syllables that disagree with the heard syllable (DP alignment, per-syllable sound3 distance) localize 15 of 49 at threshold 0.3 (2.2 spans per clip), 11 at 0.45; union with BiQwen2 spans adds 4 (40 vs 36) at a high span cost. Reason: ASR errors are overwhelmingly homophones (19 of 22 gold fixes have distance 0.0), so the written text sounds like what was said. **Lower BiQwen2 threshold works:** localized 36 (thr 0.5, max 2 spans, 0.74 spans per clip) -> 41 (thr 0.1, max 2) -> **42 (thr 0.1, max 4; 1.0 spans and 1.9 flagged characters per clip)** -> 43-44 (thr 0.05, 1.2 spans, 2.4 flagged characters). The cost is about 35% more spans to judge, plus a likely rise in false proposals on clean clips (not yet measured).
**Pool recall** with the new spans (0.1, 4): fix in pool 31 of 49 (non-name 24 of 39) vs 27 (22 of 39) with the old spans. **No vocabulary variant helped:** pool top-20 -> 100, sound limit 0.45 -> 0.6, characters with count >= 1 instead of >= 5: 0 additional. The word pool supports 2-4 character windows only.
**Why the remaining 18 are still missing** (new spans, widest settings): 7 not localized (oracle span would find the fix: 喇->呀, 遊->油, 你都接近->嚟到接近, 家行->加行, 西河->熙河, 身下->身後, 港區上個星期); **8 whose fix word is not in the vocabulary** (知乎->至富, 體品->啟稟, 劉焰->劉焱, 寶立行->寶勒巷, 晴霜眼壁->呈雙眼壁, 位置嘢格->餵飼野鴿, 家行->加行, 西河->熙河: names, rare words and 4-character idioms); 4 in vocabulary and localized but missed by the window/sound geometry (引軍->癮君, 態達->睇法, 跌至到->直至到, 港區嘅情況->港股嘅情況, where 區 -> 股 is not a homophone, distance 0.79).
**Reading:** adopt BiQwen2 spans at threshold 0.1 with up to 4 spans per clip as the next development setting (+4 to +5 localized, +4 in pool). The vocabulary gap is the next real ceiling (8 of 18) and cannot be closed by loosening limits; it needs candidates that are not vocabulary words (a character-product pool within the sound limit, ranked by a word/character n-gram prior from the dataset text), at the price of many more candidates. The pool is built in §12.47; reduced end-to-end results are in §12.48.

### 12.47 Character-combination pool built (v89, 2026-12-18, DEV ONLY; full-pool ranking not tested)
`tmp/ws_group_detect/v89_coverage/` (`build_vocab_big.py`, `pool_big.py`, `big_test.py`, `big_pool_res.json`, `gen_a_big.py` for the pod). Instead of the mined word list (count >= 3 and PMI >= 4, 1.86M strings), the pool uses **every 2-4 character Han string that occurs at least twice in final_v44 text** (11.07M strings: 0.93M 2-grams, 3.99M 3-grams, 6.15M 4-grams, no cohesion filter), searched by sound (sum of per-syllable sound3 distance, ties by count), top 100 per window; BiQwen2 spans at threshold 0.1, up to 4 per clip (155 spans on 101 clips).
**Pool recall on the 49 testable known errors: 34 (non-name 27 of 39)**, against 31 (24) with the word list and the same spans, 27 (22) with the v85 setup. Gained words (previously absent from the list): 至富 (8 occurrences in the dataset), 啟稟 (41), 縣份 (8) and similar low-count real words. **Cost: about 1,230 candidates per clip (3x)**. Still missing (15): 7 not localized, names with count 0 (劉焱, 寶勒巷, 熙河), 港區->港股 (not a homophone), 餵飼野鴿 (count 1), 身下->身後, 態達->睇法, 跌至到->直至到 (windows). Names with zero occurrences in the dataset cannot be reached by any dataset-derived pool.
The exact end-to-end test (BERT tie-break + judge on the full big pool) still needs the pod; the AISS pod's notebook proxy timed out (push and exec both) at the time of writing, so `gen_a_big.py` (2 shards, ~15 min expected) was not started. A reduced CPU run of the capped pool is recorded separately in §12.48. Danger to check in the full run: low-count n-grams (2 occurrences) are often ASR typos themselves, so the sound-first rank may place garbage strings at distance 0; the count prior or a minimum count for 3-4-grams may be needed.

### 12.48 Reduced CPU end-to-end test of the character-combination pool (v89, 2026-12-18, DEV ONLY)
`tmp/ws_group_detect/v89_coverage/` (`gen_cpu_big.py`, `judge_cpu_big.py`, `score_cpu_big.py`). CPU generation took about an hour over the 145 of 155 spans with heard strings; it capped candidates more tightly than the full pool (distance <= 0.15, up to 60 single-character candidates per position and 120 window candidates). Judge = sound distance first, BERT gain tie-break, top 16, both option orders. The same v82 clips were already inspected, so this is diagnosis, not validation.

Of 49 testable equal-length gold errors (39 non-name), the reduced pool contains the correct fix for **30/49, including 24/39 non-name**. It puts the fix in the judged top 16 for 25/49 (22/39 non-name); the judge selects the gold fix first in 18/49 (18/39 non-name). This is lower than the uncapped pool probe's 34/49 (27/39 non-name), consistent with the CPU caps dropping some candidates.

Using p >= 0.9 in both orders, sound guard <= 0.6, Han-only on changed characters, and requiring every changed position inside the flagged span: **31 proposals, 11 correct, 6 wrong on reader-clean clips, 7 wrong on known gold errors, 6 disputed, and 1 on unlabelled text**. One of the 7 wrong-on-gold proposals is a name correction, which is out of scope; excluding it and the 6 disputed items leaves 11/24 correct. The six clean-clip proposals are the false-proposal cost in this wider-span run; a separate ablation is needed to attribute them specifically to the lower threshold, larger pool, or span cap. No dataset edits were made. Next full test needs to compare the n-gram count prior/minimum-count gates, because common strings can still be wrong and unseen/rare strings can be legitimate fixes.

An exploratory count check queried the corrected detector-span string in the n-gram table. It could score only 10 of the 31 proposals because many spans include punctuation or are not 2-4 characters, and the detector span is not necessarily the source n-gram. A >=5 count gate would keep 7 (4 correct, 2 disputed, 1 wrong on a gold error), but this partial proxy is not sufficient to choose a gate. The next generator should preserve the actual source n-gram and its count with each candidate.

### 12.49 Count gate on the actual changed n-gram (v89, 2026-12-18, DEV ONLY)
`tmp/ws_group_detect/v89_coverage/count_gate.py` closes the gap named in §12.48: for each of the 31 proposals it takes the largest 2-4 character n-gram of the CANDIDATE text that covers all changed positions and looks up its count in the 11M-entry table (`vocab_big.json`, count >= 2 strings only, so 0 = fewer than 2 occurrences), and the same for the written text. Classes are those of §12.48.
| rule | kept | correct | wrong, reader-clean | wrong on gold error | disputed |
|---|---|---|---|---|---|
| none | 31 | 11 | 6 | 7 | 6 (+1 unlabelled) |
| new count >= 1 | 24 | 10 | 4 | 4 | 5 |
| new count >= 5 | 18 | 10 | 1 | 4 | 3 |
| new >= 1x old count | 14 | 8 | 1 | 2 | 3 |
| new >= 5x old count | 8 | 6 | 0 | 1 | 1 |
New count >= 5 keeps 10 of the 11 correct (loses F143 色中餓鬼, count 0) and removes 5 of 6 clean-clip false proposals and 3 of 7 wrong-on-gold ones: 10 of 15 scored proposals correct (disputed excluded; vs 11/24). The ratio rules are cleaner but keep few. The count rule did not remove the wrong-on-gold proposals that are partly right (一 character off: 體禀陛, 各用強, 係成雙眼, 器梯嗰 have counts 23-107). This is chosen on the set it is evaluated on (31 proposals, 11 correct), so it is a development finding; any threshold must be frozen and tested on new clips. Nothing applied.

### 12.50 Frozen proposer scored once on a second fresh set (v90, 2026-12-18)
`tmp/ws_group_detect/v90_fresh2/` (`prereg_v90.md` + `prereg_md5.txt`: pipeline scripts, vocabulary table, sampler, scorer and the proposals file hashed before/at scoring; rule not changed after seeing results). 150 new clips (excluded every seg_id used so far; arms D1-D3 + R as v82). Gold: two blind Opus readers, text + heard Jyutping, no proposals shown; gold error = same (span, correction) from both (42 errors in 37 clips, 19 of them NAME); 39 disputed items on 26 clips; 92 clips clean (neither reader flagged). Rater-labelled, not audio-checked.
**Per gold error** (all 42 / non-name 23): localized by a span 39 / 22; correct fix in the candidate pool 22 / 17; in the judged top 16 14 / 13; judge's first choice 7 / 7; **proposed and correct 5 / 5** (WORD 5 of 23; NAME 0 of 19; by arm D1 0/6, D2 2/15, D3 2/10, R 1/11). Of the 23 non-name errors: localization 96%, pool 74%, top 16 57%, judge top-1 30%, proposed-correct 22%.
**Proposals: 18** (181 spans judged; abstentions: p < 0.9 150, outside the flagged span 5, count < 5 8): 5 correct, 2 wrong on a gold error, 6 on clean clips, 1 on unlabelled text, 4 disputed. **Precision on scored proposals 5/14 = 0.36, Wilson 90% lower bound 0.19; 6 of 92 clean clips (6.5%) touched.** Far below the 0.90 bar.
**My reading of the 6 clean-clip proposals (NOT gold):** 用槍把手->把守, 會否回報->彙報, 以能飾演->已能飾演 and 四水->泗水 read as plausible real errors the readers missed; 分圖->分途 and 晚黑->萬客 look wrong. The four disputed proposals read as wrong (隨先->隨鮮, 照見問皆空->聞皆空, 以意名->以易名, 金將->今仗); the two wrong-on-gold proposals partly hit the error (做接導師->節度師). Counting the four plausible ones as right would give about 9/14, still below the bar, and they remain unverified.
**Comparison with the development numbers** (v89: 11 of 24 scored proposals correct, 6 of 87 clean clips): the frozen rule reproduces roughly the same precision on new clips (36% vs 46%) and the same false-proposal rate on clean clips (6.5% vs 7%), but recovers fewer errors per clip because this set has 19 NAME errors (0 reachable). Non-name recall is 5 of 23 (22%) against 11 of 39 (28%) in development. Conclusion: the pipeline generalizes as a review aid (about one in three proposals right, more if the readers missed real errors), NOT as an automatic fixer. The largest losses are now judge selection (13 of 23 non-name fixes reach the top 16, only 7 are chosen first) and the p >= 0.9 abstention (150 of 181 spans), then the pool (6 non-name misses).

### 12.51 Maintainer audio check of 36 v90 clips (2026-12-18)
`tmp/ws_group_detect/v90_fresh2/` (`review36.json`, `review36_answers.jsonl`, page `pub36`, server `server36.py` with HTTP range support for seeking). The maintainer listened to 36 clips: all 18 clips where the frozen rule proposes, 9 clips with a suggestion that had judge p >= 0.5 but did not pass the rule, and 9 clips with no suggestion (random from the clips without one). He answered every clip (16 suggestion, 12 'text is right', 6 typed correction, 2 cannot tell). Evaluation of the 18 rule proposals by his final text:
**8 of 17 decided are exactly right (cannot tell: 1, excluded); Wilson 90% lower bound 0.29.** Two more proposals changed the right characters but his final text differs elsewhere (節度->節度使, 泗->泗水凌雲), giving at most 10 of 17 under a lenient reading. Wrong: 先->鮮 (he wrote 朝鮮), 問->聞 (real error is 蘊 in 五蘊皆空), 重 (he wrote 松島), 圖->途 (he picked another suggestion), 手->守 (he says 把手 is right), 回報->彙報 (he wrote 滙報, a variant of the same fix), and 晚黑 (cannot tell). The reader labels of §12.50 had scored 5 of 14; the audio check gives 8 of 17 for the same proposals, because the readers had missed real errors on 4 of the 6 clean-clip proposals (以->已, 泗水, a 彙/滙報 error, a 圖 error) and the dispute set contained 2 correct proposals (意->易, 金將->今仗). Readers on the other 18 clips: of 4 gold clips the maintainer agreed with the readers' suggestion on 3 and typed his own fix on 1; 2 disputed clips: he accepted the suggestion on both; of 9 clips with no suggestion and no reader error, he found 1 error (a final particle 噉呀) that the readers missed, 8 text right (reader-clean error rate in that stratum about 1 in 9).
**Reading:** with audio, precision of the frozen rule is about 47% strict (lower bound 0.29), up from the 36% measured with reader labels, and still far below 0.90. Roughly one proposal in two is right, one in four fixes the right place with a different or longer fix, and one in four is wrong; the rule is a useful review aid, not an automatic fixer. Audio labels also show reader labels undercount real errors (about 1 in 9 clean-looking clips).

### 12.52 Robustness step 1: BiQwen2 re-score of the edited sentence, run on winrex2 GPU 2 (DEV ONLY, 2026-12-18)
**Setup:** winrex2 (`ssh -J joseph@218.189.189.246:20000 joseph@192.168.31.30`) GPU 2 was free (4 MiB of 20 GB); the box's Python has no torch, so BiQwen2 runs in the `vllm/vllm-openai:v0.25.1` image (torch 2.11, transformers 5.13) with `--gpus device=2`, the existing `~/projects/bq_rescore_v39/{score_v37_full.py,train_biqwen_typo.py,ckpt_v2_final.tar,pylib}` and the base model `hon9kon9ize/Qwen3-4B-CV-KD` downloaded to `~/models/hf` (7.6 GB, winrex2 can reach Hugging Face). 349 texts in 5 s (71/s, peak 8.8 GB). Output of this run: `tmp/ws_group_detect/v89_coverage/bq_out.tsv.gz`. Parity with the stored full-run scores is only approximate (mean max-abs difference 0.08 per clip, worst 0.97; bf16 and batch effects), so thresholds from the stored run and this run are not interchangeable; use one for both original and edited text.
**Gate tested:** after the proposed edit, the highest BiQwen2 p over the changed characters (+-1) in the EDITED text must be < 0.5 (the edit must resolve the detection).
- v89 development proposals (31, reader labels): none 11 correct / 6 wrong-clean / 7 wrong-gold / 6 disputed; with the gate: **11 correct, 4, 3, 6 disputed, 1 unlabelled** (all correct ones kept; 2 of 6 clean-clip and 4 of 7 wrong-on-gold removed): 11/18 scored = 61% vs 11/24.
- v90 audio-checked (17 decided): gate removes the partial fix 接導->節度 (p_new 0.84) and the wrong 隨先->隨鮮 (0.98) but also the right 意->易 (0.69): 7/14 = 50% vs 8/17 = 47%.
A requirement that the ORIGINAL region be flagged (p_old >= 0.5) loses correct fixes (two of 8 on v90, two of 11 on v89) and is not used. The remaining wrong proposals on v90 (問->聞, 四->泗 partly, 圖->途, 手->守, 回->彙, 晚黑->萬客) are not flagged after the edit, so a detector re-score cannot catch them: the judge replaced a plausible region with another plausible one. The gate is a small, consistent improvement (precision about +4 to +15 points), not a fix; threshold 0.5 was chosen before looking at these numbers but the gate itself was chosen with these data in view, so it needs a fresh test.

### 12.53 Robustness steps 2 and 3: second judge, variant-safe edits, candidate list (v89, DEV ONLY, 2026-12-18)
**Second judge** (`tmp/ws_group_detect/v89_coverage/judge2.py`, `judge2_out.json`): Qwen3.8-27B via `llm.argmax.tech` (no thinking, one-token answer with logprobs, both option orders). Given the transcript with the region marked, the whole-clip heard Jyutping, the written region and the replacement, it chooses KEEP or REPLACE; instructions say to replace only if the written form is clearly wrong and the replacement clearly intended, and to keep names and niche terms. Probability of REPLACE averaged over both orders. It leans to REPLACE (all 49 proposals >= 0.5), so only a high threshold separates: at p >= 0.7 it keeps 8 of 8 correct on v90 (audio) and 8 of 11 on v89, and removes 3 of 9 wrong on v90 and 4 of 14 on v89.
**Combined with the BiQwen2 re-score gate of §12.52** (edited region p < 0.5 and second judge >= 0.7): precision of kept proposals (disputed excluded) **v90 audio-checked 7 right / 4 wrong = 64% (from 47%); v89 reader-labelled 8 / 4 = 67% (from 44%)**, keeping 7 of 8 and 8 of 11 correct. Each gate alone gives 50-58%. The 0.7 threshold was set after seeing these numbers (0.6 gives 54%/61%), the sets are the same 49 proposals, and there are only 11-17 kept proposals per set: development evidence of direction, not a reliability estimate; still far below 0.90.
**Why one case was lost (接導師->節度使):** 節度使 was in the pool (gain 10.4, sound distance 0.1 from one tone) but ranked 49th in sound-first order, so it never reached the judge; the judge chose 節度師 (gain 5.6) at p 0.98, a partial fix. It is a ranking problem, not a missing second pass. Adding the 4 best candidates by masked-LM gain among those within sound distance 0.1 to the top 16 by sound covers the fix for 20 of 22 non-name pool-hits instead of 19 (mean list 17.6 instead of 16); top 8 by gain gives the same 20.
**Variants:** 彙報 (the proposal) occurs 7 times in the dataset, 匯報 5,827, 滙報 0, while the maintainer typed 滙報; 敍利亞 1,027 vs 敘利亞 638. Plan: abstain when old and new have the same simplified form (OpenCC t2s), and when a fix is accepted, replace the changed characters by the variant of their t2s class that gives the largest covering n-gram count in the dataset (here 匯報). Not yet applied to a run; it concerns 敍/敘-type proposals (harmless but counted as wrong, 1 of 31 on v89, 0 on v90) and 彙/滙/匯.
**Status:** nothing applied; the dataset is untouched; no `final_v46`. The next test of this improved pipeline has to be a new frozen run on clips used for none of these developments.

### 12.54 BiQwen2 as the candidate ranker, end to end (v89 + v90 labelled sets, DEV ONLY, 2026-12-18)
`tmp/ws_group_detect/v89_coverage/` (`bq_rank_judge.py`, `eval_bq_pipeline.py`, `judge2b.py`; BiQwen2 scores of 32,051 candidate sentences from winrex2 GPU 2, `bq_out3.tsv.gz`).
**Ranking test** (22 non-name known errors whose fix is in the pool; candidate list = all within sound distance 0.15, up to 250; rank of the fix): sound then masked-LM gain top-1/3/8/16 = 10/14/17/19; **BiQwen2 re-score of the edited region (lowest p first, masked-LM gain as tie-break) = 19/21/21/21 (MRR 0.91); BiQwen2 then sound 20/21/21/21 (MRR 0.93)**; masked-LM gain alone 11/12/15/15. Leak check: of the 300 fresh clips, 12-14 per set occur verbatim in BiQwen2's training data as clean-labelled rows, and 1 corrected gold text; so the ranking gain is not a training leak of the errors.
**End to end** (top 3 by BiQwen2 per span -> Clef meaning judge, both orders -> p >= 0.9, sound guard, Han, inside span, edited region p < 0.5, n-gram count >= 5; then the Qwen3.8-27B keep/replace judge). Reader labels (v90 150 clips; v89 82 clips) and the maintainer's audio check (36 clips):
| second-judge threshold | v90 proposals / correct / precision | v89 proposals / correct / precision |
|---|---|---|
| none (BiQwen2 pipeline) | 20 / 7 / 44% of 16 scored | 25 / 11 / 58% of 19 |
| >= 0.7 | 18 / 7 / 50% (Wilson low 0.30) | 18 / 7 / 54% |
| **>= 0.8** | **10 / 7 / 88% of 8 (low 0.59); audio: 5 of 7 exactly right** | **8 / 5 / 83% of 6 (low 0.50)** |
Without the second judge, the BiQwen2 ranking raises RECALL (v90: 8 proposed-correct against 5 with the frozen rule, v89: 12 against 11) but not precision: it proposes more (27 vs 18) and 9 land on reader-clean clips; the edited-region gate no longer binds because the ranking already picks candidates the detector does not flag. The second judge at 0.8 gives a top tier with precision about 85% that keeps 7 of 8 and 5 of 11 of the correct fixes. Threshold chosen after seeing the numbers, 6-8 scored proposals per set, same sets already used for development: direction, not reliability; the Wilson lower bounds (0.50-0.59) are far under 0.90.
**Reading:** the pipeline now has an ordering of its proposals by confidence whose top tier is mostly right (about 85%) and whose lower tiers are at 40-50%. It cannot reach the 0.90 bar on a general sentence; the principal remaining cause is that text-only judges cannot tell an acceptable original or a name from a recogniser error. Use: show proposals in the review page sorted by second-judge score, label the top tier, and leave application to audited lanes.

### 12.55 v91: frozen one-shot test of the BiQwen2-ranked proposer, set up (2026-12-18)
Decision after §12.54 (Codex review agreed): the tier threshold was chosen after seeing the dev numbers, so the pipeline is frozen and tested once on new clips; the broad proposer stays review-only whatever the result. Nothing is applied to the dataset and no `final_v46` is built (maintainer: "dont build anything first").
**Pre-registration** `tmp/ws_group_detect/v91_fresh3/prereg_v91.md` (hashes of it and of every frozen script/vocabulary in `prereg_md5.txt`), written before sampling. Sample: 450 clips from final_v44 not used in any earlier evaluation (3,940 ids excluded), seed 20270119; D1-D3 = 75 each by BiQwen2 pmax tertile (pmax >= 0.5) + 225 random; 472 spans on 312 clips (BiQwen2 p >= 0.1, up to 4 per clip). 450 clips chosen so tier A can reach about 30 proposals (30 of 30 correct is needed for a Wilson 90% lower bound >= 0.90).
**Frozen pipeline:** `gen_frozen.py` (candidates within sound distance 0.15, n-gram pool `vocab_big.json`) -> `bq_input.py` + `run_bq.sh` (BiQwen2 re-score on winrex2 GPU 2) -> `rank_judge_frozen.py` (rank by round(p_new,1), sound, masked-LM gain; top 3; Clef meaning judge both orders) -> `propose_v91.py` (p >= 0.9 both orders, sound guard <= 0.6, Han only, inside span, edited region p < 0.5, covering n-gram count >= 5, variant-only changes abstain, changed characters canonicalised to the most frequent t2s variant, Qwen3.8-27B keep/replace second judge: tier A >= 0.8, tier B 0.7-0.8).
**Scoring rules fixed in advance:** correct = maintainer's final text equals the proposal up to variant characters (else both readers typed the same fix); "cannot tell" excluded and also reported as worst case; proposal on a reader-clean clip not confirmed by the maintainer = wrong; primary metric tier A precision, Wilson 90% lower bound vs 0.90; no change after sampling.
**Status:** candidate generation running on 3 CPU shards (about 6.5 GB each, `frz_partial_*.jsonl`). Remaining: BiQwen2 scoring, ranking/judging, proposals, two blind readers on all 450 clips (sheets must not show which clips got proposals), maintainer audio check of up to 40 proposals (tier A first), scoring and report.

### 12.56 External review (Gemini) of the proposer and what was checked (2026-12-18; v91 untouched)
Review pasted by the maintainer. Checked against the repo and data, not taken on trust:
- **Confirmed:** the `score.py` default was stated inconsistently (line 47 still said 12layer_v2; fixed to 28layer, the 2026-12-13 decision). 朝鮮戰爭 does occur later in the same clip as 隨先戰爭 (G011), so an in-clip consistency scan would have caught it from text alone. 節度使 is a frequent word (436) that the inside-span gate blocked (G002). The binary KEEP/REPLACE judge has no "error but cannot tell the fix" state: all 49 dev proposals had second-judge p >= 0.5, and the wrong ones (萬客, 聞, 泗, 途) are exactly cases where a human would say "broken, need audio".
- **Not confirmed:** G058 has no 松島 later in the clip (the claim of a later self-correction there is wrong). 理基 has count 95 in `vocab_big.json`; that it is only a slice of longer words was not verified.
- **Adopted as the next-iteration plan (after v91 reports, no change to the frozen v91 run):** (1) in-clip and same-recording consistency scan; (2) offline measurement of how many dev false proposals disappear with whole-word span relaxation, boundary-cohesion filtering of the n-gram table and an explicit NEITHER / NEED_AUDIO outcome; (3) a text-only whole-sentence proposer fine-tuned on the audited edit pairs (see `docs/qwen4-clef2-qlora-plan.md`); (4) audio listening only for the NEED_AUDIO bucket (forced-aligned span, candidate-conditioned scoring, F0 for tone pairs). The split of §12.13-12.56 into `docs/asr-proposer.md` is deferred until v91 finishes, to avoid moving sections mid-run.
- Caution on the reviewer's numbers: the "~85% / 10-15% need audio" shares are estimates, not measurements from this repo.

### 12.57 Second external review (Gemini) checked: the count gate is too lax, and why (2026-12-18; v91 untouched)
Re-checked on `vocab_big.json` and the final_v44 text:
- **G058:** the original has 重島 three times and no 松島; the proposer changed only one occurrence (k=2), which would leave the clip inconsistent. Step 1 of the post-v91 plan needs both directions: an existing clean anchor in the clip (G011) and joint editing of repeated occurrences of the same entity (G058). (My §12.56 "not confirmed" for G058 applies only to the claim of a later 松島; this co-editing point stands.)
- **理基 (95):** confirmed 95 of 95 are cross-word slices (管理|基金 15, 法理|基礎 15, 處理|基本 10, 合理|基礎 9, 助理|基金 7, ...), none a word of its own.
- **Bug in the frozen count gate (`cov()`, §12.49 and `propose_v91.py`):** it takes the MAX count over every 2-4 character window containing the change. For a one-character edit that lets either side carry the count: 隨先->隨鮮 passed on 鮮戰 = 201 (a slice of 朝鮮|戰爭) although 隨鮮 = 0; 問->聞 passed on 見聞 = 237 although 聞皆 = 0 and 照見聞 = 0. So the gate rejects less than described, and the 10/11-correct-kept result of §12.49 was partly luck.
- **Do not fix it by requiring both neighbouring bigrams >= 5:** three correct v90 fixes have count 0 on one side next to a function word (嘅殞 0 / 殞落 10; 能恪 0 / 恪盡 30; 放褸 0 / 褸啊 12). Use internal cohesion of the covering n-gram (PMI or left/right boundary entropy) instead: 殞落 and 恪盡 are cohesive, 理基 and 鮮戰 are boundary slices.
- **Plan additions for v92 (after v91):** (a) boundary-cohesion measure replaces max-count in the gate and in the vocabulary; (b) generation from written-character G2P union heard Jyutping with Chao tone cost, loosening DMAX 0.15 (drops two-tone-mismatch fixes such as 知乎->至富); (c) route to audio only when candidates differ acoustically, and send exact-homophone choices (漆咸/漆鹹) to entity lookup or abstention, since audio cannot separate them; (d) measure the text-solvable / audio-required / unresolvable split on v90 (36 audio-checked clips) and v91 instead of estimating it.
- **v91 note:** the frozen v91 run still uses the lax gate; its results are reported as is, and the gate fix is a v92 change tested on a new set.
**v91 reader sheets (2026-12-18):** `tmp/ws_group_detect/v91_fresh3/readers/{r1,r2}{a,b,c}/` = two readers x three parts of 150 clips (clip numbers #1-#450 kept global; text + heard Jyutping only; instructions as v90, with the clip range). The sheets contain no proposal, stratum or tier information and were built before any proposal existed. Output per part: `rater.tsv` ending with `DONE<TAB>150<TAB>N`.
**v91 run (2026-12-18/19):** all steps ran as frozen. 472 spans, 45,921 candidate sentences scored by BiQwen2 (winrex2 GPU 2, 9.6 min), 1,416 judge calls. Proposals: **60 on 51 clips, tier A 29, tier B 31** (`proposals_v91.json`). Readers (6 blind Opus files, valid): reader 1 listed 283 error lines on 190 clips, reader 2 230 on 172, 167 clips in common; each left a few garbled spans unlisted. Reader-level look (NOT the pre-registered score, which needs the maintainer's audio): tier A 18 of 29 have both readers on the same fix, 3 one reader, 3 readers differ at the place, 5 no reader error there; tier B 16 / 2 / 3 / 10 of 31. Maintainer audio check: all 29 tier A + 11 random tier B (seed 20270119) = 40 proposals on 35 clips, page `tmp/ws_group_detect/v91_fresh3/pub` served by `server91.py` on port 8820 (answers `review91_answers.jsonl`); tiers are not shown on the page.

### 12.58 v91 RESULT: frozen one-shot test, maintainer audio check (2026-12-19)
Pre-registered (`tmp/ws_group_detect/v91_fresh3/prereg_v91.md`, hashes before sampling). 450 new clips, 472 spans, **60 proposals (tier A 29, tier B 31)**. Maintainer listened to 35 clips carrying all 29 tier A and 11 random tier B proposals (page `pub`, port 8820; the first version let him pick only one of two proposals on a clip, so the five two-proposal clips were re-answered with a "both fixes together" option; only each clip's latest answer counts; typed corrections count as wrong unless they equal the proposal).
| Tier | proposals checked | right | wrong | cannot tell |
|---|---|---|---|---|
| **A** (second judge >= 0.8) | 29 | **25** | **3** | 1 |
| B sample (0.7-0.8) | 11 | 9 | 2 | 0 |
**Tier A: 25 of 28 decided = 89%; Wilson 90% lower bound 0.76 (0.73 counting "cannot tell" as wrong). The pre-registered bar 0.90 is NOT met.** A + B sample: 34 of 39, lower bound 0.76.
Wrong tier A: 尖->錢 (maintainer typed 羊毛氈), 師->死 (typed 陳老師), 眾->種 (typed 鄭重其事). Cannot tell: 九->谷 (long literary text). Wrong B: 死->駛 (typed 四百), 一->日 (text was right).
**Readers vs audio:** of the 25 correct tier A proposals, 18 had both readers on the same fix, 3 one reader, 3 no reader error there, 1 readers differing: the readers missed about 1 in 8 of the real errors that the proposer found. Of the 3 wrong tier A proposals, 2 were on clips where no reader saw an error there.
**Conclusion:** the frozen BiQwen2-ranked pipeline is much better than the v90 rule (tier A 89% against 47% on its audio check; the tier threshold was set on v89/v90 and now confirmed on fresh clips) but at 29 proposals the lower bound is 0.76, so it does not qualify for automatic application. It stays a REVIEW AID: tier A proposals can be shown first to a human, who confirms with audio. Yield: 29 tier A proposals on 450 clips (6.4%) i.e. about 1 in 15 clips; expected correct fixes about 5.6 per 100 clips at 89%. Nothing is applied to the dataset; no `final_v46` built. Known flaw still in this frozen run: the n-gram count gate takes the max over windows (§12.57), to be fixed in v92 with the other §12.56/12.57 items.

### 12.59 v92 development: cohesion gate replaces the count gate (DEV ONLY, same clips as v91; 2026-12-19)
`tmp/ws_group_detect/v92_dev/` (`feats.py`, `winners.py`, `propose_v92.py`, `winners_lab.json`, `proposals_v92.json`, `need_audio_v92.json`).
**What was built:** (1) cohesion gate: of the 2-4 character windows containing the whole edit that occur >= 5 times in final_v44, the best PMI of the weakest split (counts from `vocab_big.json` and character counts) must be >= 3; this replaces the flawed max-count gate of §12.57. (2) A "need audio" list: span winners that pass the Clef, sound, Han, inside-span and edited-region gates but miss the cohesion gate or the second judge's 0.8 go to a review list, not to proposals. (3) Tier B dropped. Unchanged from v91: BiQwen2 ranking, Clef judge, variant canonicalisation, Qwen3.8-27B second judge.
**Labels used:** all 112 span winners of v91 that pass the early gates: 40 with the maintainer's audio answers, the rest from the two blind readers (both same fix = right, neither saw an error = wrong, otherwise unknown).
| rule on the 112 winners | kept | right | wrong | precision |
|---|---|---|---|---|
| no gate | 112 | 64 | 20 | 76% (28 unknown/cannot tell) |
| v91 tiers A+B | 60 | 45 | 10 | 82% |
| v91 tier A | 29 | 25 | 3 | 89% |
| v92: cohesion PMI >= 2, second >= 0.8 | 23 | 22 | 1 | 96% |
| **v92: cohesion PMI >= 3, second >= 0.8 (built)** | **18** | **18** | **0** | **100%** |
| v92: PMI >= 4 | 13 | 13 | 0 | 100% |
`propose_v92.py` run end to end on the v91 clips reproduces it: 18 proposals, all 18 right; 81 on the need-audio list (45 right, 16 wrong, 19 unknown: 74% of the decided ones).
**Cautions (important):** the PMI threshold was chosen on these same labels, so 18/18 is an in-sample result and says only that the feature separates in this set. Checked on the 17 audio-checked v90 proposals (a different, older rule): PMI >= 3 keeps 5 of 8 right and 3 of 8 wrong, a much weaker separation, so it may not hold. The yield falls from 29 to 18 proposals per 450 clips (4%), i.e. about 3.4 correct fixes per 100 clips against 5.6 for tier A. A fresh one-shot test with a 90% Wilson bound needs about 30 proposals, i.e. about 750 new clips.
**Not built, and why:** (a) generation from written-character pronunciation with a looser sound limit (CPU generation of 450 clips took about 1.5 h; a recall change that needs its own test); (b) relaxing the inside-span gate by +-2 characters (adds 2 unlabelled winners, no evidence of benefit); (c) in-clip anchor (the first version of the feature fired on 鮮戰 inside 朝鮮戰爭 and gave a false support, it must require the whole edited word, not a window); (d) joint editing of repeated occurrences (H316, H164 show the per-occurrence proposals already cover it).
**Status:** v92 rule not frozen, nothing applied, no `final_v46`.

### 12.60 v92: written-character candidates and a looser sound limit do not raise pool recall (DEV, 2026-12-19)
`tmp/ws_group_detect/v89_coverage/gen_recall.py`, `gen_recall.log` (about 20 min CPU). Question (Gemini review, §12.56/12.57): does generating from the written characters' own pronunciation, and/or loosening the sound limit of 0.15, put more correct fixes into the candidate pool? Test on the 36 known errors (v82 + v90 gold) that are same-length, heard-aligned and have a flagged span next to them (29 non-name); only whether the fix is in the pool, not end to end.
| generation | fix in pool (all / non-name) | mean candidates per span |
|---|---|---|
| heard, limit 0.15 (v91) | 27/36 / 23/29 | 92 |
| heard 0.25 | 28/36 / 24/29 | 129 |
| heard 0.35 | 28/36 / 24/29 | 199 |
| heard 0.15 + written 0.15 | 27/36 / 23/29 | 105 |
| heard 0.25 + written 0.25 | 28/36 / 24/29 | 146 |
| heard 0.35 + written 0.15 | 28/36 / 24/29 | 209 |
**Result:** the only fix gained is 知乎->至富 (F001), by any limit >= 0.25; written-character generation adds none. The 8 that no setting reaches: 4 names (劉焰, 寶立行, 怡慶宮, 私->C letter), 體品->啟稟 (covered by the repeated-error lane), 態達->睇法, 跌至到->直至到, 位置嘢格->餵飼野鴿 (heard string too far or no vocabulary). Cost of the looser limit: +40% to +120% candidates for one extra fix in 36.
**Decision:** not adopted. The candidate pool is not the binding constraint (75% of known errors are already in it); the losses are in names, in the judge's wrong picks and in clips where text cannot decide. The Gemini point on 知乎->至富 is right for that case (two tone mismatches), but one case does not justify the cost. v92 stays as §12.59 (cohesion gate, need-audio list); a fresh one-shot test needs about 750 new clips.
