# ELECTRA-style sound-alike error detector: full record (written 2026-12-08, updated through 2026-12-19)

A per-character "was this mis-recognised?" classifier for Cantonese ASR transcripts, built on a few of the 28 layers of
[`hon9kon9ize/ModernCantoneseBert-Large-Char`](https://huggingface.co/hon9kon9ize/ModernCantoneseBert-Large-Char). It marks positions; it does not propose corrections.

## 1. Status

Names: **BiQwen2** (experiment notes) = **BiQwen3 v2 final** (`dataset-correction.md`, code comments): `hon9kon9ize/Qwen3-4B-CV-KD` made bidirectional with LoRA ([biqwen3-typo-detector.md](biqwen3-typo-detector.md)). **v54** = 1,000 fresh clips marked by two blind Claude raters: 342 errors listed by either rater (EITHER), 219 by both (BOTH) (`tmp/ws_group_detect/v54_n1000/`, [`prereg_v54.md`](../tmp/ws_group_detect/v54_n1000/prereg_v54.md), [`result.md`](../tmp/ws_group_detect/v54_n1000/result.md)).

State by date:
- **2026-12-08/09, original model:** `12layer/` (12 layers, 161M parameters) fine-tuned on v39 corrections; `6layer/` (87M) is the smaller option. On v54 it is below BiQwen2 (0.743 vs 0.839 at 3% flagged, section 6 and 10). Why it is below is not known (section 8).
- **2026-12-19, proposer state (sections 12.41-12.60, now in [asr-proposer.md](asr-proposer.md); the detector here only marks positions):** the broad correction proposer is a REVIEW AID, not an auto-fixer. Best frozen version, v91 (BiQwen2 re-score ranking, Clef meaning judge, Qwen3.8-27B second judge): on 450 fresh clips tier A (second judge >= 0.8) was 25 right of 28 decided by the maintainer's audio (89%, Wilson 90% lower bound 0.76; bar 0.90 not met), section 12.58. v92 development (cohesion gate replacing the flawed count gate, need-audio list) reproduces 18/18 right on the same clips but is in-sample and unfrozen, section 12.59; wider candidate generation did not help, section 12.60. Applied to the dataset only through audited narrow lanes (repeated-error rules, 體品->啟稟 and similar), never from the broad proposer. Nothing built: no `final_v46`.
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

### 12.13-12.60 moved to [asr-proposer.md](asr-proposer.md) (2026-12-19)
Proposer pilots, name lane, fix lists, final_v41-v45 deltas, ear checks, the BiQwen2-ranked proposer and the v91 / v92 results are in `docs/asr-proposer.md` under the same section numbers. This page keeps the detector and its distillation (sections 1-12.12).
