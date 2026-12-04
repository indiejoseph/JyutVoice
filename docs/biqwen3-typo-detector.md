# BiQwen3: Bidirectional Qwen3-4B-CV-KD Cantonese Typo Detector

`BiQwen3` (`v2 final`) is a bidirectional token-classification typo detector built by adapting [`hon9kon9ize/Qwen3-4B-CV-KD`](https://huggingface.co/hon9kon9ize/Qwen3-4B-CV-KD) with full-sequence bidirectional attention, LoRA (`r=32`), and a per-token binary classification head. Given a Cantonese (Hong Kong) ASR transcript, it outputs a **per-character error probability `p ∈ [0, 1]`** in a single forward pass (`~252 clips/s` on 1 H800 MIG GPU, `11.4 GB` VRAM).

It is designed strictly as a **detector / scorer** (not a free-form rewriter): it pinpoints which exact characters in a transcript are wrong, enabling high-precision candidate gating, dataset QA filtering, and active-learning triage.

---

## 1. Motivation: Why a Bidirectional 4B Cantonese Backbone

Earlier typo detection on the 1.085M-clip speech corpus (`final_v37`) relied on a 300M-parameter BPE BERT detector (`typobert/run3`). While strong on surface-level character swaps (`E4` AUC `0.9845`), a blind residual audit on `v37` (`v37_res`, 200 clips / 59 errors) showed that BPE BERT degraded sharply (`AUC = 0.9002`, sense-error recall at 1% false flags = `0.35`) because remaining ASR errors are mostly **real-looking homophones of rare words, idioms, Hong Kong entities, and historical/world-knowledge names** (`碧慧園 -> 碧桂園`, `微新時代 -> 彌生時代`, `陰咬 -> 陰爻`).

Before fine-tuning, we probed `hon9kon9ize/Qwen3-4B-CV-KD` zero-shot on `.50` (RTX 3090, `tmp/qwen3_cv_kd_test/`):

| Zero-shot probe (`Qwen3-4B-CV-KD`, bf16) | Result | Takeaway |
|---|---|---|
| Pairwise `logP(RIGHT) > logP(WRONG)` on 59 `v37_res` errors | **47/59 (79.7%)** no title; **50/59 (84.7%)** with `[TITLE]` (sense `81.0%`, name `85.7%`, med `+15.91` nats) | Strong internal Cantonese + HK/world-knowledge representation |
| Zero-shot causal token surprisal (`v37_res`) | AUC `0.8647` (no title) / `0.8856` (with title), `@1%` only `0.20` | Causal attention cannot see right context |
| Direct Cantonese factual QA (14 probes, no-think) | 9/14 solid, 5/14 hallucinated/partial on niche history | Good entity coverage, not reliable for open generation |
| Free typo spotting (10 hard clips) & 530-item word-lane judge | **FAIL** (`2/16` spotting; `0/59` judge fixes at `p >= 0.7`) | Unusable as a zero-shot judge/spotter |

*(Note: `Qwen3-4B-CV-KD`'s `chat_template.jinja` ignores `enable_thinking=False` and always emits `<think>` unless `<think>\n\n</think>\n\n` is appended after `<|im_start|>assistant\n`.)*

**Conclusion:** Convert `Qwen3-4B-CV-KD` into a **bidirectional per-character classifier** so every token attends to both left and right context while leveraging its 4B Cantonese knowledge.

---

## 2. Use Cases & Real Examples

### 2.1 How per-character scoring works
`BiQwen3 v2` predicts **per-character** error probability, not whole-word error probability. When only one character in a 4-character idiom is wrong (e.g. `心耕細作 -> 深耕細作`), training labels only `心` as `1` and `耕`, `細`, `作` as `0`. At inference time, `心` spikes (`0.78`), adjacent `耕` shows minor spillover (`0.13`), and correct characters `細` (`0.02`) and `作` (`0.00`) stay near zero.

### 2.2 Real `v37` errors caught by `BiQwen3 v2` (missed by BPE BERT)

| Error category | Transcript snippet (`wrong -> right`) | `BiQwen3 v2` per-char `p` | BPE BERT `p` |
|---|---|---|---:|
| **History** | `上接【微新時代】，後期同飛鳥時代重疊` (`彌生時代`) | `微:0.93 新:0.31 時:0.00 代:0.00` | `0.031` |
| **HK Finance** | `龍湖集團同埋【碧慧園】服務跌近百分之三` (`碧桂園`) | `碧:0.29 慧:0.96 園:0.47` | `0.063` |
| **Era Name** | `就喺【熙零九年】嘅十月辭咗上職喇` (`熙寧九年`) | `熙:0.70 零:0.89 九:0.00 年:0.00` | `0.106` |
| **Sense / Context** | `易經裏邊嘅【第二個咬】…【陰咬】` (`爻` / `陰爻`) | `咬:0.73` / `陰:0.00 咬:0.71` | `0.008` |
| **Place Name** | `基建項目就會係【阿加達】萬隆高鐵啦` (`雅加達`) | `阿:0.73 加:0.17 達:0.02` | `0.020` |
| **HK Colloquial** | `而我唔係而家先講【中市科嘛】，何博士都講咗` (`中史科`) | `中:0.22 市:0.64 科:0.15 嘛:0.01` | `0.008` |
| **Idiom** | `但係點樣【心耕細作】呢？` (`深耕細作`) | `心:0.78 耕:0.13 細:0.02 作:0.00` | `0.094` |

### 2.3 False-alarm suppression on clean `v37` clips
Because the 4B backbone recognizes real places, awards, and historical terms, it avoids flagging clean spoken text where smaller models false-alarm:

- `獲頒歐洲發明【家】獎` → `BiQwen3 v2 = 0.008` vs BPE BERT `0.973`
- `京畿道嘅龍【仁】市啦` (Yongin City, Korea) → `BiQwen3 v2 = 0.000` vs BPE BERT `0.906`
- `上【黨】，河東等地，唐軍防守空虛` (Tang-era Shangdang) → `BiQwen3 v2 = 0.004` vs BPE BERT `0.851`

### 2.4 Production use cases
1. **High-precision compute gate for LLM correction (`v38` word lane):**
   Filtering the `2,529,103` BPE+n-gram word-lane items to `BiQwen3 v2 span_pmax >= 0.20` cut Genkai `Qwen3.8-27B` judging from `165 GPU-hrs` to **`~70 GPU-hrs`** (`1,091,965` items = `43.2%`, finished in `5.88 h` wall on 3 full `b-batch` nodes) while capturing `~83%` of fixes: **`23,353` clean units across `22,539` clips**, passing a pre-registered blind confirmation audit at **`147 / 150` (`98.0%`, Wilson 95% `[0.943, 0.993]`)**.
2. **Standalone / ensemble spotter covering 100% of `v37`:**
   BPE `run3` lacks matching-length scores on `74,945` (`6.9%`) clips edited after scoring. `BiQwen3 v2` scored all `1,085,601` clips with `0` mismatches. In the word-lane sizing pilot (`pilot_v2_wordlane.py`), `BiQwen2+BPE+ng @1.5%` matches old `BPE+ng @2.0%` reach (`26/59`) on 30% fewer items (`1.79M` vs `2.56M`), and `BiQwen2+ng @1.0%` reaches `22/59` in `1.10M` items (`-57%`).
3. **TTS / ASR training data quality filtering:**
   Using precomputed `pmax` in `full_biqwen2_v37.parquet` (`pmax >= 0.5`: `21.56%`, `>= 0.8`: `10.12%`, `>= 0.9`: `5.41%`), downstream TTS/ASR training pipelines can filter or down-weight the dirtiest `5–10%` of clips without running an LLM.
4. **Human QA & active learning triage:**
   Sorting any new ASR batch by `BiQwen3 v2 pmax` surfaces genuine homophone errors in the top `1–3%` of characters.

---

## 3. Model Architecture & Bidirectionality Fix

Source: `tmp/qwen3_typo_ft/train_biqwen_typo.py`.

### 3.1 Backbone, LoRA, and classification head
- **Base model:** `hon9kon9ize/Qwen3-4B-CV-KD` (`Qwen3Model`, 36 transformer layers, `hidden_size = 2560`, loaded in `bfloat16` with `attn_implementation="sdpa"`).
- **LoRA adapters (`peft`):** `r = 32`, `lora_alpha = 64`, `lora_dropout = 0.05`, `bias = "none"`, applied to all 7 linear projections per layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Classification head (kept in `float32` for logit stability):**
  ```python
  nn.Sequential(
      nn.LayerNorm(2560),
      nn.Dropout(0.1),
      nn.Linear(2560, 2),
  )
  ```
- **Parameter count:** **`66.07M` trainable / `4,088.5M` total** (`1.62%`).

### 3.2 Critical `transformers 5.x` bidirectionality gotcha
Stock `Qwen3ForTokenClassification` in `transformers 5.23.0` remains **strictly causal** (modifying token 3 produces `0.0` change at token 1). Achieving true bidirectional attention with proper padding isolation requires **both**:

1. Setting `mod.is_causal = False` on every `Qwen3Attention` module (all 36 layers) — and re-applying after wrapping with `PeftModel` or `merge_and_unload()`.
2. Passing an explicit 4D boolean padding mask dictionary to `Qwen3Model.forward(...)` so HF bypasses `create_causal_mask`:
   ```python
   # am: (B, L) long/bool (1 = valid token, 0 = pad)
   mask_dict = {"full_attention": am[:, None, None, :].expand(B, 1, L, L).bool()}
   h = backbone(input_ids=input_ids, attention_mask=mask_dict, use_cache=False).last_hidden_state.float()
   ```
3. **Mandatory startup self-test (`verify_bidirectional`):** asserts both `bidir_diff > 1e-3` (changing token 3 changes token 1's hidden state; observed `44.83` unmerged / `33.03` merged) and `pad_diff < 1e-3` (changing padded positions has `0.00` effect on valid tokens).

### 3.3 Token-to-character alignment
- Tokenizer runs with `add_special_tokens=False`, `truncation=True`, `max_length=512`, `return_offsets_mapping=True`.
- **Training label projection (`encode_rows`):** for each token covering character slice `[a, b)`:
  - `a == b` → `-100` (ignore)
  - any char index in `[a, b)` is in `typo_pos` → `1`
  - else any char index in `[a, b)` is in `ign_pos` → `-100`
  - else → `0`
- **Inference projection:** `p_tok = softmax(logits.float(), dim=-1)[..., 1]`; each character `i` takes the maximum `p_tok` over all tokens whose `[a, b)` offset covers `i` (`cp[a:b] = np.maximum(cp[a:b], p_tok[k])`).

---

## 4. Training Data: Why `v1` Failed Calibration and How `v2` Fixed It

### 4.1 The `v1` spoken-vs-written bias
`v1` trained on `551,473` rows (`527,003` from `run6` + `14,470` real `v32–v37` fixes + `10,000` clip-wide repeated-typo synthetic rows `syn_rep`). It achieved decent ranking (`v37_res` AUC `0.9578`), but suffered severe probability over-flagging on real spoken clips: **`old_flg@0.5 = 0.876`** (flagging 87.6% of clean clips at `p >= 0.5`, requiring `thr = 0.9633` to reach a 10% clip flag rate).

**Root cause:** `run6`'s training set contained **0 clean spoken clips** — all `180,000` clean rows were written CPT text (`clean_cpt`), whereas every spoken transcript row contained a typo. A 4B model easily distinguishes spoken Cantonese syntax from written Chinese, so it learned a strong *"spoken style ⇒ typo"* prior.

### 4.2 The `v2` dataset fix (`prep_data_v2.py`, `731,505` rows)
`v2` kept the `v1` base (dropping 3 `dev_syn` text overlaps inherited from `run6`) and added two leak-free clean spoken sources:

| Data source | Rows | Weight `w` | Labelling / masking rule |
|---|---:|---:|---|
| `clean_cpt` (written CPT) | `180,000` | `1.0` | All characters `0` |
| `clean_clip` (**new in `v2`**) | `150,000` | `1.0` | Uniform `v37` clips (`pmax < 0.30`, matching BPE length); char `i` labelled `0` **only if** BPE `run3` `p < 12/255 (0.047)` **and** every covering Han 2-gram is in CPT (`count >= 2`); else `-100` |
| `5b` (synthetic homophone typos) | `149,997` | `1.0` | Edited chars `1`, clean chars `0` |
| `5c_cpt` + `5c_clip` (multi-char synthetic) | `116,227` | `1.0` | Edited chars `1`, clean chars `0` |
| `5a_*` (`v28` audited real fixes) | `84,798` | `1.0` | Edited chars `1`, ±3-char window `0`, rest `-100` |
| `pc_v28` + `pc_v32..v37` (**new in `v2`**, minimal-pair clean twins) | `30,035` | `1.0` (`v28`), `1.5` (`v32–v37`) | Fixed `new_text` of real audited fixes with exact same ±3-char window labelled `0`, rest `-100` (cap 20 per pair) |
| `v32–v37` real fixes (`dips2/3/4`, `gem5`, `v37_name`) | `14,470` | `1.5` | Edited chars `1`, ±3-char window `0`, rest `-100` |
| `syn_rep` (clip-wide repeated-typo synthetic) | `10,000` | `1.0` | Teaches detector not to ignore typos repeated 2–4× in the same clip (e.g. `淚鏡`) |
| **Total (`train_v2.jsonl.gz`)** | **`731,505`** | — | **Strict `0` text overlap verified across all 7 eval sets** |

**Leakage hygiene (`prep_data_v2.py`):** banned every text and `seg_id` appearing in all 7 held-out eval sets (`dev_syn`, `e1_bench`, `e3_pairs`, `e4_dev_real`, `route_old`, `route_rebuilt`, `v37_res`), excluded `dev_real` error types, `E3` held-out pairs (`md5 % 10 == 0`), policy spelling variants (`處/署`, `它/他`, `畀/俾`, `囉/囖`, `嚇/吓`, `温/溫`, `仔/囝`, `女/囡`), and any `E1` / `v37_res` wrong string in context.

**Impact of `v2` data:** `old_flg@0.5` dropped from **`0.876` → `0.220`**, `thr@10%` dropped from `0.9633` → `0.8111`, `v37_res` char AUC jumped from `0.9578` → **`0.9896`**, and `E1@10%` more than doubled (`6/38` → **`13/38`**).

---

## 5. Training Setup & Telemetry (`v2`)

| Setting | Value |
|---|---|
| Hardware | AISS pod — NVIDIA H800 MIG `3g.40gb` (`42.4 GB` VRAM) |
| Environment | `torch 2.10.0`, `transformers 5.23.0`, `peft 0.21.3` (pure torch/numpy/jsonl.gz) |
| Precision & memory | `bfloat16` autocast (`sdpa`), fp32 head, gradient checkpointing (`use_reentrant=False`, `enable_input_require_grads()`) |
| Optimizer | Fused `AdamW`, `betas=(0.9, 0.98)`, `eps=1e-6`, `weight_decay=0.01`, grad clip `1.0` |
| Learning rates | LoRA `LR = 8e-5`, Head `HEAD_LR = 4e-4` (v1 used `1e-4 / 5e-4`) |
| Schedule | Cosine decay with 5% linear warmup (`55` warmup steps) |
| Batching | Dynamic length-bucketed batching (`TOKB = 16,384` tokens/micro-batch, lengths padded to multiples of 8), `GRAD_ACC = 2` (~`32.8k` tokens/step) |
| Loss | Sample-weighted token cross-entropy: `sum(w_i * CE_ij) / sum(w_i * 1[y_ij != -100])` |
| Duration & steps | `1.0` epoch = `2,213` micro-batches = **`1,107` optimizer steps** in **`8,926 s` (2.48 h)** (`9,077.5 s` incl. evals) |
| Final loss & VRAM | Final EMA loss **`0.01865`** (step 50: `0.2049` → step 550: `0.0213` → step 1107: `0.0187`); peak VRAM **`22.81 GB`** |
| Seed | `20261203` |

---

## 6. Evaluation Results

### 6.1 `v1` vs `v2` progression & BPE BERT comparison
Reports: `tmp/qwen3_typo_ft/ensemble_v2_report.txt` and `eval_v2.log` (inside `ckpt_v2_final.tar`).

| Model / ensemble | `old_flg@0.5` | E4 AUC | E4 rec@1% | E4 rec@0.1% | E1 @10% / @20% / @30% | E3 @10% / @20% / @30% |
|---|---:|---:|---:|---:|---|---|
| BPE BERT (`run3`) | — | 0.9845 | 0.687 | 0.228 | 4 / 7 / 14 of 38 | **0.772** / 0.829 / 0.864 |
| `BiQwen3 v1 half` (deleted) | 0.876 | 0.9711 | 0.551 | 0.171 | 6 / 9 / 16 of 38 | 0.297 / 0.445 / — |
| `BiQwen3 v2 half` (deleted) | 0.211 | 0.9853 | 0.645 | 0.218 | 11 / 18 / 18 of 38 | 0.468 / 0.671 / 0.792 |
| **`BiQwen3 v2 final` (kept)** | **0.220** | **0.9856** | 0.649 | 0.218 | **13 / 18 / 20** of 38 | 0.471 / 0.676 / 0.806 |
| Logit blend `0.4 BPE + 0.6 BiQwen2` | — | 0.9905 | 0.768 | 0.278 | 8 / 13 / **21** of 38 | 0.697 / 0.825 / **0.899** |
| 5-fold CV: `BPE + CPT n-gram` (old) | — | 0.9867 | 0.720 | 0.254 | — | — |
| 5-fold CV: **`BPE + BiQwen2 + CPT n-gram`** | — | **0.9907** | **0.771** | **0.288** | — | — |

### 6.2 Actual `v37` residual errors (`v37_res`, 200 random clips)
Matched slice = 189/200 clips (53/59 errors) where BPE `run3` length matches; `BiQwen3 v2` also shown on all 200 clips (59 errors):

| Model | Char AUC | ALL @1% / @3% / @10% | Nonsense @1% / @3% | Sense @1% / @3% | Name @1% / @3% | Top-3 |
|---|---:|---|---|---|---|---:|
| BPE BERT (`run3`, n=53) | 0.9002 | 0.49 / 0.75 / 0.83 | 0.56 / 0.81 | 0.35 / 0.60 | 0.64 / 0.93 | 0.70 |
| **`BiQwen3 v2 final` (n=53)** | **0.9902** | **0.74** / 0.91 / 0.96 | **0.94 / 1.00** | **0.70 / 0.85** | 0.71 / **1.00** | **0.79** |
| Blend `0.3 BPE + 0.7 BiQwen2` (n=53) | **0.9909** | 0.70 / **0.92 / 1.00** | 0.75 / **1.00** | 0.65 / **0.85** | **0.86** / 0.93 | 0.77 |
| `BiQwen3 v2 final` (all 200 clips, n=59) | 0.9896 | 0.75 / 0.92 / 0.97 | 0.90 / 1.00 | 0.71 / 0.86 | 0.71 / 1.00 (med rk 1) | 0.80 |

---

## 7. Inference Usage & Full-Corpus Scoring

### 7.1 Minimal inference snippet
For fast inference, merge the LoRA weights into the base backbone (`merge_and_unload()`) and **re-apply `patch_bidirectional`** afterwards (see `tmp/qwen3_typo_ft/score_v37_full.py` for batched sharded scoring):

```python
import os, torch, numpy as np
from transformers import AutoTokenizer, Qwen3Model
from peft import PeftModel
from train_biqwen_typo import BiQwen3TypoDetector, patch_bidirectional

BASE = "/path/to/Qwen3-4B-CV-KD"
CKPT = "/path/to/out_v2/ckpt_final"  # extracted from ckpt_v2_final.tar

tok = AutoTokenizer.from_pretrained(BASE)
backbone = Qwen3Model.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa")
patch_bidirectional(backbone)
backbone = PeftModel.from_pretrained(backbone, CKPT)
backbone = backbone.merge_and_unload()
patch_bidirectional(backbone)

det = BiQwen3TypoDetector(backbone, backbone.config.hidden_size).cuda()
det.head.load_state_dict(torch.load(os.path.join(CKPT, "head.pt"), map_location="cpu"))
det.head.float()
det.eval()
det.verify_bidirectional(torch.device("cuda"))  # asserts bidir_diff > 1e-3, pad_diff < 1e-3

@torch.inference_mode()
def score_text(text: str) -> np.ndarray:
    enc = tok(text, truncation=True, max_length=512, return_offsets_mapping=True, add_special_tokens=False)
    x = torch.tensor([enc["input_ids"]], device="cuda")
    am = torch.ones_like(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = det(x, am)
    p_tok = torch.softmax(logits.float(), dim=-1)[0, :, 1].cpu().numpy()
    cp = np.zeros(len(text), dtype=np.float32)
    for k, (a, b) in enumerate(enc["offset_mapping"]):
        if a < b:
            cp[a:b] = np.maximum(cp[a:b], p_tok[k])
    return cp
```

### 7.2 Input / Output Example (No Chat Prompt!)
**Important:** `BiQwen3` is a **token classifier, not an instruction/chat model**. Do **not** wrap the input in a chat template, system prompt, or `<|im_start|>` tags — pass the **raw Cantonese transcript string** directly (`add_special_tokens=False`).

**Example call:**
```python
text = "內房及物管股向下，龍湖集團同埋碧慧園服務跌近百分之三。"
probs = score_text(text)
for ch, p in zip(text, probs):
    if p >= 0.20:
        print(f"{ch}: {p:.2f}")
```

**Output (actual `v37` clip `914-227043_18285`):**
```text
碧: 0.29
慧: 0.96   <-- flagged wrong character (should be 桂 in 碧桂園)
園: 0.47
```
*(All other characters in the sentence score `0.00–0.02`.)*

**How this connects to the downstream `Qwen3.8-27B` word-lane judge prompt (`judge_qwen_genkai.py`):**
Once `BiQwen3` flags `慧` (`0.96`), Stage 2 expands around it to same-sound windows (including `碧慧園`) and sends a structured multiple-choice prompt to `Qwen3.8-27B` (with thinking off, temperature 0):
```text
轉寫：內房及物管股向下，龍湖集團同埋【碧慧園】服務跌近百分之三。
錄音聽到嘅粵拼（音素辨識，聲調唔可靠）：noi6 fong4 kap6 mat6 gun2 gu2 hoeng3 haa6 lung4 wu4 zaap6 tyun4 tung4 maai4 bik1 gwai3 jyun4 fuk6 mou6 ...

上面嘅轉寫係一段廣東話錄音嘅自動轉寫，可能有同音或者近音錯字。【】入面嗰段應該點寫先啱？答案要同錄音讀音夾，又要喺句入面講得通。轉寫原文都係選項之一：如果原文本身係通順嘅真詞，就揀原文。如果原文錯但係冇一個選項啱，揀「以上都唔啱」。
A. 碧桂園（bik1 gwai3 jyun4）
B. 碧慧園（bik1 wai6 jyun4）
C. 以上都唔啱
淨係答選項嘅字母。
答案：
```
`Qwen3.8-27B` outputs 1 letter (`A`), scored in two shuffled option orders; it is accepted as a fix only when both orders pick the same replacement with `min(p1, p2) >= 0.9`.

### 7.3 Full `v37` corpus scoring telemetry
- **Script:** `tmp/qwen3_typo_ft/score_v37_full.py` (`TOKB = 32768`, 44 shards × 25,000 clips, resumable atomic writes).
- **Speed & VRAM:** all **1,085,601 `v37` clips** scored in **71.9 min** (`251.9 clips/s`, peak **`11.39 GB`** VRAM on 1 H800 MIG slice).
- **Merge & quantization parity:** LoRA merge diff `2.12e-5`; uint8 quantization `round(p * 255)` vs unmerged float scores on `v37_res` gave `mean |diff| = 0.00035`, `p99 = 0.00444`, `0` length mismatches across all 1,085,601 clips.
- **Corpus distribution (`pmax`):** `>= 0.5`: `21.56%`, `>= 0.8`: `10.12%`, `>= 0.9`: `5.41%`.

---

## 8. Artifacts & Storage Locations

Only `v2 final` is retained (`v1` and `v2 ckpt_half` were deleted).

| Artifact | Size | SHA-256 | Locations |
|---|---:|---|---|
| `ckpt_v2_final.tar` (LoRA adapter + `head.pt` + tokenizer + logs) | `264 MB` | `0aead37f2499ef3f70e597669a26aaa3d5a504dfad1d48bf66dc33270377dc64` | `.50`: `tmp/qwen3_typo_ft/ckpt_v2_final.tar`<br>`.51`: `genkai_backup_20261203/aiss_pod/`<br>AISS pod: `/home/jovyan/work/qwen3_typo_ft/out_v2/ckpt_final` |
| `full_biqwen2_v37.parquet` (`seg_id, pmax, p_u8, top`; 1,085,601 rows) | `27 MB` | `300732c2d79151c92315ce755d87252a07164bcd31fd89219901f16a344fc4af` | `.50`: `tmp/qwen3_typo_ft/full_biqwen2_v37.parquet`<br>`.51`: `genkai_backup_20261203/aiss_pod/`<br>Genkai: `wordlane_qwen/full/full_biqwen2_v37.parquet` |
| `v37_biqwen2_u8.tsv.gz` (raw base64 uint8 scores) | `22.5 MB` | `f30e256b8bafc0ed7b4cc9297a8dbb4256768454590828dc7da812aa00b33052` | `.50`: `tmp/qwen3_typo_ft/v37_biqwen2_u8.tsv.gz`<br>`.51`: `genkai_backup_20261203/aiss_pod/`<br>AISS pod: `/home/jovyan/work/qwen3_typo_ft/v37_full_scores/` |
| Training & evaluation scripts | — | — | `.50`: `tmp/qwen3_typo_ft/{prep_data_v2.py,train_biqwen_typo.py,eval_biqwen.py,eval_ensemble.py,score_v37_full.py,pilot_v2_wordlane.py}` |
| Related history & `v38` word-lane audit | — | — | [`docs/dataset-correction.md`](dataset-correction.md) (sections 23–24) |
