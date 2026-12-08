# Audio-learned reading overrides for the Cantonese g2p (handoff, 2026-12-06)

**Status: built, measured and ear-checked; NOT wired into the front end.** Revised the same day after a review: the table must not touch tokens `colloquial.py` set (section "Hand rules win"); the numbers below are for that setting. **The table is not wired in; the only change in `jyutvoice/` is to `colloquial.py` (rule 2, 無, and a new rule 19, 房; 2026-12-08, section "colloquial.py decisions: ear check 2"), and the numbers below were re-measured with it.** The files are in
`tmp/g2p_audio/`; the code that made them is in `~/projects/qwen3asr-analysis/readings/` (section "Reproduce").

## What it is

A table of 100,364 context rules "in the string K, the character at offset O is read R", learned from what speakers actually said in
the training set: the run22 heard Jyutping of 1,036,570 v39 clips, aligned to the v39 text. Applied after ToJyutping + `colloquial.py`, a
rule replaces the front end's reading of a character only when the two differ by more than a merger pair, and **never on a character whose
reading `colloquial.py` changed** (hand rules win).

## Result (held out by recording)

Rules learned from 80% of the recordings, tested with the **real front end** (`prepare_text(..., "pydips", normalize=False)` +
`text_readings`) on 20,000 random clips from the other 20% (6,794 recordings never seen by the rules). Score = tokens where the reading
differs from the heard one by more than a merger pair (tone 2/5, 3/6, 4/6, n/l, ng/-, gw/g, kw/k), over 337,132 anchored tokens of the 939
polyphonic characters.

| | disagrees with the audio | readings changed | changes agreeing with the audio |
|---|---|---|---|
| front end today (ToJyutping + colloquial) | 3.73% | | |
| + table, hand rules win (**recommended**) | **3.17%** (-14.9%) | 0.66% | 92.1% |
| + table, hand rules win, only rules with share >= 0.95 | 3.27% (-12.3%) | 0.53% | 93.1% |
| + table, hand rules win, word keys only (no bigram rules) | 3.50% (-6.1%) | 0.26% | 94.1% |
| + table overriding `colloquial.py` too (first version of this note; do not use) | 2.98% (-19.9%) | 0.88% | 92.1% |

(Before the 2026-12-08 `colloquial.py` change the front end scored 3.80%, the recommended setting 3.25% (-14.6%), the first version 3.00%; that run is
`eval_frontend_before_20261208.parquet`. The change moved 329 token readings, 322 of them 無, and the set of table changes under "hand rules win" is the same 2,211 tokens.)

- The first version's extra 5.0 points of relative gain (error 3.17% -> 2.98%) came from 744 tokens where the table moved a `colloquial.py` reading back to raw ToJyutping (返 384,
  下 134, 轉 130, 重 23, 位 21 ...). Those agree with the recogniser, but the recogniser was trained on ToJyutping labels, so it is no evidence
  against a hand rule (the maintainer's ear sided with `colloquial.py` on 返 13 of 13 and 下 9 of 10, see the ear checks). 無 (230 of the old 978) is no longer in this list: the ear
  showed the old 無 rule was wrong, and `colloquial.py` now keeps mou4 there like the table.
- Repeated broadcasts do not inflate the result: 8.5% of the test tokens are in clips whose text (Han characters) also occurs in a training
  recording; without them the gain is the same (3.72% -> 3.18%, -14.5%). Not tested: hold-out by programme.
- The share >= 0.95 filter raises change precision by 1 point but gives up a sixth of the gain, and on the ear cards it dropped 4 right
  changes (行, 位, 樓, 片) for 1 wrong one (上); word-only keeps 39% of the changes. Neither is recommended.
- Largest changes (n in the 20k clips, share agreeing with the audio; `tmp/g2p_audio/eval_change_types.tsv`, 170 kinds, 14 of them below
  half): 生 saang1->sang1 175 (0.95), 隊 deoi6->deoi2 166 (0.95, 港隊/游擊隊), 冠 gun3->gun1 139 (0.96, 新冠), 平 peng4->ping4 104 (0.87),
  行 haang4->hang4 95 (0.87), 券 gyun3->hyun3 94 (0.98, 證券/書券), 長 coeng4->zoeng2 82 (0.96, 外長/靈長類), 位 wai6->wai2 68, 名
  meng2->ming4 64, 重 cung5->cung4 61, 片 pin3->pin2 57, 樣 joeng6->joeng2 57.
- About 2.3 points of the remaining error is the limit of any word-level table here (majority reading per word on the test set itself =
  2.28% with ToJyutping as the base): speaker habits, meaning beyond the word (行 haang4/hang4), recogniser noise.

## Evidence and its limits

- **Heard readings** = run22 (wav2vec2bert-jyutping) in `tmp/new_dataset_survey/final_clean_5-25s_v23_jyutping.parquet`; the 49,031 rejoin_r8
  clips have none and are not used. Aligned to the v39 text by edit distance against each character's candidate readings (rime-cantonese
  chars dict + ToJyutping `get_jyutping_candidates`); a token is used only when both neighbours match exactly ("anchored", ~76%).
- run22 was trained on ToJyutping-derived labels, so it can lean towards ToJyutping: its agreement with a reading that is ToJyutping's own is
  weak evidence against a `colloquial.py` decision (hence "hand rules win"), and a table rule is strongest where it contradicts ToJyutping itself.
- Earlier ear checks (wav2vec2bert-jyutping `char_reading_check.py`): the recogniser matches the ear on clearly different readings (成
  sing4/seng4 10/10, 正 7/10) and is near chance on the merger-like ones (呢 ne1/ni1/nei1, 嚟 lai4/lei4, 你 n/l, 國 gw/g). Hence: **no rules
  for 呢 嚟 誒 你 國**, and no rule ever swaps merger partners.
- **Blind ear check of this table: http://10.0.0.50:8820/** (LAN; `python3 -m http.server 8820 --bind 10.0.0.50 --directory
  ~/projects/qwen3asr-analysis/readings/ear`): 30 held-out tokens where a rule changed the reading (one per change kind, one per recording) +
  6 controls (no change; decoy = another reading of the char). Options in random order, the rule's not marked. Score the page's Copy output
  with `python make_ear_page.py score <tsv>` (prints rule / front end / both / neither per card).
- **Ear check result (maintainer, 2026-12-06, `ear/verdicts.tsv`).** With hand rules winning (recommended): 23 of the 28 valid cards are
  still changed, and the ear picked the **rule's reading on 20, the front end's on 3 (87%)**. The protection removed 5 cards: 返, 下, 轉
  (ear = `colloquial.py`) and 無, 房 (ear = the table; see "colloquial.py decisions: ear check 2" below, where both are now fixed in `colloquial.py`). The original scoring, table over everything:
  of the 28 valid rule cards (cards 30 and 31 dropped: text errors),
  the ear picked the **rule's reading 22, the front end's 6** (79%, Wilson 95% CI 61-90%). Controls: 5 of 6 the front end's reading, 1 "both
  OK", none the decoy, so the listening is reliable. The recogniser matched the ear on 24 of 28.
  - The 6 misses: three rules wrong for that context while the recogniser had heard it right (上埋網 soeng5, 畫皮 waak6, 超重 cung5: a
    bigram rule fired outside the word it was learned from), three where the recogniser itself was wrong on a tone and the rule followed
    it (返返嚟 faan1, 睇下 haa5, 轉弱 zyun3).
  - Net (hand rules winning, the recommended setting): where the table changes a reading the ear picked it on 20 of 23 cards (87%) and the
    front end on 3, so wiring it in should be a clear gain (0.55 points of the polyphone readings, 3.80% -> 3.25%). Tightening (share >= 0.95,
    word keys only) was tested and is not recommended, see "Result".

## Files (`tmp/g2p_audio/`)

| file | what |
|---|---|
| `rules_all.tsv` (md5 f9a709d28fd32fef2da40243894203d1) | the table, from all clips. Columns: `key` (2-8 chars), `off`, `char`, `reading` ("-" = abstain, see below), `c` / `n` (majority count / tokens), `groups` (recordings), `src` (`word` = a rime-cantonese word, `bigram` = char + next or prev + char), `dist` (top 3 heard readings), `share` |
| `audio_overrides.py` | stdlib-only loader and apply logic. `AudioOverrides(path, min_share=0, word_only=False)`; `.apply_words(words, raw, colloq)` for the front end (per-word reading lists in, per-word lists out, characters `colloquial.py` changed left alone); `.apply(text, [(offset, reading)], protected)` -> changes. ASCII punctuation is looked up as full-width |
| `variants.tsv` | 301 speaker-dependent words (FREE, distinct readings, same-recording agreement well above chance): e.g. 結構/機構 gau3/kau3, 監測 caak1/cak1, 使用 sai2/si2/si5, 嘅話 waa2/waa6. NOT applied; candidates for "both readings OK" (ASR) or a per-voice choice (TTS) |
| `eval_change_types.tsv` | per change kind (hand rules win): tokens, agreement with the audio, an example, in the held-out test |
| `label_errors_from_ear.tsv` | label errors the maintainer heard during the ear check, for the dataset-correction user-fix list: 662-80487_03536 樣做所 -> 釀造所 (heard joeng6 zou6), 837-251992_21596 五邑認恢復 -> 噉因應恢復 and 肖榮恆 -> 施榮恆 (both cards left out of the score); plus two unheard copies of the same broadcasts (662-78029_02604 釀造所, 916-251991_19803 施榮恆). 1843-234784_03563#04 噉樣做所以 is correct, not a fix. **Applied** as set 7 (`+userfix`) of v39 revision 8 |
| `eval_frontend.parquet` | the held-out test, token by token, re-run 2026-12-08 with the new `colloquial.py` (the run before it: `eval_frontend_before_20261208.parquet`): `fe` (front end), `raw` (ToJyutping without `colloquial.py`), `colloq` (`colloquial.py` changed it), `ov_table` / `ov_protect` / `ov_protect+share95` / `ov_protect+word` (reading under each variant), `heard`, `text_seen` (clip text also in a train recording), `ctx`. Two older columns remain: `fe_ov` = `ov_table` and `changed` = (`ov_table` != `fe`), i.e. the first version (table over `colloquial.py`, not recommended); for the recommended setting use `ov_protect` |

Rule thresholds: >= 20 tokens, >= 5 recordings, majority >= 90%. **Lookup:** the longest key covering the character wins; at equal length
a `word` key beats a `bigram` key; same-rank keys that disagree -> no rule. **Abstain ("-"):** a rime word with enough evidence but no clear
majority (e.g. 要求 jiu1 86%) blocks the bigram rules under it; without this 就要 (jiu3) fired inside 就要求 and was wrong 88% of the time.
**Punctuation:** 1,490 keys contain full-width punctuation (e.g. the large rule 㗎，). The text `g2p` sees has been through `clean_text`, which
turns full-width ，。？！ into ASCII, so the loader maps `, . ? ! ; : ( )` to full-width before lookup (same length, offsets unchanged). The 40 keys with
`、` cannot fire when wired: `clean_text` turns 、 into `,` too, which the loader reads as ， (the rules for ， then also fire after a 、; negligible).

## How to wire it (proposal, not done)

- **Two places, the same three lines.** `jyutvoice/text/cantonese/g2p.py::g2p` (lines ~114-116) and `readings.py::default_jyutping`
  (line ~32, "built as g2p() builds them", used by data builders through `jyutping_with_overrides`) both do `get_jyutping` per word then
  `colloquial.apply`. Both must get the table, or builders and inference give the model different phones. In each:
  ```python
  raw = [get_jyutping(w) for w in words]
  colloq = colloquial.apply(words, raw) if colloquial.COLLOQUIAL_READINGS else raw
  if AUDIO_READINGS:                      # one switch, read by both places
      colloq = audio_overrides.apply_words(words, raw, colloq)
  ```
  (`apply_words` leaves every character whose reading `colloquial.py` changed exactly as `colloquial.py` set it; keys are literal strings
  over the joined words, so pydips' boundaries are not used.) Load the table once at import, behind a switch like `COLLOQUIAL_READINGS`, so
  training builders and inference turn it on together.
- **Hand rules win** (measured above): the table only fills in where `colloquial.py` has no opinion. When the maintainer wants the table's
  reading on a character `colloquial.py` covers, change `colloquial.py`.
- Regression set: `tmp/chang_probe/cases.tsv` + `traps.tsv` (長), and the `g2p_fix` list in qwen3asr-analysis `jyutvoice_patches/colloquial.py`.

## colloquial.py decisions: ear check 2 and the changes it led to (2026-12-08)

Ear check 1 left four `colloquial.py` decisions in doubt (the table reverted them). The audio cannot settle them: run22 agrees with the ear on only 26 of the
49 decided tokens. So the maintainer heard cards for them (`tmp/g2p_audio/ear_colloq/`: `build.py`, `picks.json`, answers `verdicts.tsv`; 128 cards prepared, 51 answered
before the maintainer ran out of time). The cards are in random order, so the 51 are a random sample, about 13 per character: tokens where `colloquial.py` changed
ToJyutping's reading, one per recording, whole clip played, readings in random order, which is `colloquial.py`'s not shown. Controls: the 2 answered were both right.

| char | `colloquial.py` reading | ear says `colloquial.py` is right | Wilson 95% | result |
|---|---|---|---|---|
| 返 | faan1 | 13 of 13 | 77-100% | keep |
| 下 | haa5 | 9 of 10 | 60-98% | keep |
| 無 | mou5 | 2 of 14 | 4-40% | rule 2 was wrong: **changed** |
| 轉 | zyun3 | 5 of 12 | 19-68% | mixed: not changed |

- **返, 下:** confirms "hand rules win"; the table's reverts of them were wrong (the table is only as good as the ToJyutping-trained recogniser on these).
- **無 (changed):** the old rule 2 read every lone 無 that was not in `LITERARY_WU` as mou5, but pydips cuts literary compounds apart (無 | 人機, 無 | 症狀, 無 | 線, 徒勞 | 無 | 功 ...).
  The ear heard mou4 on 12 of 14 (無性 無邊 無功 無與倫比 無人機 無理 無症狀 無以為繼 無線 無意 ...) and mou5 on 2 (無先例, 本無話可說); run22 hears mou5 on 11% of the 327
  tokens the rule changed in the held-out clips. Now: mou4 stays unless the next character, across segmentation cuts, is in `COLLOQUIAL_WU_NEXT` (無咁 無得 無咗 無嘢 無話 無錢 ...),
  and then it is mou5 (`LITERARY_WU` and the literary prefixes still keep mou4). This also fixes 無上 (card 24), so no `LITERARY_WU` entry was needed. On the 1,065 held-out 無 tokens the
  disagreement with the audio goes from 33.9% to 10.3% (raw ToJyutping 10.0%); 322 readings changed. Only 5 of the 327 old-rule tokens have a next character in
  `COLLOQUIAL_WU_NEXT` (1 heard mou5), so the whitelist keeps the rule's intent but has almost no support in this corpus, where a written 無 is nearly always mou4.
- **無品 and 無印良品 (maintainer, 2026-12-08):** 無品 (= 冇品, "no class") is mou5 and the brand 無印良品 is mou4. The first message said "mou3" for 無品, which is no reading of 無
  (ToJyutping lists mou4, mo4, mou5); the maintainer confirmed mou5 was meant. `無品` moved from `LITERARY_WU` (forced mou4) to a new `COLLOQUIAL_WU_WORDS`; 無印良品 was
  already mou4 in every segmentation (印 is not in `COLLOQUIAL_WU_NEXT`) and is now pinned by tests. Audio support is thin: run22 hears 無品 mou4 once and mou5 once, 無印 mou4 5 of 7.
- **房 (changed, rule 19):** pydips cuts 商品房 into 商品 | 房 and the lone-word rule fong2 fired (card 28: the ear heard fong4). Now the lone 房 stays fong4 right after 品 住 樓
  (`FONG4_BEFORE`: 商品房 住房 樓房), fong2 otherwise. Support: of the 43 lone 房 the rule changed, run22 hears fong2 on 72%, but 0 of 2 after 品 and 0 of 2 after 樓. 7 readings changed.
- **轉 (not changed):** the rule gives zyun3 to every lone 轉. The ear heard zyun3 for 漸轉 (2 of 2), 調返轉, 會轉回 and one 好轉, and zyun2 for 轉用 轉口 轉嫁 轉升 轉跌 and 2 of
  the 3 好轉 (the same sentence got zyun3 and zyun2 from different speakers). A candidate rule is "zyun3 only after 漸 or 返", from 3 of 3 cards; that is too little to apply.
- **Not decided:** 有無 at a clause end (previous character 有, 5 tokens, no evidence either way) now reads mou4 because no `COLLOQUIAL_WU_NEXT` character follows.
- **Tests:** `tests/test_colloquial.py` +47 cases (767 pass, 103 skipped). The 3 failures in `tests/test_jyutping_input.py` (word_pos / syllable labels) also fail on an unmodified HEAD.
- **Training consistency:** these change the phones the front end gives. Anything trained with `colloquial.py` on before 2026-12-08 saw mou5 for most of these 無 tokens while the audio says
  mou4; inference and data builders now agree with the audio. Rebuild phone targets with the new front end before the next training run.

## Reproduce (`~/projects/qwen3asr-analysis/readings/`, python = `~/anaconda3/bin/python`)

```
python build_targets.py                       # focus_chars.json (939 polyphones), clips_subset.parquet
python align_readings.py --out occ_all.parquet  # heard reading per polyphone occurrence (24.5M; ~20 min, numba, 11 workers)
python analyze_readings.py occ_all.parquet --out report   # chars.tsv / words.tsv: HARD / LEAN / FREE per (char, word), speaker test
python build_rules.py --split train --out rules_train.tsv ; python build_rules.py --split all --out rules_all.tsv --variants variants.tsv
PYTHONPATH=pydeps python eval_frontend.py --rules rules_train.tsv --n 20000 --out eval_frontend.parquet --workers 10   # ~6 min; prints all four variants, all clips and text-not-in-train
python make_ear_page.py pick|audio|page|score
```
`pydeps/` holds `pydips` (a declared JyutVoice requirement, missing from the anaconda base env), installed with `pip install --no-deps --target`.

**pydips gotcha:** `BertModel.cut_batch` defaults to `n_threads=8`. Ten worker processes = 80 threads on 12 cores and a real sentence took
~20 s instead of ~0.03 s. `eval_frontend.py` patches it to 1 thread per worker; any multi-process data builder that segments with pydips
needs the same.

## Related findings (from `report/words.tsv`)

- 長 is decided by the word (增長/局長/長者 zoeng2, 長期/長遠/延長 coeng4, all > 99%); ToJyutping alone reads 所長 coeng4 (`colloquial.py`
  already fixes it).
- 成 is sing4 in literary words (成為/成功/完成 > 99.5%); 成日 is seng4 79% with a recording effect (45 of 66 recordings > 90% seng4, 10 mostly
  sing4): a speaker habit; it is in `variants.tsv`.
- gau3/kau3 (構, 購) splits by recording almost categorically (結構: 37 of 73 recordings ~all gau3, 23 ~all kau3).
