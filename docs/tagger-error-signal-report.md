# Can part-of-speech tags and word lists find ASR text errors? (report, 2026-12-15)

Status: exploratory, measurement only (sections 1 to 7; last update 2026-12-15, after the Votee rarity run). Nothing here changed the dataset. Files: `tmp/ws_group_detect/v69_mt8_tag10/`
(`prereg_v69.md` holds the rules, written before each run; `result_run1.txt`, `result_run2.txt`, `fixes_classified.parquet`).

## 1. The idea

The maintainer's proposal: tag each transcript (mt8: word segmentation, POS, named entities), turn it into a logical
structure, and look for structure that cannot happen. Example: if 偽 is tagged as a pronoun, that is impossible, so the
transcript has an error. Relations between tags (a verb without an object, a noun slot holding a non-word) should show
structure problems. The structure would go to Lean (`~/orca/projects/nlp/lean/GaakziKG` on blackbox2). Later refinements:
the tagger fixes structural / non-sense errors, not entity names; rare words should be spotted with n-grams; and a
homophone that makes sense in the sentence is the hard case.

## 2. What was tested and what happened

| # | Test | Data | Result |
|---|---|---|---|
| 1 | mt8 tags on 10 clips | 10 clips from the v68 audit set (one is 偽元 for 藝員) | 6 of 10 wrong spans get a confident, ordinary tag (偽元 NOUN, 朝江 NOUN, 中端 NOUN, 應成 VERB, 立下 ADV). 3 of 10 break the word into pieces (互港, 節度市, 北區一大). Entities are unreliable (聖經 tagged PER, 關中隆西 tagged LOC). |
| 2 | GaakziKG (Lean) on the clips | 2 sentences through `scripts/clause_ast.py` | The clause builder returned clauses with no subject and nonsense predicates (涼, 使, 關), so there were no edges for Lean to check. The project is built for Wikipedia-style text about one named subject and 48 fixed relations. |
| 3 | Paired test, wrong vs fixed text | 310 known errors (v54, same-length fix), tables from 30,000 other clips | see 2.1 |
| 4 | Is 偽元 nonsense or rare? | all 1,085,601 clips | 偽元 occurs 9 times in 6 clips, 偽員 never. 偽 is a productive prefix (偽軍, 偽政權, 偽元帥), so 偽元 is rare but well formed. |
| 5 | What kind of error is it? | the 310 known errors, then 23,569 audited edits (v40 to v43) | see 2.2 |
| 6 | Lexicon plus rarity detector | 78,483-word list, 310 pairs, 30,000 clips | see 2.3 |
| 7 | Rarity with Votee document frequency | 6.7M-document index, 310 pairs, 2,000 clips | see section 7 |

### 2.1 Paired tag test (310 known errors)

Reference tables came from mt8 tags of 30,000 random v42 clips. Cut-offs were fixed in `prereg_v69.md` before any result.
Window: words within 3 characters of the span (run 1) or words overlapping the span only (run 2, a stated second run).

| Check | Wrong text flagged (run 1 / run 2) | Fixed text flagged (control) |
|---|---|---|
| A word tagged with a POS it almost never has (P < 0.02, word seen 20 or more times) | 24 / 20 | 8 / 6 |
| A rare word (seen under 3 times) | 216 / 191 | 199 / 172 |
| Fragmented single-character content words | 133 / 74 | 132 / 69 |
| A rare POS-to-POS transition (under 20) | 0 / 0 | 0 / 0 |
| Any of the four | 269 / 241 | 252 / 208 |

Reading: the impossible-POS idea is real but small, about 6 to 8% of the errors, with a control rate of about 2%.
The other checks do not separate wrong from fixed text. The tagger assigns a plausible tag to a wrong word because it
tags from context, so a wrong word seldom looks impossible. The transition table was too dense to flag anything.
An earlier test (v52, December) had already found that adding mt8 tags as features to the detector gives nothing.

### 2.2 What kind of error is it

Wrong form = a real word if it is in the lexicon (project list, 73,589 words) or seen 20 or more times in the 30,000
clips; non-word/rare if absent and seen under 3 times. Sound compared per character with the first Jyutping reading.

| | 310 known errors (blind raters) | 10,135 unique audited pairs | 23,569 audited edits |
|---|---|---|---|
| Wrong form not in lexicon and rare | 236 (76%) | 8,935 (88%) | 21,320 (90%) |
| Wrong form a real word | 41 (13%) | 657 (6%) | 852 (4%) |
| Exact homophone of the fix | 99 (32%) | 4,065 (40%) | 10,789 (46%) |
| Same syllables, tone differs | 53 (17%) | 2,225 (22%) | 4,583 (19%) |
| One syllable differs | 134 (43%) | 3,333 (33%) | 6,994 (30%) |
| **Real word and homophone ("sense-only")** | **19 (6%)** | **373 (3.7%)** | **534 (2.3%)** |

The audited fixes were found by BiQwen2 or a proposer and passed the judges, so they favour errors that look wrong.
The blind-rater column has no such filter, so about 6% is the better estimate for sense-only errors (real word that
sounds like the fix). v42 is almost entirely rare strings (propagation needs three or more characters).
"Not in the lexicon" is an upper bound for non-words: names and compounds are also absent.

### 2.3 Lexicon plus rarity detector

Flag = mt8 word of two or more Han characters, not in the union lexicon (project list plus words.hk and Wiktionary,
78,483 words), seen under 3 times in the 30,000 clips.

| | Wrong text flagged | Fixed text flagged |
|---|---|---|
| All words | 178 of 310 (57%) | 136 of 310 (44%) |
| Names (PROPN) excluded | 116 of 310 (37%) | 75 of 310 (24%) |

On ordinary clips 43% (names excluded) to 53% carry a flag, 0.75 to 1.06 flags per clip. By type, names excluded:
word errors 99 of 203, names 13 of 97, particles 1 of 5. Valid words such as 保就業, 毒駕, 夫子自道, 立嗣 and 諫官 are
flagged because the list is small.

## 3. Conclusions

1. Tags do not catch most errors. Rarity from the Votee index is the best cheap vote found here, and still low recall. About 90% of applied fixes were rare or unknown forms, but the tagger accepts them
   as ordinary words. Impossible-POS violations cover about 6 to 8%, with few false alarms. That is a cheap extra vote
   beside BiQwen2, not a detector.
2. Lean is not needed. The checks that work are a table lookup. GaakziKG's rules (one birthplace, cycles, date order,
   number conflicts) do not fire on misspelled names and words, and its clause builder produced nothing from spoken
   history, news or sermon text. The maintainer agreed (2026-12-15).
3. Three error types need different tools:
   - structural / word-class errors: tags (small share);
   - rare or unknown forms (the large majority): rarity against a large text index. The Votee index (section 7) is
     precise (about 87% of discriminating flags are right at T = 5) but finds only 10 to 24% of the known errors;
   - sense-only homophones (about 6%): invisible to structure, rarity and sound; they need meaning (clef judge, an LLM).
4. Names stay open-class: tagger entity labels carry no correctness signal and mt8 labels wrong words as names.
5. The heard sound is the missing evidence for rare-but-valid words. For 偽元 the heard syllables `ngai6 jyun4` match
   藝員; a sound-versus-written comparison, with the sound guard already used for v43, is the check that applies.

## 4. Limits of this work

- One run per setting; the second window setting is stated as a second run. No cut-off was tuned on the results.
- The 310 known errors are a single sample (v54); numbers have wide intervals (for example 19 of 310 is 6%, roughly 4 to 9%).
- The lexicon proxy for "real word" is coarse in both directions.
- Section 7 counts one document frequency per word as mt8 segments it; a word split differently in the index would be missed. Overlap with BiQwen2 was not measured.
- Only the Lean checks already in GaakziKG were looked at; no new Lean rules were written.
- Section 2.3 used a 30,000-clip table and a small lexicon. It is NOT the n-gram rarity work done earlier (section 6).

## 5. Open next steps (none started)

- Overlap of the Votee rarity flags (section 7) with BiQwen2 on the 310 known errors: does the union beat BiQwen2 alone?
- Rarity on the audited pairs (10,135) is not informative: those were found partly by rarity.
- Add the impossible-POS check as one more feature next to BiQwen2 and measure the union on the v54 sample.
- Test structure rules between tags (verb without object, noun slot) on the same 310 pairs, if wanted.

## 6. Earlier n-gram work that this report had missed (found 2026-12-15, after the maintainer's pointer)

- `ngrams.duckdb` lives on the Votee VM at `/data/shared/votee-search/lexicon/ngrams.duckdb` (74 MB). Its metadata window
  is 2026-12-08 to 2026-12-15 over 157,619 documents. Tables: `ngrams` (669,024 rows: string, n, count, document
  frequency, PMI) and `ngram_scores` (609,859 rows, adds boundary entropy and a word score). Strings are in simplified
  characters (搭车). It is one week of text, so about the same scale as the word lists above, not a large clean table.
- The large source is the Votee OpenSearch index (document frequency by phrase count, VM `ssh -p 2223`, helper
  `~/vdf_remote.py` on the VM). It was already used on 2026-11-16/17 for the class-1 pipeline "ASR nonsense = Votee n-gram
  rarity + loose sound key + BERT gain" (`tmp/entities/c1`, `docs/dataset-correction.md` section 14): as a lone window
  detector it gave 1 right vs 5 false alarms on good clips; the combined rule (BERT gain >= 15 AND n-gram gain >= 15) passed
  audit 10 at 145/150 (lower bound 0.924) and was merged into the dataset as note `+c1` (25,498 windows).
- So rarity plus sound plus a context model has already been tried, it works only as a combined rule, and the
  clips it flagged are already fixed in the current layer. Anything new from rarity has to be measured on the errors
  that are left, not on the 310 known errors.

## 7. Rarity with Votee document frequency (run 2026-12-15, `prereg_v69.md` part 5)

Words = mt8 words of two or more Han characters, df = documents containing the phrase in the Votee OpenSearch index
(6,736,136 documents, queried through `~/vdf_remote.py`, text converted to simplified). Flag = df below T. 11,371 unique
words queried (310 pairs plus 2,000 random clips). The 310 pairs come from the v54 sample, which was drawn after the
c1 rule was merged, so these errors are ones that rule did not remove. T = 2, 5 and 20 were fixed before running.

| T | Names | Wrong text flagged | Fixed text flagged | Clips with a flag | Flags per clip |
|---|---|---|---|---|---|
| 2 | included | 45 (15%) | 11 (4%) | 12% | 0.17 |
| 2 | excluded | 24 (8%) | 6 (2%) | 8% | 0.11 |
| 5 | included | 55 (18%) | 15 (5%) | 14% | 0.21 |
| 5 | excluded | 31 (10%) | 8 (3%) | 9% | 0.13 |
| 20 | included | 75 (24%) | 29 (9%) | 20% | 0.32 |
| 20 | excluded | 46 (15%) | 17 (5%) | 13% | 0.20 |

At T = 5 with names included, 47 errors are flagged only on the wrong text and 7 only on the fixed text. By type: names
22 of 97, words 32 of 203. Examples flagged only on the wrong text: 否譯, 劫竊, 假賜, 利賜, 邏驟, 話兒街, 疫世, 輸打贏腰,
偽然而止. Flagged only on the fixed text: 受蘊, 凌風草, 纖微.

Reading: the Votee counts are far more selective than the 78k-word list (section 2.3: 24% flag rate on fixed text vs 3 to
5% here), so the flags are mostly right when they fire (about 87% of the flags that differ between the two texts). Recall
is low, 10 to 24% of the known errors. The detector finds names as well when names are not excluded (22 of 97), because
the right names are well known to the index. It does not see sense-only errors. It is a cheap, precise,
low-recall vote; whether it adds to BiQwen2 is not yet measured.
