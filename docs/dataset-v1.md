# Dataset behind v1

What the v1 weights were trained on, where each part lives, and what is known and not known about where it came from. "v1" is **set C** (`checkpoints/zjg_full/`,
`onnx_models_zjg_full/`, see [checkpoints.md](checkpoints.md)); its encoder is set B's, so the encoder's data is part of it. State checked on 2026-11-23. Row counts marked
*(checked)* were read from the files that day; the rest come from [training.md](training.md) or earlier notes and are marked as such.

**Not part of v1:** `speech-dataset-final` (the 9,715 h Cantonese set on Genkai, see [dataset-correction.md](dataset-correction.md)). Nothing in the v1 weights was trained on it
(a copy of it sits on winrex as `~/data/hf_final`; do not confuse the two).

## What each stage used

| stage | model | data (repeat count) | validation |
|---|---|---|---|
| 1 | text encoder (shared with set B), 15 epochs, warm start from the Cantonese-only encoder `checkpoints/init/yue_nobert_epoch009.ckpt` (trained earlier on the 260k-row Cantonese corpus) | 11,200 random Cantonese corpus rows (*checked*) + 59 MCE shards (11,193 clips, *checked*); labels corrected by `phone_override.json` | encoder 1.1542 |
| 2 | flow duration sampler, encoder frozen, pause-aware MAS (`pause_bonus` 10), 20 epochs | teacher rows x1 (5,979, *checked*) + MCE x2 + all zoengjyutgaai shards (69% of the rows) | sampler 1.4509 (epoch 19) |
| 3 | ProsodyCFM on cached frozen-encoder features, 60 epochs, EMA | caches: teacher x1, MCE x2, corpus x2, the four zoengjyutgaai parts x1 each (108,843 rows per epoch) | 0.1943 |

Recipe and commands: [training.md](training.md). The corpus row count of stage 3 is not recorded (the Cantonese-only best used 20,000 corpus rows; the Genkai copy
`corpus_noaudio` is 393 MB, its row count was not read).

## The sources

| source | what it is | size | licence / provenance |
|---|---|---|---|
| **Corpus** | Cantonese, English and Mandarin speech with CosyVoice2 `decoder_h` targets, x-vectors, word-segmented text | 447,428 rows / 478 h: yue 261,523 rows / 159.6 h, en 91,216 / 159.3 h, zh 94,689 / 159.3 h (counts from the 2026-10-21 check, not redone); v1 used Cantonese rows only | **Probably the Cantonese rows are `indiejoseph/tts20250516`**, the maintainer's own TTS-training corpus (261,524 clips per the `wav2vec2bert-jyutping` project; here 261,523 Cantonese rows, ids `yue_NNNNN`, written-Cantonese sentences of about 2 s). Found 2026-11-23 by comparing counts and column kinds; **not verified row by row**. If it holds, the audio is synthetic, and which TTS made it and under what licence is still not recorded. The English rows (ids like `EN_B00000_S00000_W000000`) and Mandarin rows: source unknown (not used by v1). No build log in the repo; built 2025-11-08 with `scripts/prepare_dataset*.py` |
| **MCE** (`AlienKevin/mixed_cantonese_and_english_speech`) | volunteers *reading* code-mixed scripts, 16 kHz; re-transcribed with the R8 ASR, clips kept when CER against the script <= 0.10 and 2-30 s | 14,051 clips / 34.9 h downloaded, **11,193 clips / 27.6 h kept** (*checked*), 10,707 with English, 46,677 English words | **No licence on the dataset card.** The docs say models derived from it are for internal use until this is settled. It is in all three stages |
| **zoengjyutgaai** (`CanCLID/zoengjyutgaai`) | one voice actor telling 三國演義, 水滸傳, 鹿鼎記 and a Mao Zedong biography; subtitle text, 48 kHz opus | 116,587 clips / 188 h at source; **63,810 clips / 137.0 h / 509 episodes** kept at 5-25 s | **CC0** (stated in training.md; the card was not re-read today) |
| **Teacher rows** | text + flow-encoder states of the speech tokens that the maintainer's Cantonese-fine-tuned CosyVoice2 LLM produced; **no audio** | 5,979 rows (*checked*) | Generated, not recorded. The sentence **text** comes from `scripts/build_teacher_pool.py`, which draws on the speech-dataset3 transcripts (conversational, talk-show and news speech transcribed by R8). Their origin and licence were not looked at here |

The rows also pass through third-party models: `decoder_h` comes from CosyVoice2's speech tokenizer and flow encoder, the speaker vector from CAMPPlus. Their licences were not
checked for this page.

## Where it lives

Machine-specific paths; the configs name the same places. Home directories are written `~`.

| what | where | size |
|---|---|---|
| corpus (full) | Genkai `~/jc/projects/JyutVoice/tmp/dataset_processed` (HF `save_to_disk`, 286 entries including cache files; the earlier note counted 278 shards, 138.6 GB, now 130 GB: not reconciled) | 130 GB |
| corpus, 11.2k Cantonese subset (stage 1) | this machine `~/data_local/yue_subset`; the script that makes such a subset, `make_yue_subset.py` (random rows, seed 0, from `dataset_yue`), is on winrex `~/data/`, not in the repo; that this copy came from it was not checked | 1.5 GB |
| corpus rows without audio (Genkai stage 2 / 3 runs) | Genkai `~/jc/projects/jyutvoice-zjg/data/corpus_noaudio` | 393 MB |
| MCE rows with audio | this machine `~/data_local/mce_ds/shards` (59 shards) and `shards_sil` (the same rows plus the `silence` column); winrex `~/data/mce_ds` (`shards`, `plan`, `cache`); raw download winrex `~/data/mce_raw` | 18 GB here, 6 GB winrex |
| MCE rows without audio | Genkai `~/jc/projects/jyutvoice-zjg/data/mce_noaudio` (59 shards) | 1.6 GB |
| teacher rows | this machine `~/data_local/teacher/rows_main`; Genkai `~/jc/projects/jyutvoice-zjg/data/teacher/rows_main` | 676 MB |
| zoengjyutgaai | Genkai `~/jc/projects/jyutvoice-zjg/data/zjg` (326 shards, plus `plan`, `cache`), raw in `zjg_raw`, smoke set in `zjg_smoke` | 30 GB, 6.3 GB raw |
| corrected labels | this machine `~/data_local/phone_override.json` | 606 KB |
| work tree of the Genkai stage 2 / 3 runs | Genkai `~/jc/projects/jyutvoice-zjg` (`code`, `ckpt/best_en`, `runs`, `logs`, `venv`) | - |

Row format and the datamodule: [training.md](training.md), "Row format". The local copies under `~/data_local` are what the stage 1 and the first (set B) runs read; the Genkai copies
are what the set C runs read. None of it is in git.

## Known properties and defects of the data

- **No code-mixed rows in the corpus** (no digits, no Latin letters in Cantonese/Mandarin rows). English-in-Cantonese comes only from MCE, which is 27.6 h of *read* speech by
  volunteers. This is why English phone timing and stress are thin (`Zoom`, `interview`, see [decisions-and-known-issues.md](decisions-and-known-issues.md)).
- **MCE text is the ASR transcript** (R8), filtered by CER against the script, not the script itself.
- **zoengjyutgaai is one speaker.** Every row has nearly the same x-vector, so the storytelling style can tie to that x-vector instead of to the text. Its transcripts are subtitle
  text, not checked against ASR. 142 clips appear twice and were left in. The validation split of every mix is a random 5% of the rows, not held-out episodes, so the validation
  loss cannot show memorisation of the stories.
- **Teacher rows carry the teacher's own readings:** it misreads about 11-12% of syllables on disfluent ASR text, the wavs were not kept, so rows cannot be filtered by a
  recogniser afterwards. They train durations only (`teacher_prior_weight: 0`) in stage 2; in stage 3 they are mixed with real rows (teacher-only ProsodyCFM costs pronunciation).
- **The corpus `phone` column predates later g2p changes** (note of 2026-10-17, not rechecked); `phone_override.json` corrects labels by row id.

## Open before a public release

1. Source and licence of the **corpus** (the largest part of the encoder's lineage): confirm it is `tts20250516` (compare ids and texts), then find which TTS system made the audio and its terms.
2. Licence of **MCE**: ask the dataset's author, or accept a research-only release, or retrain without it (costs English).
3. Origin and licence of the **speech-dataset3 transcripts** that the teacher sentence pool was drawn from.
4. Licences of CosyVoice2 (tokenizer, flow encoder, decoder, HiFT) and CAMPPlus, since the rows and the served decoder come from them.
5. This page names internal machines (Genkai, winrex) and home paths, like the other docs; scrub them together with the rest before the repository goes public.

## What was and was not checked on 2026-11-23

Checked live: row counts of `yue_subset` (11,200), `teacher/rows_main` (5,979), local MCE `shards` and `shards_sil` (59 shards, 11,193 rows each); existence and size of the Genkai
`jyutvoice-zjg/data` folders, the Genkai `dataset_processed` listing, winrex `~/data` and `~/data/mce_ds`, and the shard count of `zjg` (326). **Not checked:** row counts of the
Genkai corpus, `corpus_noaudio`, `mce_noaudio` and `zjg`; that the Genkai copies equal the local ones; any licence text.
