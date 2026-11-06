# Evaluation: what exists, what it can tell, what it cannot

There is no single score. Quality is judged from several partial instruments plus the maintainer's ears. The first rule: **state what you measured.** ASR numbers say words are
*recognised*; they cannot say a voice sounds natural, an accent is right, or stress is on the right syllable.

## Standard loop

1. Render the same sentences with every system you compare, **same speaker, same reference clip, same seeds** (`scripts/synth_compare.py`; it writes `results.jsonl` + `wavs/`).
2. Score the renders (below). Compare against the previous best on the *same* sentences.
3. Build a listening page (`scripts/make_listening_page.py --synth-dir <dir> [--blind]`, where `--blind` hides model names; `scripts/build_listen_page.py --out ... --scores ... --models ...` is the
   variant that shows scores next to the audio) and let the maintainer listen. They decide mixes.

```bash
# render (PyTorch pipeline: full decoder + flow sampler + ProsodyCFM, with the speaker's clip as decoder prompt)
python scripts/synth_compare.py --out tmp/new --dataset-dir <dataset_yue> --config configs/synth_flowdp.yaml --prompt \
    --dp-temperature 0.3 --dp-pause-temperature 1.0 --prosody-ckpt <prosody_cfm_best.pt> --length-scale 1.1 \
    --model "new=<checkpoint.ckpt>:0@cumulative"
# code-mixed set (text already normalised and segmented, no pydips needed):  add  --sentences scripts/synth_sentences_mixed.txt --segmentation given --no-text-normalize
```

`synth_compare.py` options that matter: `--model name=ckpt:bert_dim[@ceil|round|cumulative][!noblank]` (repeatable), `--match-teacher/--prompts-meta` (the teacher's voices),
`--prompt` (clip as decoder prompt), `--prosody-*`, `--dp-*`, `--length-scale`, `--segmentation {pydips,clause,char,given}`, `--seed`. Every model must be fed the same input.

## Instruments

| question | tool | needs | numbers worth knowing |
|---|---|---|---|
| Are English words in code-mixed sentences intelligible? | `scripts/eval_mixed_asr.py --out <synth dir> --base-url <ASR endpoint>` on `scripts/synth_sentences_mixed.txt` (20 code-mixed + 4 pure-Cantonese controls, 2 voices) | a Qwen3-ASR-compatible endpoint, no forced language | per utterance: share of English words (>= 2 letters) found in the transcript, CER of the Chinese characters. **Controls must not get worse.** Before English training: 47% English words, CER 20.3%. After: 97-99%, CER 1.5-2.4%, controls 4.2% both |
| Does the audio say the syllables the model was given? | `scripts/score_synth_readings.py --synth-dir <dir> [--referee-dir <teacher renders>]` | a Jyutping recogniser (separate project) | columns: raw SER; **adjusted** (ignores the filler 誒 and the equivalences nei5/lei5, ni1/nei1: `--ignore-ref`, `--equiv`); **referee-agreed** (only syllables the teacher's own render also said as g2p intended). Use referee-agreed as the TTS-fault metric |
| Is the pacing right? | `scripts/length_vs_teacher.py --teacher <teacher_render.py output dir> --student name=<synth_compare output dir>` (repeatable) | teacher renders of the same sentences (`scripts/teacher_render.py`) | median length ratio vs teacher, std of log ratio, share within +-20%, mean length |
| Are pauses right? | `scripts/pause_stats.py --name <label> --manifest <jsonl of {wav, text}> --audio-root <dir>` (or `--dataset-dir` for corpus rows) | audio | internal pauses >= 0.15 s / >= 0.3 s per clip, median and p90 pause length, vs commas in the text |
| Is the pitch alive? | `scripts/f0_stats.py --synth-dir <dir>` (pyin, semitones) | audio | spread, range, slope, phrase decline, liveliness, reset after pauses. **Voice confounds it** (the same model over five speakers spans spread 2.4-4.9 st): compare the same voice only |
| Does it sound like the reference speaker? | `scripts/spk_sim.py` | audio, CAMPPlus, optionally SpeechBrain ECAPA | CAMPPlus is the conditioning model (circular, flatters); ECAPA is independent. Real different speakers: CAMPPlus 0.13, ECAPA 0.16; the model's same-speaker: 0.78 / 0.58 without a clip prompt, 0.82 / 0.67 with one |
| Does the frame-level model restore detail? | `scripts/diag_mu_smoothing.py`, `scripts/eval_prosody_cfm.py` | cached rows | R2, temporal std ratio, frame-to-frame delta ratio vs real `decoder_h`; good samples have ratios near 1.0 (the encoder mean's are 0.85-0.9) |
| Where do durations go wrong? | `diag_duration.py` (total length), `diag_duration_tokens.py` (phones vs blanks vs punctuation), `diag_token_durations.py` (one sentence), `diag_english_durations.py`, `diag_pause_alignment.py` (alignment bonus sweep) | cached rows / checkpoints | each script's docstring has its usage |
| Is a system better by ear? | listening pages | the maintainer | the only judge of naturalness, accent and stress |

## Reference numbers (2026-10-21, 60 held-out conversational Cantonese sentences, one reference clip, flow sampler T 0.3/1.0, cumulative)

| system | SER | adjusted | referee-agreed | length ratio vs teacher (median) | within 20% |
|---|---|---|---|---|---|
| encoder mean (no ProsodyCFM) | 4.14% | 2.87% | 1.44% | - | - |
| Cantonese-only best (flow sampler ep19 + ProsodyCFM mix1, noise 0.5) | 4.67% | 3.48% | 1.53% | 0.968 | 98% |
| English-capable pipeline (sampler 018 + new ProsodyCFM) | 5.73% | 4.50% | 1.95% | 0.903 | 92% |
| same with `--length-scale 1.1` | 5.52% | 4.30% | 2.18% | 0.992 | 97% |

So the English work costs about +0.8-1.0 point of *adjusted* Cantonese SER (about 20 syllables of 2,462). The old regression duration predictor with `ceil` rounding: ratio 1.216, only 43%
within 20%. Teacher renders themselves misread about 11-12% of syllables on these disfluent ASR sentences (it picks its own readings), so teacher SER is not comparable.
ONNX-path check (24 mixed sentences x 2 voices): English words 97%, CER 2.4%, controls 4.2% (PyTorch path 97% / 1.8% / 4.2%).

### Trained with the zoengjyutgaai storytelling corpus (2026-10-24; evaluated, not deployed)

In this section "deployed" means set B, which the API served until 2026-10-24 (the `full` pair has been served since, see [checkpoints.md](checkpoints.md)). Same 60 sentences, same reference clip, same seeds, PyTorch CPU path (`full` = stage 2 and stage 3 trained with all 63,810 zoengjyutgaai clips, `bal` = with half of them; recipe in
[training.md](training.md)). Compare rows **at the same pace** (syllables per second), because a faster render makes more recogniser errors on its own:

| sampler | ProsodyCFM | `--length-scale` | SER | adjusted | referee-agreed | syllables/s | length ratio | within 20% |
|---|---|---|---|---|---|---|---|---|
| deployed (018) | deployed | 1.1 | 5.52% | 4.30% | 2.18% | 4.23 | 0.992 | 97% |
| deployed (018) | `full` | 1.1 | 5.36% | 3.98% | 2.04% | 4.23 | 0.992 | 97% |
| `full` | deployed | 1.1 | 6.26% | 5.08% | 2.97% | 4.84 | 0.861 | 83% |
| `full` | deployed | 1.25 | 4.87% | 3.60% | 1.81% | 4.26 | 0.978 | 97% |
| `full` | `full` | 1.1 | 5.93% | 4.79% | 2.65% | 4.84 | 0.861 | 83% |
| **`full`** | **`full`** | **1.25** | **4.71%** | **3.48%** | **1.67%** | 4.26 | 0.978 | 97% |
| `bal` | deployed | 1.1 | 5.32% | 4.05% | 2.09% | 4.33 | 0.969 | 97% |
| `bal` | `bal` | 1.1 | 5.81% | 4.59% | 2.46% | 4.33 | 0.969 | 97% |

Code-mixed set (24 sentences x 2 voices, `eval_mixed_asr.py`; English words recognised / Chinese CER / controls CER): deployed at 1.0 97% / 1.8% / 4.2%, deployed at 1.1 97% / 1.8% / 4.2%,
`full` pair at 1.0 97% / 1.6% / 4.2%, **`full` pair at 1.25 99% / 1.0% / 4.2%**, `bal` pair at 1.0 96% / 2.3% / 4.2%. Pitch (`f0_stats.py`, same voice): spread 3.95 (deployed) vs 4.06
(`full`, 1.25) semitones, phrase decline 3.00 vs 3.22, reset 2.50 vs 2.63, liveliness 0.12 both; pauses >= 0.15 s per clip 1.33 vs 1.65, >= 0.3 s 0.23 both (the teacher: 0.73 and 0.10, so both students pause more than the teacher on this conversational text, `full` more than deployed; possibly the storytelling pausing leaking in).

Reading it: with this reference clip (clip 1) and these conversational sentences the `full` sampler speaks **about 14% faster** than the deployed one at the same `length-scale`; at a length
scale of 1.25 it matches the teacher's pace and then scores 0.8 points better on adjusted SER than the deployed model (about 18 syllables of 2,154; single renders, and run-to-run noise is about 5 syllables) and as well as the Cantonese-only best (3.48% / 1.53%). Most of the gain comes from
the **sampler**, not the ProsodyCFM (deployed sampler + new ProsodyCFM: 3.98% against 4.30%, within noise). The `bal` pair is not better than the deployed one. **None of this says the
storytelling style helps naturalness, sentiment, or other voices**: those are judged by ear (a blind page of 5 voices x 18 sentences was built for that, 2026-10-24). A model trained mostly
on one speaker can tie the style to that speaker's x-vector.

**The pace difference is not general: it depends on the reference clip.** The API takes only the clip's x-vector, and that vector feeds the encoder, the duration sampler and ProsodyCFM, so the
clip is a prosody control as well as the voice. Same text, same seed, only the clip changed: the deployed model's mean length over 18 sentences is 5.00 s for the actor's clip a and 6.56 s for
Common Voice lower voice 1 (31% apart); the `full`/deployed length ratio at the same length scale is 0.99 over five voices, but 0.88 for lower voice 1, 0.96 to 1.02 for the two higher voices and
actor clip b, and 1.18 for actor clip a. So a `length_scale` of 1.25 is right for clip 1 only. With a fixed x-vector (the same clip, text and seed) every voice gets the same durations: in a style
swap test (the actor's clip b in the acoustic stages, a target voice in the decoder) all four target voices came out the same length. The same swap shows that the decoder's voice leaks:
CAMPPlus similarity of the render to the target's own clip falls and to the actor's clip rises (see [decisions-and-known-issues.md](decisions-and-known-issues.md)).

## Pitfalls that have already cost time

- **Compare like with like.** An early listening page rendered the student with one speaker and no decoder prompt while the teacher used four prompt voices: they were never in the same voice.
  Since then: `--match-teacher` or one shared reference clip for every system, and check that the served page is the one you just built (a stale server once served an old page).
- **Sampler run-to-run variance** (length ratio 0.865-1.024 across four identical-recipe trainings) means a single trained sampler proves little; decide on several seeds or held-out lengths.
- **Use the real segmenter** (`pydips`) for anything about readings; a stand-in biased a whole study.
- **The recogniser has its own tone mergers and coin-flip particles** (呢 ne1/nei1/ni1, 嚟 lei4/lai4; 3/6, 4/6, 2/5 tone mergers): a unanimous "heard" is not acoustic truth.
- **A float WAV read as int16 is not scaled the same way** (`soundfile.read(dtype="int16")` on a FLOAT file): comparing a float WAV to a PCM16 one this way produces enormous bogus differences.
  Compare float to float, or quantise both identically.
- Pure-Cantonese controls must stay put whenever English or any front-end change is made; the English work changed nothing on them in ASR but moved adjusted SER by about one point on
  conversational text.
- ASR scoring needs the ASR endpoint, which lives on a GPU host the maintainer controls, not in this repo; the render steps run anywhere. Do not hammer a shared production endpoint:
  low concurrency only.

## Tests

`python -m pytest tests --deselect tests/test_number_utils.py -q -p no:warnings` (279 pass, 16 skip without pydips/real WeTextProcessing; with them more run). What is covered:
`test_onnx_export.py` (graphs vs PyTorch, numpy steps vs torch, mutation-checked), `test_api.py` (text splitting, clip handling, cache, endpoints against a stub service, config security), `test_playground.py` (the playground proxy against a stub API: settings whitelist, key handling, dialogue turns, streaming, error mapping; mutation-checked),
`test_text_processor.py`, `test_code_mixed.py`, `test_english_stress.py`, `test_bert_*`, `test_pause_alignment.py`, `test_prosody_train.py`, `test_teacher_rows.py`,
`test_datamodule_mix.py`, `test_dur_weight.py`, `test_correct_readings.py`, `test_build_sd3.py`, `test_model_fixes.py`, `test_flow_prosody.py`. Tests whose names say "real g2p" or need the WeTextProcessing
fork skip on machines without those packages. Several tests were checked by mutation (break the code, see the test fail): keep doing that for new tests.
