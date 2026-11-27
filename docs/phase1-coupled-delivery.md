# Phase 1: coupled duration / prosody samplers and a shared delivery latent (plan, 2026-11-26)

Status: **Phase 1 run 1 complete and parked (2026-11-26 HKT); `D-labels` remains the candidate.** Requested 2026-11-26 after set D ([training-set-d.md](training-set-d.md), section
"Next: Phase 1 handoff"). Every module change is opt-in: with the default arguments the modules build the same parameters
under the same names, so set C and set D checkpoints load strictly and sample the same numbers (a test checks this).

## 0. What it is meant to fix (measured, not assumed)

| problem | evidence | where |
|---|---|---|
| neighbouring tokens / frames do not interact while sampling | a +1 nudge to one token's noisy log-duration moves the others' velocity by 0.25% of its own; ProsodyCFM 0.03% | [duration-prosody-review.md](duration-prosody-review.md) T1 |
| ProsodyCFM's randomness is frame texture, not phrase contour | 25-frame moving-average spread ratio 0.23 (independent frames: 0.20) | same, T2 |
| pace comes from the x-vector, not the text | seed CV of length 3.4% vs voice 12.5% | same |
| the clip's delivery rides on the x-vector | set D: length spread across refs 7.4% (D-base) -> 4.6% (swap) -> 2.8% (relabel) | training-set-d.md |
| no speaker-independent home for "dramatic" delivery | the actor's style moves only with the actor's x-vector, and then timbre leaks (CAMPPlus to target 0.72 -> 0.50) | decisions-and-known-issues.md |

Not yet known, and the reason for Step 0: how much of a flat voice's flatness sits in the duration sampler, in ProsodyCFM, in the text encoder, or in
the frozen decoder; and whether ProsodyCFM needs a pitch-register input (`f0_ref`) once the x-vector leaves it.

## 1. Step 0: zero-training decoupling probe (done for D-base / D-swap; D-labels pending)

`scripts/probe_decoupling.py` (render / stats). `synthesise()` takes one x-vector per stage (`encoder_spk_embed`, `dp_spk_embed`, `prosody_spk_embed`,
`decoder_spk_embed`; tests in `tests/test_stage_spk.py`). Flat targets: `yue-low-2` (F0 sd 1.6 st over the clip) and `yue-high-2` (2.4 st; the
flatter of the two female playground voices, `yue-high-1` is 4.1 st); dramatic source: the actor's clip `actor_b` (4.9 st). 8 story sentences, same
seed everywhere. Conditions: style vector in DP only / DP + ProsodyCFM / encoder + DP + ProsodyCFM (decoder always on the target), each without and with
a decoder prompt (the target clip's mel + flow-encoder states), plus the actor voice itself. Models: D-base, D-swap (D-labels when it finishes).
Measures: length, pauses, rate, median F0, F0 sd and 10-90% range, energy sd, CAMPPlus similarity to target and to actor.

**Results (2026-11-26, D-base and D-swap; renders and tables on winrex2 `tmp/zjg_train/eval/probe_decoupling/run1`, `cross.log`).** F0 sd = sd of
semitones over voiced frames of one render, averaged over 8 sentences; the clips themselves: actor_b 4.91, yue-high-2 2.39, yue-low-2 1.62, yue-high-1 4.05.

| D-swap, decoder on the target unless stated | yue-high-2: length s / pauses s / F0 median / F0 sd / sim to target | yue-low-2: same |
|---|---|---|
| own | 7.98 / 0.82 / 25.2 / 2.54 / 0.75 | 8.94 / 1.64 / 13.7 / 2.05 / 0.75 |
| actor vector in DP | 8.19 / 1.09 / 25.1 / 2.46 / 0.76 | 8.59 / 1.42 / 14.0 / 2.21 / 0.74 |
| actor vector in DP + ProsodyCFM | 8.19 / 1.09 / 25.5 / 2.41 / 0.75 | 8.59 / 1.42 / 14.7 / 2.21 / 0.69 |
| actor vector in encoder + DP + ProsodyCFM | 8.35 / 1.58 / **14.8** / 3.20 / **0.46** | 8.35 / 1.58 / 14.9 / 2.22 / 0.62 |
| same + decoder prompt (target clip) | 8.35 / 1.58 / 26.2 / 2.41 / 0.77 | 8.35 / 1.58 / 14.6 / 2.38 / 0.72 |
| actor vector everywhere, decoder too (the actor) | 8.35 / 1.58 / 17.0 / **6.27** / 0.27 | same |

D-base shows the same pattern; in D-base the duration sampler follows the vector much more (yue-low-2 own 11.65 s with 2.52 s of pauses, actor vector in DP
9.86 s / 1.33 s); in D-swap that dependence is mostly gone (8.94 -> 8.59 s).

Cross resynthesis (no trained stage: the REAL flow-encoder states of a clip decoded with another voice's x-vector, `probe_decoupling.py cross`):

| features of | decoder voice | F0 sd | sim to actor / yue-high-2 / yue-low-2 / yue-high-1 |
|---|---|---|---|
| actor_b | actor_b | 5.00 | 0.82 / 0.29 / 0.08 / 0.30 |
| actor_b | yue-high-2 | 2.71 | 0.40 / 0.47 / 0.19 / 0.41 |
| actor_b | yue-low-2 | 2.59 | 0.34 / 0.31 / 0.58 / 0.34 |
| actor_b | yue-high-1 | 3.25 | 0.24 / 0.55 / 0.21 / 0.69 |
| yue-high-1 (lively clip, 4.05) | yue-high-1 | **2.65** | |
| yue-low-2 | yue-low-2 | 1.66 | |

(Register-mismatched pairs, e.g. female features with the actor's vector, give F0 sd 7-10 with octave jumps in the tracker: not used.)

Findings:
1. **Most of the pitch movement is decided by the frozen decoder's x-vector, not by the features we train.** With identical features (same seed, same
   trained stages), swapping only the decoder's vector moves F0 sd from 2.2-3.2 to 4.8-6.3 st. The actor's REAL features decoded with a flat voice keep
   only about half of the movement (5.0 -> 2.6-3.3 st), and a lively female clip resynthesised with its own features and vector drops from 4.05 to 2.65.
   So even perfect upstream features (what any DP / ProsodyCFM / `z_deliv` can at best produce) buy about 0.5 st of F0 sd for a flat voice.
2. **Pace and pauses are ours:** they are set by the duration sampler and follow its vector (strongly in D-base, weakly after the swap).
3. **Register lives in the text encoder's output:** the actor's vector in the encoder moves the female voice's median F0 by -10 st (25.2 -> 14.8) and
   drops similarity to 0.46; DP / ProsodyCFM move the median by at most 1 st. A decoder prompt of the target clip restores register and similarity
   (0.77) but also flattens slightly.
4. **`f0_ref`:** not needed for DP / ProsodyCFM (they do not carry register). It would be needed only if the x-vector is removed from the text encoder
   (set E), because the encoder is where register sits.

Consequence for the plan: a delivery latent in DP + ProsodyCFM can make pace, pauses and phrasing coherent and controllable (worth doing), but it
**cannot make a flat voice's pitch expressive** through the frozen decoder. Expressive pitch for a flat voice needs a decoder-side lever: a decoder
prompt from an expressive clip of the same voice, a style direction added to the decoder's x-vector (timbre leak to measure), or fine-tuning the flow
decoder (it is frozen by design; this would be a new decision).

Decision rules (written before the results):
- **Where delivery lives:** the stage whose swap moves rate / F0 spread toward the actor carries it. If DP + ProsodyCFM recover most of the encoder+DP+
  ProsodyCFM change, a delivery channel for those two stages (section 3) is enough; if the encoder is needed, the text encoder must change too (set E).
- **`f0_ref`:** if putting the actor's vector into ProsodyCFM shifts the female target's median F0 toward the actor's register (or drops CAMPPlus to
  target), ProsodyCFM uses the x-vector for register, and removing the x-vector needs a 1-d register input; if the median stays, no `f0_ref`.
- **Decoder prompt:** if the prompt restores target similarity under the swap, timbre leakage can be handled at the decoder.

## 1b. Scope after Step 0: Option B (maintainer decision, 2026-11-26)

- **Phase 1 = the duration side.** Coupled `FlowDurationPredictor` with channel norm, `pause_mask`, `clause_pos`, aux total-length L1,
  `spk_embed_dim=0`, and a small pace / pause latent (posterior from the target durations, text prior). ProsodyCFM gets only a light coupling
  (two narrow conv blocks, no attention). **Dropped for now:** `f0_ref` and the heavy pitch-expressiveness `z_deliv` (2d).
- **Expressive pitch: zero-training decoder levers first** (section 1c): a within-speaker style direction on the decoder x-vector, and an
  expressive-clip decoder prompt.
- **Decoder fine-tuning of the slow 10-step decoder stays parked.** If the zero-training levers leak timbre or stall, decoder expressiveness
  (speaker swap + F0 / energy or ProsodyCFM conditioning) goes into the planned fast 1-2 step IntMeanFlow decoder distillation
  (faster flow decoder item in [decisions-and-known-issues.md](decisions-and-known-issues.md)).
- No Phase 1 training until the D-labels evaluation and the section 1c probe are reported.

Implemented (tests in `tests/test_phase1_modules.py`, 19 tests; set D's D-base and D-swap duration checkpoints strict-load with the new code on winrex2):

| module | option | params | CPU, 4 threads, 10 steps |
|---|---|---|---|
| FlowDurationPredictor, set D | defaults | 2.41M | 7.0 ms / 120 tokens |
| FlowDurationPredictor, Phase 1 | `spk_embed_dim=0, norm="channel", velocity="coupled"` (3 conv + 1 RoPE attention at 128 ch), `pause_embed`, `clause_pos`, `latent_dim=4` | 2.68M | 27.8 ms |
| ProsodyCFM, set D | defaults | 3.63M | 21.2 ms / 10 s |
| ProsodyCFM, light coupling | `norm="channel", velocity="coupled"` (2 conv at 128 ch) | 3.78M | 35.6 ms |

The ONNX sampler wrapper (`FlowDurationSamplerWrapper`) exports the Phase 1 duration sampler with extra inputs `pause_mask`, `clause_pos`, `z_noise`
(z drawn from the text prior inside the graph); checked against PyTorch at a length it was not traced at. `onnx_synth` does not feed these inputs yet
(needed only once a Phase 1 model is trained).

## 1c. Zero-training decoder levers (2026-11-26, D-swap; winrex2 `eval/probe_decoupling/steer1`, `drama_dir.npz`)

`probe_decoupling.py direction` + `steer`. **Drama direction:** 5,554 of the actor's own clips (every 12th shard, 5-15 s), pyin F0 sd per clip; top
and bottom 20% (F0 sd >= 6.75 st, mean 7.90 / <= 3.93 st, mean 3.37); `delta = unit(mean(unit g_high) - mean(unit g_low))`. Same speaker on both
sides: the group means differ by 0.243 (a random split of the same clips: 0.015); projection on delta correlates +0.35 with F0 sd and +0.29 with
median F0 (high group 0.5 st higher). Control: the random-split direction. Decoder vector `unit(unit(g_target) + alpha * delta)`, every trained stage
on the target's own vector, same 8 story sentences and seeds as Step 0.

| target | condition | F0 median | F0 sd | 10-90% range | sim to target | sim to actor |
|---|---|---|---|---|---|---|
| yue-low-2 | alpha 0 | 13.8 | 1.92 | 4.84 | 0.75 | 0.07 |
| | drama 0.2 | 13.8 | 2.19 | 5.36 | 0.73 | 0.07 |
| | drama 0.4 | 13.7 | 2.41 | 5.28 | 0.71 | 0.09 |
| | random 0.4 | 13.3 | 2.05 | 5.19 | 0.72 | 0.08 |
| | drama 0.6 | 16.2 | 2.26 | 4.71 | 0.62 | 0.10 |
| | drama 0.8 | **23.3** | 3.22 | 7.34 | **0.48** | 0.12 |
| | random 0.8 | 14.3 | 3.00 | 7.44 | 0.63 | 0.11 |
| | drama 0.4 + prompt (own clip) | 13.7 | 1.83 | 4.62 | 0.82 | 0.12 |
| yue-high-2 | alpha 0 | 25.2 | 2.54 | 6.31 | 0.74 | 0.11 |
| | drama 0.2 / 0.4 / 0.6 / 0.8 | 25.2 | 2.35 / 2.24 / 2.49 / 2.59 | 6.00 / 5.74 / 5.54 / 5.39 | 0.70 / 0.66 / 0.61 / 0.56 | 0.13-0.16 |
| | random 0.4 / 0.8 | 24.9 / 24.8 | 2.43 / 2.51 | 6.08 / 6.09 | 0.71 / 0.66 | 0.11-0.12 |
| | drama 0.4 / 0.8 + prompt | 25.0 | 2.33 / 2.23 | 5.94 / 5.65 | 0.80 / 0.76 | 0.14-0.15 |

**Expressive-clip prompt on yue-high-1** (the lively clip, F0 sd 4.05): no prompt 3.34 st (sim 0.77); prompt = its own clip, 6 s 3.31 / whole 7 s 3.36
(sim 0.77 / 0.75): no lift. Prompt = the actor's clip with yue-high-1's vector: 4.77 st but median 25.0 -> 13.7 (the actor's register) and sim 0.36:
the voice becomes the actor.

Reading: **the zero-training levers stall.** The drama direction beats the random control only on yue-low-2 at alpha 0.2-0.4 (+0.3-0.5 st F0 sd,
random +0.13; 10-90% range barely differs from random), at a similarity cost of 0.02-0.04; at 0.6-0.8 the register jumps (median +2.4 / +9.5 st) and
similarity collapses. On yue-high-2 it does nothing for F0 sd while similarity drops 0.04-0.18. Similarity to the actor hardly rises (0.07 -> 0.09-0.12):
the cost is leaking away from the target, not toward the actor. A decoder prompt cancels the nudge (F0 sd back to or below alpha 0) while raising
similarity. The only lever that moves F0 sd a lot is another speaker's vector or prompt, which brings that speaker's register and timbre. Per the
Option B rule: decoder expressiveness goes to the IntMeanFlow decoder distillation (speaker swap + F0 / energy or ProsodyCFM conditioning), not to
these levers. Blind ear check of yue-low-2 (alpha 0 / drama 0.4 / random 0.4, 4 sentences): `tmp/listen_steer` (key `blind_key.json`). **Maintainer, 2026-11-26: cannot tell X / Y / Z apart, all very similar.** The +0.5 st
measured at alpha 0.4 is not audible: the drama direction is closed as a lever.

## 2. Module changes (implemented, backwards compatible; Option B scope)

### 2a. Shared: `ConvNeXt1DBlock(norm=...)`
`norm="group"` (default, today's `GroupNorm(1, C)`: normalises over channels AND time including padded frames, so a padded batch differs from
inference) or `norm="channel"`: LayerNorm over channels at each position (no dependence on padding or sequence length). Same parameter names
(`norm.weight`, `norm.bias`). `out_proj`'s norm is channel whenever `norm == "channel"` or `velocity == "coupled"` (a review fix: it used to stay GroupNorm
for `norm="channel"` with a pointwise velocity).

### 2b. `FlowDurationPredictor` (`flow_duration_predictor.py`)
- `velocity="pointwise"` (default) = set C / D. `velocity="coupled"`: `vel_in` (256 -> `vel_channels`, default **128**), `n_vel_layers` (default **3**) dilated
  ConvNeXt blocks (channel norm, mlp ratio 2), `n_vel_attn` (default **1**) RoPE self-attention layer (4 heads, masked), then `out_proj`. Runs at every ODE step;
  the static condition stack (`blocks`, width 256) runs once. 2.68M params, 27.8 ms / 120 tokens (full width: 40 ms, over budget).
- `spk_embed_dim=0`: no speaker input. `pause_embed`: embedding of the pause mask. `clause_pos`: sinusoidal features of `clause_position()` (position inside
  the clause between pause tokens). Both added to the condition, zero-initialised, so loading an old checkpoint with `strict=False` samples the same durations
  until trained. The pause mask is the datamodule / ONNX one (punctuation + the 3 edge tokens).
- `latent_dim` (default 0; Phase 1 run: **4**): per-utterance pace / pause latent. Posterior q(z | target log durations, pause flags) (two masked k=3 convs, pooled
  over speech and pause tokens separately); prior p(z | masked mean of the text states); both log variances clamped to [-8, 4]. KL(q || p) with free bits,
  `kl_weight`. z enters the condition through a zero-initialised projection; `latent_dropout` 0.15 gives a no-latent mode. At inference z comes from the prior
  (`z_temperature`) or is given (`dp_z` in `synthesise`).
- `aux_total_weight`: L1 between the log total length of the one-step estimate `w1 = clamp(w_t + (1 - t) v, -4, 7)` (masked logsumexp, -1e9 fill) and the target
  log total, weighted by t. Rows whose condition was dropped for CFG are left out of it (they cannot know the length).
- `compute_loss(..., latent="posterior" | "prior")`: validation with z from the prior is what inference does.
- ONNX: `FlowDurationSamplerWrapper` exports it with extra inputs `pause_mask`, `clause_pos`, `z_noise` (z from the in-graph prior). `onnx_synth` does not feed
  them yet; needed only when a Phase 1 model is trained.

### 2c. `ProsodyCFM` (`prosody_cfm.py`): light coupling only
`velocity="coupled"`: `vel_in` (256 -> 128) and `n_vel_blocks` (default **2**) ConvNeXt blocks (channel norm) at every step; 3.78M params, 35.6 ms / 10 s.
**No attention, no `f0_ref`** (Step 0: DP / ProsodyCFM do not carry register; heavy pitch work moves to the decoder side).
`residual=True` already exists (generate `decoder_h - mu_y`); with it `prosody_strength` 1.0 is the natural setting.

### 2d. Dropped for now: heavy `z_deliv`
The speaker-normalised delivery posterior and `ProsodyPrior` that fed both stages (and the pitch-expressiveness training) are out of scope after Step 0 and the
two failed decoder levers (section 1c). The duration latent above is the small version.

## 3. Duration training on the caches

`scripts/train_duration_cache.py` trains the duration sampler from the stage-3 caches (per row: `x`, `dur`, `ids`, `spk`): no MAS rerun, no text front end.
The pause mask and clause position are rebuilt from `ids` for **every** row (the Lightning stage-2 path only has a pause mask on teacher rows).
- **First run's data = set D stage 2's mix, to keep the architecture unconfounded:** teacher x1, MCE x2, zjg0-3 x1 each (`--repeat 1 2 1 1 1 1`), **no
  `cache_corpus`** (stage 2 never trained the duration sampler on it: it lacks silence flags, so no pause bonus). Compare against D-labels' / D-swap's own
  duration sampler, which was trained on the same rows.
- Validation is reported with z from the posterior and, for latent models, from the text prior; **the checkpoint is selected on the prior one** (inference).
- Pace: `pace_stats` reports sampled / real length and pause time both as raw `sum(exp(logw))` (what the aux loss and cumulative rounding see) and with
  per-token `ceil` (synthesise's default), at the shipped temperatures (0.3 speech / 1.0 pauses).
- Phase 1 configuration to run: `{"spk_embed_dim": 0, "norm": "channel", "velocity": "coupled", "pause_embed": true, "clause_pos": true, "latent_dim": 4,
  "aux_total_weight": 0.1, "kl_weight": 0.01, "cfg_dropout": 0.0}`. **`cfg_dropout` 0.0** (inference uses no guidance, and a dropped row has no length
  information); the aux loss also skips dropped rows if someone sets it above 0.
- ProsodyCFM's light coupling is trained by the existing `scripts/train_prosody_cfm.py` (new model arguments), after the duration run is read.

## 4. Cost (measured; budget)

| module | params | CPU 4 threads, 10 steps | budget |
|---|---|---|---|
| duration sampler, set D | 2.41M | 7.0 ms / 120 tokens | |
| duration sampler, Phase 1 | 2.68M (+0.27M) | 27.8 ms | <= 30 ms, +1.5M |
| ProsodyCFM, set D | 3.63M | 21.2 ms / 10 s | |
| ProsodyCFM, light coupling | 3.78M (+0.15M) | 35.6 ms | <= 85 ms, +1.5M |

Both are small beside the frozen flow decoder's cost per utterance. Reported with every trained variant (maintainer rule: params + CPU latency).

## 5. Gates (before anything is called better; duration side)

On the set D harness ([training-set-d.md](training-set-d.md)) against D-labels' duration sampler (or D-swap's if D-labels loses):
1. run22 SER and the e/i probe: no regression beyond noise.
2. Reference sensitivity: within-voice length / pause spread not worse; between-voice spread kept.
3. Coupling: T1 coupling well above 0.25% (the pointwise sampler's); the sentence-level length spread (seed CV) not larger.
4. Pace bias: raw-sum length at `length_scale` 1.0 within 3% of the data's own pace (and report the ceil figure); pause time within 10%.
5. Latent use: z drawn from the prior changes pace and pause time in a text-appropriate way (sampled length spread across z > 0, pause time follows
   punctuation); z from the posterior of a real clip reproduces that clip's length and pause time better than the prior does (it carries information).
6. **Duration / phrasing / pause gate (replaces the F0-sd criterion, which the frozen decoder caps):** sampled pause time at each punctuation class and
   per-clause length against the data; CAMPPlus similarity to the target unchanged (the duration sampler has no x-vector, so it must stay within 0.01).
7. The maintainer's blind naturalness check at matched pace. Only this decides "sounds better".

## 6. Order of work

1. Done: Step 0, D-labels evaluation, decoder levers (section 1c), modules 2a-2c with tests, cache trainer, and review-fix pass (`cfg_dropout` / aux masking, clamps, `post_net` masking, prior validation, raw / ceil pace, `out_proj` norm, stage-2 data mix).
2. Done: First real duration run on the set D stage-2 mix + cache gates + harness eval + 34-item blind listening verdict (section 7).
3. **Decision (2026-11-26 HKT): Phase 1 parked.** Run 1 did not beat D-labels on phrasing or long-sentence naturalness; `ProsodyCFM` light coupling and `onnx_synth` wiring are deferred. Next tracks: move `D-labels` toward deployment readiness, and plan the fast IntMeanFlow flow-decoder distillation (`spk_swap` + F0/energy or `ProsodyCFM` conditioning) to unlock flat-voice pitch expressiveness and CPU speed together.

## 7. First Phase 1 duration run: results (2026-11-26, winrex2)

Run: `scripts/train_duration_cache.py` on `runs/caches_lblonly` with the set D stage-2 mix (teacher x1, MCE x2, zjg0-3 x1, no corpus), config of section 3
(`spk_embed_dim 0`, channel norm, coupled 3 conv + 1 attention at 128 ch, pause / clause inputs, `latent_dim 4`, aux total 0.1, KL 0.01, `cfg_dropout 0`), 20 epochs, batch 64, lr 3e-4, one GPU,
about 80 s per epoch. Outputs `runs/dur_phase1/duration_best.pt` (epoch 19, EMA). Training loss 0.488 (flow 0.481, aux total 0.053, KL 0.23 = the free-bit floor 0.2 + 0.03); validation with z from
the prior 0.5071. (The Lightning val loss of the set D sampler, 1.4922, is a different quantity.)

**Cache gates** (`scripts/eval_duration_gates.py`; 6 caches x up to 400 validation rows, length scale 1.0, temperatures 0.3 / 1.0, 8 draws; `eval/p1_gates.json`). Set D = D-labels' sampler (x-vector input):

| measure | set D (D-labels) | Phase 1 | reading |
|---|---|---|---|
| sampled / real length, raw sum (what cumulative rounding, i.e. the ONNX / API path, sees) | 0.849 | **0.874** | both far below 1 (gate 4 fails for both; the ceil path below passes) |
| sampled / real length, per-token ceil (`synthesise` default) | 0.984 | **1.000** | within 3%: gate 4 passes |
| sampled / real pause time, raw / ceil | 0.974 / 1.026 | 0.974 / 1.037 | within 10% |
| pause time by mark (sampled / real): `,` / `.` / `?` / `!` / edge | 1.016 / 0.947 / 0.776 / 0.843 / 0.899 | 1.006 / 0.934 / **0.845 / 0.930** / 0.914 | `?` and `!` better, others equal |
| corr with real: total length / pause time / per-clause length | 0.931 / 0.572 / 0.947 | 0.916 / 0.533 / 0.936 | slightly worse |
| seed CV of total length (sentence-level spread) | 6.3% | 8.0% | larger (z from the prior is included) |
| x-vector sensitivity of total length (CV across 4 other vectors, same noise, cached `x` fixed) | 2.7% | 0 (no direct `g` input) | direct `g` only; see end-to-end gate 2 below |
| coupling: nudge one token's noisy log duration +1, others' velocity change / its own | 0.9% (the GroupNorm leak of a pointwise net) | **2.1%** | weak: 2.3x, not "well above" |
| latent: length CV / pause sd across z from the prior | n/a | 6.6% / 5.9 frames | z does move pace and pauses |
| latent: \|log(sampled / real length)\| z from the clip's posterior vs the prior; pause error | n/a | 0.145 vs 0.165; 0.263 vs 0.277 | posterior only slightly better: z carries little information |

Reading, before any audio: the coupled sampler with a latent **matches the set D sampler within noise and is not better** on the cache gates: marginally better pause time after `?` / `!`, a 2.5-point smaller
raw-length bias, but slightly lower correlations with the real durations, a larger sentence-level spread, a weak measured coupling (2.1%) and a latent that sits at the KL floor (most of its effect is random
spread, not information about the clip). The raw-length bias (0.85-0.87 for both) is not something the architecture changed; the likely cause is the temperature-0.3 sampling of a log-duration (the median sits below the mean of a skewed
distribution; not yet tested at temperature 1.0), and it is consistent with the API needing `LENGTH_SCALE` above 1.

**Harness renders** (Phase 1 sampler + D-labels' encoder, ProsodyCFM and decoder; model `p1`; `eval/refsens_ref_p1`, `ei_probe_p1`, scoring with run22 on winrex):

| | D-labels | Phase 1 duration | note |
|---|---|---|---|
| speech time per sentence at length scale 1.1 | 3.79 s | 3.998 s | Phase 1 is 5.5% slower; matched length scale **1.0835** gives 3.936 s (D-labels at 1.143: 3.938 s) |
| run22 SER, 20 sentences (no tone), length scale 1.1 | 8.00% (4.52%) | **7.38% (4.02%)** | pace not matched |
| run22 SER at matched pace (D-labels 1.143, Phase 1 1.0835) | 7.89% (4.42%) | **7.49% (4.10%)** | the fair comparison: 0.4 points |
| e/i probe SER; label e heard i / i heard e | 6.18%; 39 / 5 | 5.69%; 42 / 7 | e/i errors unchanged (the encoder and labels are the same) |
| length spread across refs, same voice (gate 2) | 4.3% | **5.5%** | worse (by speaker: `corpus_141` 6.3% vs 3.2%, `corpus_120` 6.5% vs 4.4%, `mce_9` / `zjg_0` equal) |
| length spread between voices | 11.6% | 13.2% | larger |
| pause spread across refs / median F0 spread across refs | 0.073 s / 1.63 st | 0.078 s / 1.61 st | unchanged |

Gate summary (section 5): 1 pass (no regression; SER 0.4-0.6 points lower, which is not an e/i effect). 2 **fail**: removing the x-vector from the sampler did not reduce clip-to-clip length spread; it grew,
because the sampler's input `x` (the text encoder's states) still carries the reference's speaker information and the coupled sampler with attention is more sensitive to it than the pointwise one. 3 **fail** (coupling
2.1%, seed CV larger). 4 pass on the ceil path, fail on the raw path (same as set D). 5 partial (z moves pace and pauses; barely informative). 6 not better (equal, `?` / `!` pauses closer to the data);
similarity to the target was not measured (the sampler has no x-vector, and the decoder input is unchanged). 7 **heard (2026-11-26 HKT)**: see "Listening verdict" below.

Likely reasons (hypotheses, not tested):
- **End-to-end gate 2 (`4.3% -> 5.5%`):** frozen `TextEncoder` states `x` still carry the clip's x-vector, and `prior_net(mean(x))` + RoPE self-attention amplified that upstream leak.
- **Posterior collapse (`KL 0.23` vs `0.20` floor):** `latent_proj` and `prior_net` were zero-initialised while `kl_weight=0.01` ran from step 0 with no warmup (zero flow gradient into `post_net` at step 0), so KL collapsed `q -> p` onto the free-bit floor; sampling `z` at `z_temperature=1.0` then added ~6.6% uninformative random pace jitter (hurting long-sentence naturalness).
- **Weak coupling (`2.1%`):** 4 full-width 256-ch static context blocks (`2.1M`) still ran before `w_t` while the coupled velocity net was a narrow 128-ch add-on (`0.27M`), so `cond` already explained most of the duration mean.
- **Raw-sum bias (`0.874`):** Jensen's inequality from log-duration sampling at `temperature=0.3` (`E[exp(X)]` shrinks as variance shrinks), which full-variance `aux_total` during training cannot cancel.
- **SER (`7.89% -> 7.49%` at matched pace):** pace explains the shrink from `0.6` to `0.4` points; the remaining `0.4` points at matched pace is unexplained (possibly fewer overly-short phones or `ChannelNorm`).

### Listening verdict (`tmp/listen_p1`, 34 items, the maintainer's answers decoded with `blind_key.json`, 2026-11-26 HKT)

Phase 1 duration (p1) against D-labels (lblonly, matched pace). Small sample: read as direction, not as a test.

| Part | Question | D-labels | Phase 1 | same / both |
|---|---|---|---|---|
| A (10 items, same voice, two reference clips) | the two clips sound more alike | 1 | 4 | 5 |
| A | more natural | 4 | 3 | 3 |
| B (12 e/i probe sentences) | reads every word right | 1 (item 14: p1 misread 平) | 0 | 11 both |
| C (12 long sentences) | more natural | 5 | 1 | 6 |
| C | better phrasing / pauses | 2 | 3 | 7 |

Reading: no phrasing gain (7 of 12 the same, 3 against 2), which is what Phase 1 was for. Long-sentence naturalness favours D-labels (5 against 1; all four of the `corpus_141` items that were not "same" went to
D-labels). The one point for Phase 1 is reference consistency in part A (4 against 1), which fits the sampler having no x-vector input, but gate 2 (section 5) measured the opposite in length spread, so it is not
a settled effect. **Decision (2026-11-26 HKT): Phase 1 is parked** — run 1 is not a candidate to replace `D-labels`, and rather than tuning `kl_weight` / `latent_dim` in a run 2, move `D-labels` toward deployment readiness and focus the next research effort on the fast IntMeanFlow flow-decoder distillation (`spk_swap` + F0/energy or `ProsodyCFM` conditioning).

Found while listening (not a Phase 1 effect, both systems share it): in item 33, `咁我哋仲可以返屋企嗎？`, the front end reads the clause-initial connective 咁 ("then, in that case") as gam3; it is gam2.
See "咁 as the connective" in [decisions-and-known-issues.md](decisions-and-known-issues.md).
