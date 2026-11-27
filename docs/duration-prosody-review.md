# Review of the duration and prosody stages (2026-11-11)

Scope: `FlowDurationPredictor` (the duration sampler) and `ProsodyCFM`, as shipped in set C (`checkpoints/zjg_full/`), read against the code and probed on the trained weights, then compared with how
recent TTS systems do the same job (section "Modern systems", filled from the web research of the same day). Nothing was trained and no deployed file was changed.
Probe scripts (CPU, PyTorch fp32, git-ignored): `tmp/review/probe.py` (T1, T2), `probe2.py` (T4), `probe3.py` (T5), `probe4.py` (T6), results in `tmp/review/probe*_results.json`.

Caveats that apply to every number below: 2 to 4 voices (`zoeng`, `yue-low-1`, plus `yue-high-1` and `demo-1` where stated), 3 to 6 Cantonese sentences of `scripts/synth_sentences_yue.txt`, no digits (WeTextProcessing is not
installed on the development machine), PyTorch weights rather than the ONNX graphs. Feature statistics are **not** perception: only listening decides whether a change sounds better.

## 1. What the two stages are

- **Duration sampler** (2.4M): a conv stack turns the encoder states, the speaker vector and the position into a condition `cond` (B, 256, T); the flow-matching velocity net is
  `out_proj(dur_in_proj(w_t) + cond + time_emb(t))`, with `out_proj = GroupNorm(1,C) -> GELU -> 1x1 conv`.
- **ProsodyCFM** (3.6M): the same shape at 50 Hz. `extract_cond` runs six ConvNeXt blocks on `mu_proj(mu_y) + text_proj(h) + tau + dur (+ speaker)`; `forward_velocity` is
  `out_proj(target_proj(h_t) + cond + time_emb(t))`.

In both, **the noisy state `w_t` / `h_t` never passes through the context layers**: it enters through a 1x1 projection and is added to a condition that was computed without it.

## 2. Findings (measured on the shipped weights)

### F1. Each token and each frame is sampled independently (confirmed, not just read from the code)

| probe | result |
|---|---|
| T1, duration sampler: add +1 to one token's noisy log-duration, look at the velocity of the other tokens | own velocity moves 1.245; the other tokens' by 3.1e-3 on average (0.25% of it), at most 2.9e-2 |
| T1, ProsodyCFM: add +1 to all 80 channels of one frame | own velocity 1.355; the other frames' 4.7e-4 on average (0.03%), at most 9.4e-4 |

The residual coupling is only the global statistics of `GroupNorm(1, C)`. So given the text, the durations and the speaker, **every token's duration and every frame's detail is an independent draw**: the
velocity field is a fixed one-dimensional map `Phi(z_i; cond_i)` of that position's own noise value. Consequences, measured:

- **T5, utterance pace is chosen by the speaker vector, not by sampling.** Seed-to-seed spread of the total length (20 seeds, 6 sentences, 4 voices, shipped temperatures 0.3 phones / 1.0 pauses): coefficient of variation **3.4%**;
  voice-to-voice spread of the mean length **12.5%**. With every token at temperature 1.0: 6.8% against 10.6%. Independent draws average out over the tokens of a sentence, so the sampler cannot say "this take is a bit faster";
  only the x-vector can. This is the mechanism behind the known problem "prosody and pace follow the reference, not the text" ([semantic-prosody.md](semantic-prosody.md) B).
- **T5, phrase-level prosody across seeds is almost deterministic.** For ProsodyCFM (temperature 0.5, 8 seeds, same durations) the seed-to-seed std of the features is 0.057 per frame but only 0.013 for the 25-frame (0.5 s)
  moving average: a ratio of **0.23, where fully independent frames would give 1/sqrt(25) = 0.20**. The seed-to-seed spread at phrase level is 7% of the contour the sentence has. All the randomness is texture; the
  contour (phrase decline, emphasis, overall liveliness) is whatever the text, durations and speaker fix.
- **T4, why the split temperatures exist.** Lag-1 autocorrelation of the high-passed `decoder_h` (a moving average of 9 frames removed), mean over channels: real clips (7, CosyVoice2 flow encoder on real audio) 0.529,
  frame-to-frame |delta| 0.171; ProsodyCFM at temperature 0.5: 0.538 / 0.147 (texture matches, as the 2026-10 listening choice found); at **1.0: 0.365 / 0.197** (whiter and rougher than real); at 0: 0.599 / 0.128.
  With independent draws one knob (temperature) sets both how much the output varies and how rough it is, so any more variation costs roughness, and for durations a single temperature "either kills pauses or garbles phones"
  (decisions table). The 0.3 / 1.0 split per token class in the duration sampler is a patch for the same cause.

### F2. Because the maps are pointwise, correlated noise is a free fix to try (T6, zero training, not yet listened to)

If `output_i = Phi(z_i; cond_i)`, then `z` may be correlated across positions without changing any marginal. Tested by replacing the independent noise with `z = sqrt(rho) * shared + sqrt(1-rho) * independent` (unit
variance for every `rho`, so each position's marginal is the one the model learned):

| stage | noise | result |
|---|---|---|
| duration sampler (shared draw per sentence) | rho 0 / 0.3 / 0.6 / 0.9 | utterance-length seed spread **3.9 / 10.1 / 13.7 / 16.4%**; per-token log-duration spread across seeds about the same (0.133 to 0.168, 24 seeds) |
| ProsodyCFM (smooth in time, correlation length 50 frames, per channel) | rho 0 / 0.5 / 0.8 / 0.95 | phrase-level seed spread **7 / 19 / 23 / 25%** of the sentence's own contour; std over time 0.354 -> 0.351; lag-1 0.534 -> 0.591; \|delta\| 0.151 -> 0.134 (a little smoother) |
| for scale: same text, durations and noise, four different x-vectors | | std of the 25-frame average across voices 0.027, against 0.013 (rho 0) and 0.049 (rho 0.95) across seeds |

So coherent seed-to-seed variation of the size the speaker vector produces (about 10 to 16% in pace, a phrase-level contour change larger than the difference between four voices) is available **without retraining and
without exporting anything**: both ONNX graphs take `noise` as an input and `OnnxAcousticModel.synthesise` takes a `randn` callable. What it is **not**: a fix for expressiveness following the text (the extra variation is random);
it is a substrate for one: the shared / smooth part of the noise is a low-dimensional delivery latent that already exists. Open and untested: whether those takes sound natural (the feature statistics say nothing),
whether intelligibility holds (R8 CER within 0.3 points), and whether the shift stays on the decoder's input distribution at high rho. This works only while the nets stay pointwise: a retrained model that couples the noisy state (R2) loses the
trick, and gains a learned version of it.

### F3. `GroupNorm(1, C)` normalises over time, so the output depends on how much padding the input has (T2)

Same input, same noise, padded with masked zeros to 1.5x / 3x / 8x length: mean |change| of the sampled log-durations 0.021 / 0.041 / 0.057 against a seed-to-seed spread of 0.122 (17 / 34 / 46%), total length shifts by 1 to 4 frames;
for ProsodyCFM the change is 0.022 / 0.066 / 0.153 against a seed-to-seed spread of 0.066 and a total prosody correction (output minus `mu_y`) of 0.115, i.e. **at 3x padding it equals a different noise draw, at 8x it is larger than the whole correction**.
Today this is mostly harmless: `scripts/train_prosody_cfm.py` batches by length (`length_batches`), so training sees almost no padding, like inference; the duration sampler is trained through the Lightning datamodule with random
batches, so it sees padding it never meets at inference (the effect there is 17 to 46% of its noise). It becomes a real hazard if ProsodyCFM is ever trained on random batches or jointly with other stages (plan D), or batched at inference. Fix: a
masked norm (statistics over valid positions only) or `LayerNorm` over channels, which has no dependence on length.

### F4. Smaller points (read from the code, not measured)

- `cfg_dropout` 0.15 zeroes the whole condition in training while inference runs with `cfg_scale` 0 (both stages), so 15% of the updates train a branch that is never used. It becomes useful only if guidance is adopted
  (plan B3 b proposes guidance on the semantic condition).
- The duration target is the MAS alignment on `decoder_h`, which comes from 25 Hz speech tokens upsampled to 50 Hz, so a boundary is only known to about 2 frames; blank tokens (half of all tokens) get a "duration" of
  1 to 2 frames from the same alignment. Whether this limits the sampler was not measured.
- Order of sampling is right (durations first, frames given durations); the plan D proposal keeps it.

## 3. Recommendations (ordered; none started)

| # | what | cost | decides |
|---|---|---|---|
| R1 | **Correlated noise at inference** (F2): `randn` callables for the duration and prosody noise with parameters `rho_dur` and `rho_pros`; no export, no training. Render the same sentences at rho 0 / 0.5 / 0.9 for listening, R8 CER, and the phrase-spread statistic | hours | whether coherent takes sound natural; whether the existing models already hold a usable delivery latent. **Result (5.4): the duration half gives a tempo knob (length spread 3.9 to 12.0%, equal to the voice spread); the prosody half only moves level and brightness, not pitch; listening pending** |
| R2 | **Let the velocity nets see the noisy state**: duration sampler (2.4M, text rate) first, ProsodyCFM next (blocks on `[h_t, cond]`). Compute estimate for ProsodyCFM: one pass is about 1.6 GFLOP per 5 s (6 blocks, 256 channels), so 10 steps is about 16 GFLOP against about 1.6 now; with a 1-step decoder (33 GFLOP) and HiFT (about 150 GFLOP per 5 s) that is about +7% of the call; 4 steps about +3% | one training run each | whether coupling beats R1 and removes the split temperatures |
| R3 | `GroupNorm` -> masked norm in both stages (F3), before any joint training | minutes | nothing: prerequisite for plan D |
| R4 | Use R1's shared noise as the baseline the delivery code (plan C) has to beat: a code that does not move the output more than a free shared noise vector adds nothing | small | whether C is worth building |
| R5 | Flow inversion as a reference encoder (idea, untested): integrating the ProsodyCFM ODE backwards from a real clip's `decoder_h` gives its per-frame noise, which is speaker-relative by construction (it says how unusual the frame is for that phone and speaker); smoothing it gives a delivery latent that could be applied to another text | a day | whether reference delivery can transfer without training and without leaking identity (see the 2026-10-24 style swap) |
| R6 | Give the duration net an explicit utterance-level **rate input** (a scalar or small latent; target = the clip's mean log-duration residual, posterior at training, prior or user value at inference) instead of letting the x-vector carry pace (sections 4.1 items 1 and 5: Cauliflow, DurFormer, Spark-TTS, VoXtream2) | one training run of a 2.4M model | whether "pace follows the voice" (12.5% vs 3.4%) is fixed at the source; also gives a clean speed control that does not stretch pauses blindly |
| R7 | Model pause **occurrence** (Bernoulli per boundary) separately from pause length, instead of the 0.3 / 1.0 temperature split (4.1 item 2: Cauliflow, MAGIC-TTS); cross-check the MAS pause targets against a second aligner | small to medium | whether the split temperatures can go |
| R8 | **Measure what the review found missing** before changing models: seed-to-seed diversity of one text (DS-WED-style), speech-rate and pause distance against forced alignment, pause precision / recall, emotion2vec cosine for delivery (sections 4.1 item 6 and 4.2 item 7). Log-F0 RMSE correlates only 0.30 with human prosody ratings | small | gives R1, R2 and R6 a metric that can see the defect; the current ASR / CAMPPlus scores cannot |
| R9 | Reference-weight knob and independent condition dropout (4.2 items 1 and 2: ReStyle-TTS decoupled CFG, DMP-TTS, CosyVoice 2 / 3): plan B3 b, which this review supports; use a different clip of the same speaker for the x-vector | one training run | whether delivery can be pulled towards the text at inference |
| R10 | **Copy CosyVoice 2: the x-vector goes only to the frozen decoder.** Take it out of the TextEncoder, the duration sampler and ProsodyCFM (today all three take it, `jyutvoice_tts.py:192,233,282`), or feed them a speaker-level vector / another clip's vector (plan B3 a/b). Pace then needs another anchor: an explicit rate scalar (R6), habitual rate taken from the reference as characters per second clipped to the training mean (5.1) plus a per-take offset (R1's shared noise or R11) | two small retrainings (2.4M, 3.6M) | the user's point 2: whether pace and delivery can come from sampling; first measure whether the x-vector's pace is speaker-habitual or clip-specific (5.4 probe P2) |
| R11 | **One small utterance-level latent z shared by the duration sampler and ProsodyCFM** (StyleTTS 2 / ProsodyFlow / ReaFlow-TTS pattern, 5.2): drawn once per utterance from a prior (3-layer denoiser or N(0,I)), added to both `cond` paths; the training posterior comes from the clip itself with a KL or bottleneck, and the speaker vector must not be able to supply it (R10). This is R1's shared noise made learned, and it makes duration and prosody jointly sampled by construction | one training run of both nets, a few hundred k parameters | the user's point 1, in the cheapest published form |
| R12 | **Timbre from the reference's real frames rather than a mean vector: the decoder prompt.** CosyVoice 2's flow takes the masked mel of the reference and the x-vector; `jyutvoice_tts.py` already has the branch (`prompt_feat`, `prompt_h`, `conds`) but the deployed ONNX path does not use it (`onnx_infer.py:133` passes `cond=zeros`; decisions doc, known-issues table: the prompt raises CAMPPlus similarity 0.78 -> 0.82 and ECAPA 0.58 -> 0.67 but needs the speech tokenizer and flow encoder at inference). The prompt region's `mu` comes from the reference's own speech tokens through the frozen flow encoder (the T4 probe did this for 7 clips) | no training; adds a speech-tokenizer pass per reference (cacheable per voice) and prompt frames to the decoder input | whether the similarity gain justifies the cost (the user's rule of 2026-11-10: report similarity per cost) |

## 4. Modern systems (web research of 2026-11-11)

Three research agents read the pages; I did **not** re-open the sources, so treat every row as "reported by the agent from the page it names" (READ = seen on the page, SNIPPET = search summary only; only READ items are listed).
arXiv ids and repo URLs are given so each claim can be checked. Numbers are the authors' own.

### 4.1 Duration and timing

| system (year) | duration / timing | pauses | rate control | source |
|---|---|---|---|---|
| F5-TTS, E2 TTS (2024) | no duration model: characters padded with filler to the mel length; total = reference frames + reference frames / reference bytes x generated bytes / speed; chunks under 10 bytes get speed x 0.3 | none, follows the reference | `speed`, `fix_duration` | 2410.06885, 2406.18009, SWivid/F5-TTS |
| ZipVoice (2025) | average upsampling d = floor(T/N) plus filler; total from the prompt's token ratio; without the upsampling WER goes 1.69 -> 20.19 | model decides; README: "occasionally long silence in the middle", `--remove-long-sil` | `--speed` | 2506.13053 |
| MaskGCT (2024) | flow-matching predictor of the **total** log-duration (12-layer transformer, 4 steps); GibbsTTS (2605.09386) says the released implementation uses a rule-based length ratio instead (not checked in the repo) | not discussed | total x 0.7-1.3 tested, lowest WER at 1.0 | 2409.00750 |
| DiTTo-TTS (2024), Seed-TTS DiT (2024) | total length only (cross-entropy predictor; fixed-length WER 6.81 vs predicted 5.58); Seed-TTS: an extra duration model "reduced naturalness", silence appears when stretched | model inserts silence itself | scale the total | 2406.11427, 2406.02430 |
| Voicebox (2023) | per-phone duration, regression or transformer flow matching (28M / 34M parameters), both **conditioned on context durations**; flow matching more diverse (ASR trained on the synthetic data: WER 3.1 vs 7.1) | not discussed | none | 2306.15687 |
| NaturalSpeech 3 (2024) | 6-layer transformer, discrete diffusion over phoneme durations with a duration prompt (removing it: WER 1.94 -> 2.83), itself **conditioned on phoneme-level prosody codes from an earlier diffusion** (chain: prosody, duration, frame prosody, content; without the prosody conditioning WER 1.94 -> 2.49, UTMOS 4.30 -> 4.11; section 5 round, page summary only) | not discussed | change the prompt | 2403.03100 |
| E1 TTS (2024) | regression of masked durations from context; **L1 on total duration beat a phone-level loss** | not discussed | total x 0.7-1.3 tolerated | 2409.09351 |
| VITS / VITS2 (2021, 2023) | stochastic duration predictor: a flow with dilated depth-separable convolutions over the noise sequence (so neighbouring durations are coupled), noise scale 0.8, MAS targets; VITS2 adds an adversarial predictor | not discussed | not in the paper | 2106.06103, 2307.16430 |
| StyleTTS 2 (2023); Matcha-TTS, Kokoro | per-phoneme duration probabilities (cap 50 frames) with style diffusion; Matcha deterministic log-MSE from MAS; Kokoro sum of sigmoids / speed, round, clamp >= 1 | none | style carries rate; `length_scale`; `speed` | 2306.07691, 2309.03199, hexgrad/kokoro |
| Cauliflow (Abbas et al., 2022) | stochastic normalising-flow durations; inputs phones, BERT, speaker and **rate parameters** | a separate BERT phrasing model; only about 2.5% of word boundaries are pauses and over 20% of pauses fall at unpunctuated boundaries | speech rate, pause rate, temperature (T = 0.7 chosen; T = 1.0 gave outliers: 99th-percentile error 34 vs 28 frames at 0.3) | 2206.14165 |
| Total-duration-aware MaskGIT (2024) | discrete durations conditioned on the total; FDD 0.206 vs flow matching 0.318 vs regression 0.403 | not discussed | 2x rate | 2406.04281 |
| DurFormer (2025) | Gaussian duration distribution with speed-level and scenario conditioning; mismatched prompt / target MAE 176.82 vs 266.28 for the length-ratio rule | not discussed | 5 speed levels | 2507.22612 |
| DMOSpeech 2 (2025) | categorical total length (300 bins x 100 ms), then GRPO: WER 3.750 -> 1.752 | not discussed | none | 2507.14988 |
| MAGIC-TTS (2026) | F5 backbone; per-token content duration and a **separate pause value** added to token embeddings; labels kept only where MFA and Stable-ts agree within 150 ms (dropping the filter: content error 10.56 -> 15.93 ms) | explicit per-token pause; rare failure: a requested pause absorbed by a nearby one | per-token timing track, optional via dropout | 2604.21164 |
| PFluxTTS (2026) | hybrid of explicit durations (2-layer CNN) and alignment-free, blended over steps; says explicit predictors give "overly smoothed, low-variance durations" | not discussed | none | 2602.04160 |
| IndexTTS2 (2025), VoiceStar (2025) | embedding of the target token count (dropped 30% of the time; token error at most 0.067%); VoiceStar: progress-based RoPE against a target length, speed perturbation of the prompt | none found / silence token | total tokens (`duration_factor` 0.5-2.0 in the repo) | 2506.21619, 2505.19462 |
| CosyVoice 2/3, Spark-TTS (2024-25) | EOS-terminated token stream; Spark predicts syllables/s as a token first | data side only: punctuation relabelled by pause thresholds (>= 300 ms add a comma, <= 50 ms remove), `[breath]` | instruction "fast/slow"; 5 levels or integer syllables/s | 2412.10117, 2505.17589, 2503.01710 |
| Fish S2, Drama 3, MOSS-TTS v1.5 (2026) | S2: none in the paper; Drama 3 `[audio tokens: N]` (N frames); MOSS `tokens=N` | `(break)` / `(long-break)`, `[pause]`, `[pause 3.2s]` as text tags | `<slow>`; via the token count | 2603.08823, 2610.18010, 2603.18090 |
| VoXtream2 (2026) | autoregressive duration tokens; a per-utterance duration histogram matched to a target syllables/s | punctuation excluded from timing; no control | dynamic syllables/s, 2-5 reliable | 2603.13518 |

Not found: any paper comparing independent and correlated flow-matching durations, and Higgs Audio / MiMo-Audio duration documentation. A Tacit-TTS "duration correlation" evaluation was seen as a snippet only.

What it says about this repository:

1. **Nobody else samples durations from a pointwise velocity net.** Others let tokens interact (Voicebox, NaturalSpeech 3, VITS's convolutional flow, iterative masking, E1's context regression) or give the net an utterance-level rate input (Cauliflow speech and pause rate, DurFormer speed level,
   Spark syllables/s, VoXtream2 duration state). F1 puts ours with the systems that rely on the speaker vector for everything global; the nearest fixes are a rate scalar or latent fed to the velocity net, or R1's shared noise.
2. **Pause occurrence and pause length may be two decisions.** Cauliflow models phrasing separately (pauses are rare and often unpunctuated) and found T = 1.0 produced outliers. Our per-token-class temperature (1.0 on pauses) is the same trade-off; a Bernoulli "is there a pause here" plus a length would separate them (the repository's pause-aware MAS already labels
   pause tokens; MAGIC-TTS also keeps pause as its own variable, with a labelling cross-check of two aligners).
3. **Total-length handling.** E1 found an L1 loss on the *total* better than a phone-level loss; DMOSpeech 2 got most of its WER gain from post-training the total length (GRPO). Candidate for us: a sum-of-durations loss, or rescaling the sampled durations to a total. Total-duration-aware TTS (2406.04281) already rescales per-phone flow and MaskGIT samples to a **given** total (FDD 0.318 / 0.206); a sampled total with a per-token sampler under it was not found (section 5 round).
4. **Rate scaling.** Seed-TTS stretches only the total and lets the model add silence; Kokoro and Matcha scale every token equally (our `length_scale` does that too). Scaling phones and sampled pauses separately is untested (my inference).
5. **The reference-pace confound is known.** Length ratios copy the prompt's pace (DurFormer measures the cost on mismatched pairs; VoiceStar perturbs the prompt's speed). A duration net with an explicit rate input instead of the raw x-vector is the matching test for the repository's "pace follows the voice" problem (T5: 12.5% between voices).
6. **Evaluation:** speech-rate distance and pause distance against forced alignment (tau = 0.15 s), pause precision / recall and JSD, DS-WED for diversity, Pearson correlation for rate control; listening as pairwise prosody MOS (20 raters, 5-clip groups) or MUSHRA (2610.19774, 2509.19928, 2206.14165, 2603.13518). `docs/evaluation.md` has none of these; seed-to-seed diversity of one text, the quantity F1 shows to be low, is exactly what DS-WED measures.
7. **Explicit vs implicit alignment is contested.** PFluxTTS argues explicit predictors over-smooth and VITS's stochastic module is unstable, and F5-style implicit models still skip words. Ours sits on the explicit side because the frozen decoder needs frames per token; a hybrid is the thing to read if R1/R2 fall short.

### 4.2 Prosody, delivery and style

| system (year) | where delivery lives | separation from the speaker | how text controls it | source |
|---|---|---|---|---|
| StyleTTS 2 (2023) | one 256-d style vector, sampled by diffusion | reference enters via AdaLN, no explicit disentangling | diffusion conditioned on a BERT encoding; dropping style diffusion costs CMOS-N -0.46 out of domain | 2306.07691 |
| NaturalSpeech 3 / FACodec (2024) | phoneme-level prosody codes (8-d bottleneck, F0 z-score target) | gradient-reversal layers between factors, speaker GRL, detail dropout | duration diffusion, then discrete diffusion over the prosody codes | 2403.03100 |
| Vevo / Vevo2 (2025) | AR content-style tokens (VQ, K = 4096) / AR prosody tokens (chromagram, 512 codes, 6.25 Hz) | the codebook size is the bottleneck (K = 32 holds content only); timbre only enters at the flow stage | style reference plus text; Vevo2 an instruction prefix, prosody tokens optional (50/50 in training) | 2502.07243, 2508.16332 |
| Spark-TTS (2025) | 32 FSQ global tokens plus semantic tokens | the paper admits no extra disentanglement constraint | Qwen2.5 chain of thought over pitch and speed levels | 2503.01710 |
| IndexTTS2 (2025) | emotion vector added to the speaker feature (AR) | gradient reversal plus speaker classifier, 135 h / 361 speakers | Qwen3-1.7B LoRA on 1,000 pairs gives 7-way probabilities that mix emotion embeddings | 2506.21619 |
| CosyVoice 2 / 3 (2024-25) | LM tokens; flow decoder takes a CAM++ embedding | v2 removes the speaker embedding from the LM "to avoid information leaking" (quote and Table 7 checked against the paper, section 5.1); v3's "masks speaker and style prompt fields" refers to **text instruction fields** such as "You are Speaker A. Please talk to me happily.", not the x-vector (correction from the section 5 round; v3's LM code also takes no speaker embedding) | natural-language instructions, tags; 5,000 h of instruction data | 2412.10117, 2505.17589 |
| DMP-TTS (2025) | Style-CLAP embedding (audio or text) in a latent DiT | formant perturbation; the speaker encoder gets a different utterance of the same speaker | text or audio style prompt; chained CFG | 2512.09504 |
| ReStyle-TTS (2026) | F5-TTS plus style LoRAs | decoupled CFG lowers the reference weight | continuous relative control | 2601.03632 |
| Fish S2 / Drama 3 (2026) | dual-AR over RVQ, reference audio in context | none stated | inline free-text tags from a tagger; Drama 3 adds `<emphasis>` | 2603.08823 |
| Qwen3-TTS, Step-Audio-EditX, MiMo-Audio, Higgs Audio v2/v3 (2025-26) | AR language models | none described | natural-language instructions or emotion tags; Step-Audio-EditX trains on same-text, same-speaker neutral vs emotional triplets | 2601.15621, 2511.03601, 2512.23808 |
| LLM-edited prosody (2023) | per-phone speaker-normalised log-F0, log-energy, duration | speaker-normalised targets | an LLM sets global and per-word coefficients; appropriateness preference 49.9% vs 31.0%, naturalness MOS unchanged | 2305.10321 |
| ProsodyFM (2024) | phrase breaks plus 6 intonation-shape tokens on phrase-final words | n/a | T5 break predictor, BERT text-pitch aligner | 2412.11795 |

What it says about this repository:

1. **Our x-vector comes from the target clip, which is the leak the plan already suspects.** CosyVoice 2 dropped the speaker embedding from its LM for that reason (its flow decoder still takes CAM++, as ours does); DMP-TTS feeds the speaker encoder a *different* utterance of the same speaker.
   Nobody found measured expressiveness leakage through an x-vector, so ours would be a first measurement. Supports plan B3 a/b.
2. **A reference-weight knob at inference exists in the literature.** ReStyle-TTS (decoupled CFG, text weight 2, reference weight 0.5) reports a 51.2% relative attribute change against 2.1% for plain CFG at 2, on F5-TTS: the nearest published analogue to "a flat reference gives flat output".
   It needs the reference dropped independently in training, which our stages do not do (`cfg_dropout` zeroes the whole condition at once, F4).
3. **Frame-independent sampling has no coherence mechanism in anyone else's design.** Others use one sentence vector (StyleTTS 2, Spark's 32 tokens), phrase-level tokens (ProsodyFM), or an attended / AR sequence of phoneme-level or 6.25 Hz codes (NaturalSpeech 3, Vevo2).
   ProsodyEval (2509.19928) reports that autoregressive systems beat non-autoregressive flow-matching ones in prosody diversity (F5-TTS DS-WED 79.6 against CosyVoice 2 134.3; higher is more diverse). This is the same finding as F1 from the outside, and a phrase-level latent shared across frames (plan C, or R1/R5 here) matches what the others do.
4. **Code design: the bottleneck size is the dial.** Vevo shows timbre leaves first as the codebook shrinks; FACodec uses an 8-d bottleneck, a supervised F0 target, gradient reversal and detail dropout. FSQ's collapse-free claim is abstract-only (2309.15505); a phoneme-level RVQ-VAE reported 99% code usage, with no text prior and 4 speakers (2409.08664).
5. **Language-model text features help modestly and mostly out of domain.** PL-BERT: no significant in-domain gain (MOS 4.24 vs 4.19), out of domain 3.64 vs 3.49 (2301.08810); matches the repository's own finding that BERT features gave no gain. The text-driven route that did move preference is *per-word coefficients on speaker-normalised F0 / energy / duration set by an LLM* (2305.10321),
   which is what the semantic stream and `heatmap.py` already measure. In Emo-FiLM, removing within-sentence-varying data hurt most (2509.20378): the training data has to vary within a sentence.
6. **Labels and data do most of the work in 2025-26.** IndexTTS2's text-to-emotion model is 1.7B on 1,000 pairs with 7-way soft labels; Step-Audio-EditX uses stronger-TTS cloned pairs (emotion accuracy 53.5, 66.1, 68.0, 70.7% over three edit rounds with a Gemini judge); Fish labels with a tagger. This is the situation of plan E (Drama 3 takes), with the same licence question.
7. **Evaluation without ASR:** emotion2vec cosine (Vevo, IndexTTS2, EmoSteer), F0 correlation, DTW for dynamics. Log-F0 RMSE correlates only 0.30 with human prosody-difference ratings, DS-WED 0.77 (it measures diversity across samples of one text). LLM judges are weak (Gemini 2.5 Pro r = 0.27 against a prosody MOS; best Gemini under 70% on SpeechJudge).
   Nothing in `docs/evaluation.md` measures diversity across samples of one text; DS-WED-style spread is the metric that would have caught F1.
8. **Training-free steering exists for frozen decoders.** EmoSteer-TTS adds mean-activation differences (emotional minus neutral) to the residual stream of F5-TTS and CosyVoice 2; strength 3 can make speech unintelligible (2508.03543). Relevant to a frozen CosyVoice2 decoder; not tried here.
9. **Not found:** a controlled study of `!` / `?` handling, a 2024-26 non-autoregressive ablation of language-model features, any Cantonese-specific prosody source.

### 4.3 Small, fast systems (the comparison class for "light and fast")

| system | params | speed (as published) | cloning | duration | prosody / style | licence | source |
|---|---|---|---|---|---|---|---|
| Kokoro-82M | 82M | CPU RTF 0.64 ONNX, 4-core Xeon (third party) | no, fixed voice packs | StyleTTS 2 predictor: 50 sigmoid bins per token / speed, round, clamp >= 1 | 256-d style: 128 to the iSTFTNet decoder, 128 to the prosody predictor (AdaLN / AdaIN); F0 and N predicted | Apache-2.0 | hexgrad/Kokoro-82M |
| Matcha-TTS | 18.2M + vocoder | RTF 0.038 (10 steps), 0.015 (2 steps), RTX 3090 | no | deterministic, log-MSE from MAS | none; OT-CFM U-Net, temperature 0.667 | n/r | 2309.03199 |
| StyleTTS-ZS | n/r | RTF 0.03 (V100); 0.28 undistilled | yes | prosody decoder from PL-BERT embeddings + style | time-varying style: 50 x 512 RVQ latent sampled by diffusion, distilled to 1 step; prosody encoder sees masked pitch/energy/duration | n/r | 2409.10058 |
| ZipVoice / -Distill | 123M | 1 Xeon thread: RTF 1.22 at 4 NFE (9.55 at 16) | yes | total = prompt duration x token ratio; text states averaged-upsampled | infilling prompt; CFG scale fed to the student | Apache-2.0 (zh/en) | 2506.13053 |
| Supertonic v1/2/3 | 44-99M | RTF 0.02 on a 4090; v3 4-core Xeon 0.121 at 2 steps (UTMOS 1.53), 0.240 at 5 (third party) | presets in open weights | utterance-level scalar from text + reference (0.5M params); char-level cross-attention, no g2p | flow-matching text-to-latent (144-ch, ~14 Hz); 50 learned queries cross-attend the reference; v3 inline tags | MIT code, OpenRAIL-M model | 2503.23108 |
| Chatterbox Turbo / Nano | 350M / 110M | Nano ~3x real time on 8 CPU cores (README) | yes | AR token count | **S3Gen is CosyVoice-derived (Conformer encoder, `CausalConditionalCFM`, CAM++ x-vector, HiFT)**; Turbo adds a mean-flow decoder without CFG | MIT | resemble-ai/chatterbox |
| DMOSpeech 2 | 0.3B | RTF 0.0316 (4 steps, H100) | yes | utterance-level remaining-length classifier, then GRPO | F5-TTS student | n/r | 2507.14988 |
| canto-tts-nano | 0.1B | CPU ONNX, no RTF | one baked voice | AR | Jyutping onset/rime/tone tokens; CER 11.82%, tone accuracy 84.22% | Apache-2.0 | typangaa/canto-tts-nano |
| CosyVoice2-Yue | 0.5B | n/r | yes | AR tokens | MER 10.33 / 9.49, SIM 0.821 / 0.834 on WSYue-TTS-eval (stock CosyVoice2 14.38 / 13.74) | Apache-2.0 | 2509.03959 |

What it says about this repository:

1. **The 1-step path is already mapped.** Chatterbox's `flow_matching.py` is an open CosyVoice-flow implementation with (t, r) inputs and no CFG (the one we ported); IntMeanFlow's distillation is the recipe; ZipVoice feeds the CFG scale to the student as an input, which would give a "delivery strength" knob; IntMeanFlow's O3S step placement cut WER from 4.48 to 2.04 at few steps.
2. **Our duration design is the richest among these.** Kokoro and Matcha are deterministic; Supertonic, ZipVoice and DMOSpeech 2 predict only a total length and align implicitly; VITS is stochastic (and its normalising flow couples neighbouring durations through convolutions, which ours does not, F1).
   DMOSpeech 2 post-trains its length predictor with GRPO (reward: CTC likelihood plus 3x speaker similarity): an option for a 2.4M sampler if scored with the R8 ASR; far later.
3. **StyleTTS-ZS is the nearest analogue for prosody:** PL-BERT-conditioned prosody from a time-varying style latent sampled by diffusion and distilled to one step, with a prosody encoder trained on masked pitch / energy / duration. Our Cantonese PL-BERT / ModernBERT could play the PL-BERT role.
4. **Kokoro splits the style vector**: half to the decoder (timbre), half to the prosody predictor. Ours sends the x-vector to the frozen decoder *and* to every acoustic stage; giving the prosody stages their own vector (as plan B3 a / the decoupling probe B2 propose) is what Kokoro does.
5. **Vocoder: HiFT will dominate after a 1-step flow.** In the multi-stream Wavehax paper (2506.03554, 24 kHz) HiFi-GAN V1 costs 28.0 GMACs per audio-second, Vocos 1.35 (PyTorch; 47 in ONNX with a convolutional STFT, so the iSTFT implementation matters on CPU) and MS-Wavehax 2.29 with 0.33M parameters.
   Our HiFT is 30.5 GFLOP per audio-second by FLOP count (FLOPs = 2 x MACs, so about 15 GMACs; the units differ from that paper). None of these takes CosyVoice2's mel (80 bins, n_fft 1920, hop 480, 24 kHz); all need retraining, and Wavehax needs F0, which HiFT's F0 predictor already supplies.
6. **No small non-autoregressive system predicts delivery from plain text.** Every one uses inline tags (Supertonic 3, Chatterbox Turbo, Kitten), fixed emotion classes (NeuTTS-2E) or a large AR text model (VoxCPM). The semantic stream would be new in this class.
7. **Cantonese:** the only small open Cantonese model found is canto-tts-nano (AR). WenetSpeech-Yue / WSYue-TTS-eval (21,800 h) gives CosyVoice2-Yue numbers to score against; a speech-guided Jyutping conversion (Interspeech 2025, Mak et al.) reports 2% error against 10.6% text-only on polyphonic characters.
   A "JyutVoice framework" is mentioned in a Princeton thesis summary ("CanTTSo"); not opened.
8. **Not found:** any full-pipeline CPU RTF for a CosyVoice-flow + HiFT stack; Pocket TTS's stop mechanism; Matcha-TTS and DMOSpeech 2 licences.

## 5. Second research round: pace and timbre from sampling, and joint sampling (2026-11-11)

Prompted by two statements of the user after section 4: (1) duration and prosody should be **correlated**, not independent; (2) **pace and timbre should come from sampling, not the x-vector**: an x-vector is a mean feature, so pace is
averaged inside it, although it is a good global feature. Three agents read papers on (a) joint duration and prosody generation, (b) where pace and timbre come from, (c) cheap ways to correlate samples. Verified by me against the
paper: the CosyVoice 2 passages in 5.1 (arxiv.org/html/2412.10117, §2.3, §2.4, §4.3). Everything else is agent-reported (READ = paper opened by the agent, SNIPPET = search summary), not re-opened.
Both points agree with the measurements: T5 (pace follows the x-vector, 12.5% against 3.4%) and T1 (independent draws).

### 5.1 Where pace and timbre come from (point 2)

| system (arXiv, year) | pace comes from | timbre comes from | sampled? |
|---|---|---|---|
| CosyVoice 2 (2412.10117, 2024) | the LM's token count, set in context of the prompt text and tokens (25 Hz tokens, upsampled x2 in the flow) | CAM++ x-vector plus the masked prompt mel, **flow stage only** | tokens sampled; x-vector fixed |
| CosyVoice 3 (2505.17589, 2025) | the same LM; `[sos, text, task_id, prompt speech]`, no speaker-embedding layer in the LM classes | x-vector in the flow (`spk_embed_affine_layer`) | same |
| F5-TTS (2410.06885), Voicebox (2306.15687) | prompt mel in context; F5 total = character ratio of prompt to text; Voicebox regresses per-phone durations from the context durations | prompt mel, no speaker embedding | the flow is sampled, the length is deterministic |
| cross-lingual F5-TTS (2509.14579); GibbsTTS (2605.09386) | a classifier on the prompt mel predicts the rate (MAE 0.76 s, 11.9%); GibbsTTS clips the prompt's length ratio towards the training mean (gamma 0.8; gamma 1 gives WER 5.02 on outlier-rate prompts against 3.84) | prompt | deterministic |
| StyleTTS 2 (2306.07691) | prosodic style `s_p` drawn by diffusion from the BERT text and a reference embedding; the duration predictor takes `s_p` | style encoder on the reference | style sampled |
| NaturalSpeech 3 (2403.03100) | duration diffusion with a duration prompt (removing it: Sim-O -0.06, WER +0.89) | one global FACodec timbre vector from the prompt, "not generated" | duration and prosody codes sampled |
| Mega-TTS 2 (2307.07218) | 151M prosody-code language model (top-k 10) plus an AR duration model | multi-reference encoder on other clips of the speaker | prosody sampled, timbre fixed |
| MiniMax-Speech (2505.07916) | AR transformer | speaker encoder fed a **different clip** than the target | AR sampled |
| R-VC (ACL 2025) | masked-duration transformer on content, context durations and a speaker-verification embedding | same embedding plus the prompt | iterative masked decoding |
| Spark-TTS (2503.01710), VoXtream2 (2603.13518) | syllables/s attribute, predicted first / duration tokens steered to a target syllables/s | 32 FSQ global tokens / ReDimNet embedding plus prompt audio | LM tokens sampled (Spark in control mode only) |

**CosyVoice 2, quoted from the paper (checked):** §2.3: "Different from the previous CosyVoice, we remove the speaker embedding to avoid information leaking. More importantly, we find that such utterance-level vector contains not only
speaker identify but also language and paralanguage information, which harms the prosody naturalness and cross-lingual capability of the text-speech LM." §4.3: removing it "helps prevent information leakage and disturbances in in-context
learning. This change resulted in a significant reduction in content errors while maintaining speaker similarity, indicating that content information is primarily modeled by the LM, and speaker information is mainly recovered by the flow
matching model." Table 7 (agent-read): CER / WER 2.96 -> 2.56 (test-zh), 4.57 -> 3.81 (test-en), 9.94 -> 9.66 (test-hard); speaker similarity 0.808 -> 0.804, 0.730 -> 0.740, 0.789 -> 0.778. The flow decoder conditions on "speech tokens, reference speech
and speaker embedding" (§2.4), the reference speech being a masked mel. **Our pipeline is the opposite arrangement:** the same CAM++ vector goes to the TextEncoder, the duration sampler, ProsodyCFM and the decoder
(`jyutvoice_tts.py:192,233,282,323`), and in training it is computed from the clip being predicted (`zjg_build.py:182`, per row), so the stages that decide pace and delivery can read the target clip's own pace from it.

**Evidence that embeddings carry pace and delivery (agent-read):**
- the CAM++ paper treats 0.9 / 1.1 speed-perturbed copies as new speakers, so the embedding is trained to separate speed; x-vectors predict speed-perturbed rate (Raj et al. 2019, 1909.06351; 2105.04310), though speed perturbation also moves pitch;
- probing five WeSpeaker embeddings (CAM++ among them, 2501.05310): 3-class natural tempo accuracy 67.5-71.5% against 84.5-89.5% for self-supervised layers (chance level not stated);
- ECAPA-TDNN and d-vector embeddings cluster by emotion inside a speaker (2401.11017);
- MiniMax-Speech §3.6: the speaker encoder's reference "must differ from the target audio... identical audio... can cause semantic leakage"; encoder-only cloning gives lower WER but lower similarity (0.83 / 0.783 against 0.99 / 0.799 with a prompt), credited to freedom in prosody;
- not found: any measurement of rate leakage through a CAM++ vector as such, and any paper that models p(rate | speaker) inside a flow-matching TTS.

**Counter-evidence to keep:** R-VC (agent-read) removing the speaker input from its duration model raises WER 6.95 -> 8.24 and lowers the emotion score 0.590 -> 0.477, so some of our 12.5% voice-to-voice spread may be real habitual speed and not leakage. VoXtream2 says its pace is "not fully disentangled from the speaking rate of the acoustic prompt", which is the same confound in an in-context system.

### 5.2 Joint and coupled sampling (point 1)

| system (id, year) | what is coupled and how | size | evidence |
|---|---|---|---|
| Mehta et al. (2406.05401, 2024) | flow-matching durations: the noisy durations and the step embedding are extra inputs to the (about 400k) conv predictor, so it sees noisy neighbours (agent inferred where they enter) | +0.1M, 10 steps, RTF +0.001 | CMOS +0.47 / +0.69 over deterministic with Matcha / spontaneous speech, about 0 on read speech; FastSpeech2 -0.25 to -1.66 (deterministic decoder) |
| StyleTTS 2 (2306.07691) | one 256-d style per utterance, diffusion-sampled, feeds the duration, F0 and energy predictors: duration and prosody are coupled **through one shared latent** | 3-layer denoiser, 5 steps | no style diffusion: CMOS-N -0.46 out of domain, duration MAD 0.634 against 0.521 |
| ProsodyFlow (COLING 2025) | the same style latent sampled by flow matching (8 steps), AdaIN into duration, pitch, energy | n/r | reference encoder instead: CMOS -0.27; diffusion instead of flow: -0.04 |
| StyleTTS-ZS (2409.10058) | one 50 x 512 time-varying latent (diffusion, distilled to 1 step) decodes to duration, pitch, energy | n/r | no ablation against a global style |
| DiffStyleTTS (2412.03388) | per-phoneme pitch, energy and duration as one diffusion variable; a 12-layer dilated-conv denoiser sees the noisy state (joint channels inferred) | RTF 0.048 | duration JSD 0.045 against 0.097; MOS 4.18 against 3.85; guidance 1 to 7 raises pitch CV 7.8 -> 16.6% but MOS falls 4.23 -> 3.79 |
| NaturalSpeech 3 (2403.03100) | chain: phoneme prosody codes, then duration, then frame prosody, then content, each conditioned on the last | 6 x 1024 | prosody conditioning removed: WER 1.94 -> 2.49 |
| Voicebox (2306.15687) | transformer flow over noisy durations plus context | 28-34M | ASR trained on its output: WER 3.1 (flow) against 7.1 (regression) |
| ReaFlow-TTS (2609.28906, Sep 2026) | a 256-d utterance latent z (prior N(0,I)) via AdaLN, independent of the per-frame noise | +0.8M on 158M | UTMOS 4.19 against F5 3.91; diversity shown only qualitatively |
| DPP-TTS (EMNLP 2023) | separate flow duration / pitch; a learned noise-to-noise module (2k steps on a frozen predictor) makes the noise more informative | n/r | "more varied" 55.5% against 27% without; MOS 4.02 against 4.09; a higher temperature adds little perceived variety |
| alignment-free DiTs (F5, E2, ZipVoice, DiTTo, MaskGCT; ProsodyEval 2509.19928) | the noisy mel attends to the text; only the total length is fixed | 42M-336M | everything coupled, yet DS-WED F5 79.6, ZipVoice 114.5, CosyVoice 2 134.3, MaskGCT 139.8; perturbing the global tempo (0.8-1.2) adds +26.7% (F5) / +13.8% (MaskGCT) |

What it says:
1. **Coupling the net is not the same as diversity.** F5 couples everything and is the least diverse system measured; tempo alone moves its DS-WED by 27%. The highest-leverage quantity is a **global rate / delivery latent**, which is what StyleTTS 2, ProsodyFlow, ReaFlow-TTS, VARA-TTS and the rate heads
   (2106.05762: speaking-rate variance significantly higher in about 92% of 2,500 speaker-sentence pairs; 2110.02952) provide. R11 is that, small.
2. **The cheapest published form of "see the noisy neighbours" is Mehta's:** +0.1M parameters and RTF +0.001 on a 0.4M conv predictor. It helped with probabilistic acoustic models and hurt deterministic ones. No paper ablates pointwise against coupled sampling of durations
   or prosody, so "coupling beats R1's shared noise" is untested everywhere, here too.
3. **Correlated noise as such has image and video evidence only (agent-read).** HIWYN (2504.03072) keeps each element's N(0,I) marginal and matches iid FID; FreeInit (2312.07537) raises temporal consistency 85.2 -> 92.0 but lowers dynamic degree 97.0 -> 75.3 (over-smoothing); PYoCo (2305.10474) and Go-with-the-Flow (2501.08331) **train** with correlated noise, GwtF with a random mixing level so correlation becomes an inference dial
   (the same unit-variance mix as R1's rho); too much correlation freezes the video. No audio or TTS paper was found that feeds correlated noise to an iid-trained model or trains with it. PriorGrad (2106.06406) and Grad-TTS use a diagonal mean / std prior only
   (PriorGrad MOS 4.25 / 4.29 / 4.39 at 2 / 6 / 12 steps against 2.80 / 3.67 / 4.14). For a pointwise net R1 is exact in the marginals; the risks are the frozen decoder meeting a shifted joint and over-correlation.
4. **Variation costs naturalness everywhere it was measured:** phoneme-level latents with independent priors sound unnatural (flow std 0.8: MOS 2.53 against 3.30, 2211.01327), guidance in DiffStyleTTS (4.23 -> 3.79), raw frame-level F0 gives "pronunciation jitter" (2406.05681). The failure of over-correlated noise ("same rhythm every time") has no source; listening has to decide.
5. **Metrics others use:** DS-WED (5 seeds per input, English only; 0.77 correlation with human diversity ratings), D-MOS (raters judge the diversity of 3 samples; stochastic duration plus pitch took N-MOS 3.13 -> 3.45, 2305.17724), per-position std across 10 samples, Wilcoxon on bootstrapped variance of 8 features over 30 seeds (2106.05762), JSD of F0 and duration (DiffStyleTTS, 2307.16679).

### 5.3 What this says about the two points

- **Point 2 is supported by the one system we are built on.** CosyVoice 2 keeps the speaker vector out of the sequence model and states why; MiniMax and Mega-TTS 2 feed the speaker encoder other clips; ours feeds the target clip's own vector into every stage that sets pace. Plan B3 a/b already proposes the fix; R10 widens it
  (also the TextEncoder and the duration sampler) and says what takes over as the pace anchor.
- **Timbre "from sampling" has two readings.** (i) the decoder's acoustic detail is already sampled; (ii) timbre from the reference's real frames: that is the decoder prompt (R12), which CosyVoice 2's own flow was trained with and which our PyTorch path supports but the ONNX path does not.
- **Point 1 has a cheap shape (R11, a shared latent z) and a free one (R1).** Nobody found has shown either to beat the other. Joint sampling through a latent is how the StyleTTS line does it.
- **Nothing found samples pace from a speaker-conditional prior inside a flow-matching TTS.** The nearest: StyleTTS 2 (style given text and reference), Mega-TTS 2 (prosody codes given text and multi-reference), and rate scalars with a prior (VARA-TTS, 2106.05762).

### 5.4 Probes run the same day (CPU / GPU on the development machine; scripts `tmp/review/p2_xvec_pace.py`, `p1_render.py`, `p1_score.py`, `p1_page.py`; results in `tmp/review/p2/p2_results.json` and `tmp/review/p1/{scored,spread}.json`)

**P2: the pace the x-vector carries is mostly the clip's own, not the speaker's habit.** Duration sampler only (PyTorch, shipped temperatures), 6 sentences, 8 seeds, the same noise for every x-vector so only the x-vector differs; spreads are coefficients of variation of the total length, the across-x-vector one corrected for the seed noise in the means.

| x-vectors | n | seed-to-seed CV | across-x-vector CV |
|---|---|---|---|
| the actor's own clips (20 per decile of the clip's real chars/s, plus the 24 reference clips); **in-sample: all were training rows of the shipped set C** | 224 | 5.1% | **12.8%** |
| 9 playground / local voices | 9 | 4.0% | 20.9% |
| 4.5 s windows of `emo_happy` (one unseen speaker) | 5 | 2.5% | 8.5% |
| windows of `emo_angry` (too few to read) | 2 | 5.0% | 4.0% |

- Dose-response in the actor's clips: Spearman **-0.72** (p 1e-37) between a clip's real speaking rate and the predicted length of the same text; log-log slope **-0.47** (-1 would copy the clip's rate exactly); the slowest decile is predicted **40.5% longer** than the fastest (their real rate ratio is 2.07). The 24 references: calm clips +13% length relative to the group mean, mid -6.4%, intense -1.7%.
- P3, a single clip's x-vector against the speaker-level vector (mean of all 4,742 normalised vectors): the single clip changes the length by sd **12.8%** (90th percentile of the absolute change 21.5%), median -5.2% (the mean vector is slower than a typical clip). The unseen speakers' windows against their own window mean: sd 7.8% (happy), 3.7% (angry).
- Reading: one actor's clips differ in predicted pace as much as different voices do (12.8% against 12.5% for four voices earlier; 20.9% for nine), and the sampler follows the clip's real rate with about half the strength. That is the user's point 2 measured: a per-clip vector carries the clip's pace, and a speaker-level vector (plan B3 a) would remove an sd of about 13%. Not shown: that it is harmful. The same path is what makes reference pace transfer (Spearman 0.62 at render level, 2026-10-24).
  Caveats: in-sample for the actor; 4.5 s windows add embedding noise, so the 8.5% of `emo_happy` is an upper bound on its delivery effect; the habitual part of the 12.5% between voices cannot be separated with one actor (R-VC's counter-evidence stays open).

**P1: correlated noise through the full deployed pipeline** (ONNX acoustic models, CFM-10 decoder, HiFT; 4 voices x 12 sentences x 3 seeds x 5 conditions = 720 renders; ASR = R8). `base` = independent noise; `d9` = one shared tempo scalar for all durations at rho 0.9; `p9` = per-channel smooth prosody noise (correlation length 1 s) at rho 0.9; `j5` / `j9` = both at 0.5 / 0.9. For the same seed every condition shares the independent part of the noise.

| condition | length CV across seeds | CER % | change vs base (95% CI) | CAMPPlus similarity change (95% CI) | seed std of level / brightness (tilt) / F0 median |
|---|---|---|---|---|---|
| base | 3.9% | 2.64 | | | 0.54 dB / 0.69 dB / 3.1% |
| d9 | **12.0%** | 3.10 | +0.46 [-0.66, +1.77] | -0.010 [-0.018, -0.003] | 0.62 / 0.66 / 3.2 |
| p9 | 3.9% | 2.79 | +0.15 [-0.89, +1.12] | -0.006 [-0.010, -0.003] | 0.78 / 1.25 / 4.0 |
| j5 | 9.1% | 3.10 | +0.46 [0.00, +1.27] | -0.011 [-0.018, -0.003] | 0.63 / 1.04 / 4.0 |
| j9 | **12.0%** | 2.83 | +0.19 [-0.69, +1.27] | -0.014 [-0.022, -0.007] | 0.75 / 1.25 / 3.8 |
| spread across the 4 voices (scale) | 12.2% | | | | 3.38 dB / 4.30 dB / n/a |

1. **The duration half works as a tempo knob.** Seed-to-seed pace spread goes from 3.9% to 12.0% at rho 0.9, equal to the spread between voices (12.2%), for every voice (10.5 to 13.6%). No take is more than 24% away from the mean of its three seeds (25 of 144 takes are more than 15% away in `d9` / `j9`, none in `base`); the pause share hardly moves (std 0.031 to 0.036).
2. **The prosody half, as built, is not a delivery latent.** F0 median spread 3.1% to 3.2-4.0%, F0 spread std 0.43 to 0.38-0.48 semitones, F0 liveliness unchanged: **no more pitch variation**. What moves is level (0.54 to 0.75-0.78 dB) and brightness (0.69 to 1.04-1.25 dB, against 4.3 dB between voices). Per-channel smooth noise changes the spectral-envelope trajectory, not pitch. The T6 statistic (phrase-level spread 19-25%) was measured in `decoder_h` space and does not carry over to pitch. Noise correlated along the directions in which the net's output actually moves in pitch would be the next thing to try (not tried: the noise stays N(0, I) per frame if the shared part lives in a rotated basis).
3. **No detectable intelligibility loss, but not proven.** CER changes +0.15 to +0.46 points with 95% intervals of about +-1 point at n = 144, so the R8 gate (within 0.3 points) cannot be confirmed. All the worst takes are the two-character sentence 11, in every condition including base.
4. **Speaker similarity is 0.006 to 0.014 lower** (paired, intervals exclude 0), also for the duration-only condition, so part of it may be the metric reading pace (CAM++ carries rate; untested). For scale: the MeanFlow 1-step render changed it by -0.014 and was heard bad on bright voices; CFM-5 by -0.024. No change in level (-24.5 dB), brightness per voice (within 0.4 dB), or clipping (0.17% to 0.20%).
5. **Listening (user, section A of the blind page; rows not mentioned are taken as not flagged).** A3 and A6: the two correlated versions unnatural, base fine. A4: all three unnatural, base included (yue-high-1, sentence 2: a problem of that voice at base, not of the noise). Unblinded: A3 = yue-low-1 and A6 = yue-high-1, **both sentence 8**, whose seed drew a shared value **a = +2.1** (a 2-sigma tail draw, the same on every voice because the seed is shared). The correlated takes were 38-62% longer than base (yue-low-1 at j9: 248 -> 389 frames; pause frames 49 -> 135, longest pause 1.1 s; the other tokens +28%), because the one shared scalar also shifts the pause tokens, which are sampled at temperature 1.0. The same draw on zoeng (+46%, longest pause 0.56 s) and demo-1 (+62%, 0.34 s) was first read as not flagged; the user then added A9 (zoeng): j9 unnatural, j5 (+32% long) and base fine; A12 (demo-1): j9 and j5 unnatural, base fine. **Over the four sentence-8 rows: j9 flagged 4/4, j5 3/4 (the exception is zoeng, +32% length; the three flagged j5 takes are +38 to +42%), base 0/4.** demo-1's longest pause was 0.34 s and its j9 take was still flagged, so a long pause is not what breaks it. Section A used only sentences 2, 7 and 8 (seeds 9, 14, 15: a = -0.08, -0.66, +2.10), so the benign evidence there is a between -0.7 and 0 (lengths -17% to +4%), nothing flagged except A4 (base itself); no draw between +0.7 and +2.1 was heard in section A. Section B and the prosody-only condition were not reported. So the failure is the tail of the draw, not the idea; the first guess (pauses) was tested in item 6 and is not what the follow-up listening supports: the fix to try is a bounded draw.
6. **Follow-up page (P1b, `tmp/review/p1b_render.py`, `p1b_page.py`; `http://<box>:8784/b/index.html`, key `tmp/review/p1b/blind_key.json`).** Four rows (yue-low-1 and yue-high-1 sentence 8, zoeng sentence 8, yue-low-1 sentence 2), five blind versions each: base; a = -1 on all tokens (shorter, i.e. faster speech; the code calls it `slow`, inverted); a = +1 on all tokens (longer, slower speech; `fast`); a = +2.1 on phone and blank tokens only, pauses independent; prosody-only smooth noise at rho 0.9 (durations identical to base). It separates the pause hypothesis (the +2.1 phones-only take against the flagged takes, which had the pause shift as well; `ph21all` reproduces the flagged length, 7.78 s for yue-low-1) from the prosody noise (listen to the p9 version against base). Listening (user): "1.3, 2.3, 3.4, 4.5", no direction given. All four are the **+2.1 phones-only version** and no other version was named; **read as "unnatural"** (how the earlier answers were given; unconfirmed, the opposite reading is "the natural one"). Frames against base (ONNX acoustic, `tmp/review/p1b_diag.py`):

| version | phone frames | pause frames | named? |
|---|---|---|---|
| a = -1, all tokens (shorter) | -12 to -14% | -16 to -43% | no |
| a = +1, all tokens (longer) | +8 to +13% | +19 to +103% | no |
| a = +2.1, phones only | **+26 to +29%** | -8 to +12% | **all 4 rows** |
| prosody-only, rho 0.9 | 0 | 0 | no |

Under that reading: (i) the pause explanation is **not** supported, the +2.1 take is flagged although its pauses are untouched, so stretching the phones by 26-29% is unnatural by itself; (ii) bounded shared draws (|a| = 1: phones -14% to +13% with the pauses moving the same way, total length -18% to +25%) were not flagged in any row; (iii) the prosody-only noise at rho 0.9 was not flagged in any row, and it also adds no pitch variation (item 2), so it is harmless and useless as built. A9 and A12 (same +2.1 draw on all tokens) were later reported flagged (item 5), which fits the reading of the picks as "unnatural": the pauses are not the cause (demo-1's were short).

7. **P1c: a bounded shared draw (`tmp/review/p1c_render.py`, `p1c_page.py`; 144 takes per condition, scored like P1).** a ~ N(0,1) truncated to [-1, +1] (`b1`) or [-1.5, +1.5] (`b15`), rho 0.9, on all duration tokens including the pauses, prosody noise independent, same seeds and independent noise as base.
   - **Pace spread is kept:** seed-to-seed length CV 3.9% (base) -> **11.1%** (b1) / 10.9% (b15), against 12.0% unbounded and 12.2% between voices. Most of the variety comes from draws inside +-1.
   - **The tails are cut:** paired length change against base, b1: min -29%, 5th percentile -15%, 95th +17%, **max +25%, none above +25%**; b15: 9 takes above +25%, 1 above +30%; unbounded j9: 11 above +25%, 5 above +30%, max +63%.
   - **Dose-response of the shared draw (b15, paired):** a in [-1.5,-1): -19% length; [-1,-0.5): -14%; [-0.5,0): -7%; [0,0.5): +1%; [0.5,1): +13%; [1,1.5): +25%. Heard so far: a = +1 (+15 to +25%) and a = -1 (-18%) not flagged (follow-up page, under the "unnatural" reading of the picks); a = +2.1 (+50%) flagged.
   - **Checks:** CER 3.18% against 2.64% (+0.54, 95% CI [-0.62, +1.85]: not powered, as before); CAMPPlus similarity -0.009, the same as the unbounded duration-only condition (-0.010), so the drop follows the pace change and not the tail (a pace-reading metric remains the untested explanation); level, brightness and pitch spread unchanged.
   - **Listening (user, `http://<box>:8784/c/index.html`; key `tmp/review/p1c/blind_key.json`; the -29% take is not on the page):** nothing was called unnatural. C1 (base against b1, same seed, 8 rows; "more natural" picks): b1 preferred 2, base preferred 2, "both similar" 4. By the length change of b1: **-15%: b1 better; -18%: b1 better; -19%: similar; -10%: similar; +10%: similar; +22%: base better; +25%: base better; +25%: similar.** So the faster side (-10 to -19%) was never worse and twice better, the slower side (+22 / +25%) was worse in 2 of 3 rows and never better. C2 (three takes of base against three of b1; b1 groups had length CV 13.5% and 12.3%, base groups 4.3% and 4.1%): **group X = b1 preferred in both rows.** Eight and two rows, no test: a direction, not a proof. Two readings not separated: the bound should be asymmetric (upper about +0.75, i.e. +15 to +18% length), and the default pace (length scale 1.1) may be slightly slow for these short sentences, since faster takes were preferred.

What it changes: R1's duration half is already a usable tempo knob (and a baseline for R6 / R11 to beat); its prosody half is not, so a delivery latent needs structure across channels (R11, learned) and the ordering of R10 / R11 should start with duration. The listening says rho 0.5 / 0.9 with an unbounded shared draw is past the edge: a 2-sigma draw breaks the take (item 5); a bounded draw (item 7, |a| <= 1, all tokens, pauses included) passed the listening, with the slow side (+22% and more) the weak end.

Could not be verified by the agents: any rate-leakage measurement for CAM++; Raj et al.'s numbers (figures only); whether Spark's global tokens hold rate; Mehta's conv kernel size and where the noisy durations enter; the CosyVoice 3 reason for the LM's missing embedding (the paper gives none; the repo
`main` was read, it may differ from the paper release); ReaFlow-TTS's diversity (qualitative); PriorGrad-style non-diagonal covariances (not tried); DiffStyleTTS joint channels (inferred); Whitened Score Diffusion (2505.10311) and 2608.02575 (snippets).

## 6. 好正: zeng3 heard as zing3 in some takes (user report 2026-11-11, probes the same day)

User: "I find 正 zeng3, some samples sound not correct, 'jing3' [Yale for zing3]. Phone features + prosody features ratio?" Test sentence 5 (呢度嘅嘢食好正，下次一定要再嚟。), 4 voices, deployed settings, CFM-10. Scripts `tmp/review/zing_*.py`, data `tmp/review/zing/`. "Heard" = the run22 Jyutping recogniser (`wav2vec2bert-jyutping`, `checkpoints/run22_8000`), vowel only (its tone labels have documented 3/6 mergers); **the recogniser's verdict was checked by ear** (blind page `http://<box>:8784/d/index.html`, key `tmp/review/zing/blind_key.json`; result and direction below).

- **The text side is right.** The front end gives `z e ng` for 好正 and `z i ng` for 正面; the ONNX text encoder takes no BERT input, only phones, tones, positions and the speaker vector.
- **How often:** 9 of 84 existing sentence-5 takes (P1, P1c, all noise conditions) were heard as zing (5 of them `zing6`, 4 `zing3`); never as an onset change.
- **The mix ratio.** The deployed mix is `0.25 * M + 0.75 * P` (`PROSODY_STRENGTH` 0.75, `api/config.py`), M = the text encoder's phone mean, P = ProsodyCFM's output; ProsodyCFM is not a residual model (`residual` False), it generates the whole feature given M and the text states. In size, over 12 sentences x 4 voices: `||P - M||` is **0.42 of the phone feature's own variation over time** (10-90%: 0.36-0.53; per voice 0.38-0.52), P varies 1.09x as much as M, and the deployed mix moves the final feature 0.31 of that away from M.
- **The mix is not the lever.** Zing readings out of 48 (4 voices x 12 seeds) by `prosody_strength` 0 / 0.25 / 0.5 / **0.75** / 1.0: **9 / 7 / 6 / 6 / 8**. With the phone features alone (strength 0) it is 19%, voice-dependent (yue-high-1 4/12, demo-1 5/12, yue-low-1 0, zoeng 0).
- **The sampled durations drive it.** The same (voice, seed) flips at several strengths (14 of 48 at some strength, 3 at all five, none only at 0.75). At strength 0 the decoder noise is fixed, so only the durations differ between seeds; in both voices that flip, the zing takes have a shorter vowel (`e` 2.0 frames against 2.8 in yue-high-1, 2.0 against 2.3 in demo-1; n = 4-9). The vowel of 正 is 2 frames (40 ms before the length scale) in the median take.
- **Intervention (same seeds, deployed settings otherwise):** forcing the vowel token of 正 to at least 3 / 4 frames (before the 1.1 length scale) takes zing from **6/48 to 3/48 / 0/48**; the six takes that were zing: 3 stay zing at 3 frames, none at 4. One take became `ze3` at 4.
- **Reading and limits.** A too-short sampled vowel before the nasal final is heard as the closer vowel. One sentence, one syllable, a recogniser verdict (its e / i accuracy before `ng` was not measured), and 2 to 3 extra frames in the syllable. If the ears agree, the fix points at the duration side: a floor on nucleus duration (or on nucleus-before-nasal), or the coupled duration sampler (R2) that does not draw a 2-frame vowel independently of its neighbours; and it is a mechanism that may reach other short vowels, which the recogniser can measure on the 720 P1 renders once their per-token frame counts are recomputed (not done).
- **Listening (user, page `/d/`, picks "D1 B, D2 B, D3 A, D4 A, D5 B, D6 B, D7 B, D8 A", no direction stated at first; the user then confirmed 2026-11-11: "yes they sound like jing3", i.e. the picked version is the one that sounds like jing3).** Unblinded, the picked version is the **deployed take in 7 of 8 rows** and the vowel >= 4 frames version in 1 (D3, demo-1 seed 6). In the 6 rows where the recogniser heard the deployed take as zing: the deployed take was picked 5 times (agrees with the recogniser), the lengthened one once. In the 2 control rows (both versions heard as zeng by the recogniser) the deployed take was picked both times, so the user hears the jing3 colour in deployed takes the recogniser calls zeng: the recogniser **underestimates** the problem, or the longer vowel is simply clearer. Sign test 7 of 8: one-sided p = 0.035, a direction and not a proof. With the direction confirmed, the user's ears agree with the recogniser that deployed takes carry the jing3 colour (and hear it in 2 takes the recogniser calls zeng), and that the vowel >= 4 version is the cleaner zeng3 in 7 of 8 rows (8 rows, one listener, blind).

## 7. Is the short-vowel mechanism general? (2026-11-11, after the user asked about "i" and "e")

Setup: 80 Cantonese sentences (the 20 of `scripts/synth_sentences_yue.txt` + 60 new ones in `tmp/review/vowel/sentences60.txt`) x 4 voices x 2 seeds, deployed settings (set C, CFM-10, length scale 1.1, independent noise, strength 0.75), decoded with run22, heard syllables aligned to the front end's syllables per clip (tone ignored). 9,112 syllables. Scripts `tmp/review/vowel_render.py`, `vowel_analyse*.py`; data `tmp/review/vowel/`. The nucleus frame count is the sampled frames of the vowel token (50 Hz); the blank tokens around it have their own frames.

- **Short nuclei are the norm, not the exception.** 77% of vowel tokens get 1-2 frames (20-40 ms; mean 163 frames per 12.8-syllable sentence), every one of the 640 deployed clips has at least one.
- **Other vowels are not affected.** Vowel-only errors at <= 2 frames: a 0.2%, o 0.0%, u 0.0%, eo 0.0%, yu 0.0%, aa 1.1%, oe 2.9% (170 tokens); against **e 5.7% and i 6.3%**. 87% of the vowel confusions are i <-> e (i heard as e 87, e heard as i 58, of 166 in all).
- **It is concentrated in 8 of 71 e/i syllable types.** 63 types (2,584 of 2,912 e/i tokens) are right at least 95% of the time. The 8: `ni` (呢; wrong 61% whatever the length: 64 / 52 / 50% at 1 / 2 / 3 frames; a reading convention, the teacher itself says `ne1` and the recogniser's labels for 呢 are ne1 59 / nei1 28 / ni1 11%, see the reading probe), and the `-eng` family `seng`, `peng`, `geng`, `ceng`, `zeng`, `ling` (e or i before `ng`).
- **For the `-eng` types the error falls as the vowel grows**, with the syllable identity held fixed: `zeng` 67 / 25 / 0 / 0% at 1 / 2 / 3 / 4+ frames, `geng` 37 / 25 / 0% at 2 / 3 / 4+, `ceng` 11 / 22 / 0%, `ling` 18 / 6 / 0%. Within syllable types the short (<= 2 frames) renders have **2.8 times** the vowel-error rate of the long ones (3.0% against 1.6%, Mantel-Haenszel). Within one syllable position the error renders have a shorter nucleus in 12 of 17 positions (mean -0.5 frame).
- **What it depends on:** the vowel's **absolute** frames. For e + ng/k (288 renders) the error is 21-28% at 1-2 frames and 9-12% at 3 and more; it does not depend on the vowel's share of the syllable (23 / 25 / 12 / 5% over the share bins, non-monotone), on the syllable's length (25 -> 20%), on the sentence pace (21 -> 23%), or on the voice (11-20 of 72 each). A logistic fit (standardised) gives -0.91 for the nucleus frames and 0.5 or less for everything else. So it is not a "short vowel inside a slow syllable" coupling problem; it is a phone-specific minimum.
- **A blanket vowel floor is wrong.** Forcing every nucleus token to >= 3 / 4 frames (before the length scale) lengthens clips 11 / 19% (180 -> 200 / 214 frames) and **raises** the error elsewhere: coda errors 0.49 -> 1.01 -> 1.69% of all syllables, any mismatch for non-e/i vowels that had <= 2 frames 1.5 -> 2.9 -> 6.2%; the e/i vowel errors barely move (6.0 -> 5.5 -> 5.3%).
- **A targeted floor works for the types where speakers really say e** (`tmp/review/vowel_render2.py`, 30 sentences x 4 voices x 4 seeds, only the nucleus of e before ng/k floored at 3 or 4 frames, deployed / floor 3 / floor 4): `geng` 15 -> 3 -> 1 wrong of 48, `zeng` 6 -> 0 -> 0 of 48, `ceng` 10 -> 7 -> 6 of 64, `leng` 2 -> 1 -> 0 of 48 (together 33 -> 11 -> 7, of 208 renders); the other 28 sentence syllables are unchanged (any mismatch 4.08 -> 3.89 -> 4.17%) and the utterance grows only 0.7 / 1.4% (182.7 -> 184.0 / 185.3 frames). It does **not** fix `seng` (49 -> 46 -> 33 of 96) or `peng` (21 -> 19 -> 13 of 32) and it **breaks `heng`** (7 -> 27 -> 29 of 32 heard as `hing`). Those three are words that many speakers say with i (輕 hing1, 成 sing4, 平 ping4), so a "right" reading there is the recogniser's convention and not an acoustic truth; the real-audio baseline is in 7.1 once the probe in 7.1 has run. A floor that is the same for every phone is wrong in both directions; the right size is per phone and context.
- **Not a mix problem, not a voice problem, not a prosody problem** (section 6 showed the same for 正). It is a relation between a phone and its sampled duration.
- **Listening (user, page `/e/`, `tmp/review/vowel_page.py`, key `tmp/review/vowel2/blind_key.json`; 14 rows, deployed against floor 3 of the e before ng/k, same text / voice / seed; direction "more e").** The user sent 13 picks for 14 rows without row labels; read in order as E1-E13 (E14 unanswered; **E1-E6 were re-sent with labels on 2026-11-11 and match this reading exactly, so the skipped row is one of E7-E14 and the mapping of E7-E13 below is still unconfirmed**: over every possible skipped row the ears agree with run22 in 6 to 9 of the 9-10 rows where it distinguishes the versions, so the direction holds whatever the skip, the size does not). Unblinded: in the 6 decided rows where run22 heard the deployed take as the i reading and the floor-3 take as the e reading (`geng`, `zeng`, `ceng`), floor 3 was picked 4 times (E2 ceng, E3 geng, E4 ceng, E10 zeng) and the deployed take 2 times (E7 geng yue-low-1, E9 zeng yue-high-1); E12 (geng, zoeng) was "same". In the 3 control rows (both versions heard right) 2 deployed / 1 floor, i.e. noise. `seng` (2 rows): floor picked once (E1), deployed once (E8). `heng` (E11, yue-high-1): deployed picked as more e, as run22 says (floor 3 gives `hing`); the second `heng` row was not answered. So the ears side with the recogniser in 6 of the 9 rows where it distinguishes the versions and against it in 3 (sign test p = 0.25: neither proof nor refutation). Reading: a floor of 3 helps in about two out of three takes of the real-e types and does not hurt the controls, it does not help every take, and for `heng` the longer vowel really does sound less e. So the size of a minimum duration is not one number: it depends on the phone and its context, in both directions.

### 7.1 Where does the error come from: the durations or the features? (teacher-forced durations, 2026-11-11)

Test (`tmp/review/forced_render2.py`, `forced_analyse*.py`; data `tmp/review/forced2/`): 160 rows of the local Cantonese subset (`~/data_local/yue_subset`, texts with an e + ng syllable; the audio is clean, run22 hears 0.5% of its syllables differently from the g2p reading, so it is teacher or studio speech, not natural recordings) rendered with set C, the row's own x-vector, length scale 1.0, four ways: the **real audio**; **forced** = the row's own MAS durations (encoder means against the row's `decoder_h`, the training recipe, no pause bonus) with the deployed prosody (0.75); **forcedm** = the same durations, no ProsodyCFM (strength 0); **sampled** = the duration sampler, 3 seeds. 166 e + ng syllables in the real clips (498 sampled).

| e + ng syllables, run22 heard the vowel as another vowel | n | vowel-only error | any mismatch |
|---|---|---|---|
| real audio | 166 | 1.2% | 1.2% |
| **forced** (real durations, ProsodyCFM on) | 166 | **1.8%** | 4.8% |
| forced, encoder mean only | 166 | 2.4% | 6.0% |
| **sampled** durations | 498 | **6.4%** | 8.4% |

- **The feature side is fine.** Given the real alignment the same ProsodyCFM + frozen decoder renders e before ng correctly 98% of the time, **including 1- and 2-frame vowels** (forced error 2.6% at 1 frame, 1.4% at 2 frames, 2.2% at 3; 66% of the real e + ng nuclei are <= 2 frames: real alignments are as short as the sampler's, 79% of a / o / aa / i nuclei are <= 2 frames in the real alignments, 85% sampled). A 2-frame vowel is not too short for the decoder. (Nucleus-error for all 607 e/i syllables: real 0.3%, forced 0.7%, sampled 1.8%.)
- **The sampled durations cost 3.5 times as many vowel errors** (6.4% against 1.8%; pooled Fisher p about 0.03), at a nucleus length that is on average no shorter (2.07 frames sampled, 2.21 real). At a 2-frame nucleus: forced 1.4%, sampled 9.3%. So the **absolute nucleus length is not the cause**; section 7's dependence on it was real but confounded with how the draw arrived at it.
- **What the failing draws have in common (weak).** Pairing every sampled syllable with the same syllable of its real clip: the error does not follow (sampled nucleus - real nucleus) (7.7 / 5.0 / 7.2 / 7.2 / 0.0% for <= -2 / -1 / 0 / +1 / >= +2 frames), it follows the **vowel region** (blank + nucleus + blank): 11.3% when it is 2 or more frames shorter than the real one (n = 115) against 4-5% otherwise (n = 380; Fisher p = 0.03, one of several cuts looked at, so treat it as a lead). The mean durations of the neighbours are the same in real and sampled (blank before 2.33 / 2.13, nucleus 2.21 / 2.07, blank after 2.13 / 2.00, coda 1.78 / 1.70) and their correlations are as weak in the real alignments (nucleus against the next blank 0.12 real, 0.17 sampled), so the independence of the draws is not visibly different from the data in these statistics.
- **Rejected: a 25 Hz grid.** CosyVoice's speech tokens are 25 Hz, so real `decoder_h` could prefer boundaries on even frames. The real MAS boundaries are 48.6% even, the sampled 49.8%: no grid.
- **The sampler is 6% faster than the alignments it is trained on** (118.0 against 125.8 frames per sentence at length scale 1.0); the deployed 1.1 compensates the mean, not the local variation.
- **It is not the noise of the draw (`tmp/review/forced_render3.py`, `forced_analyse3.py`; first 100 of the same rows, 3 seeds, same prosody noise).** e + ng vowel-only errors, real audio 1.0% (n 105), forced real durations 1.9% (105): sampled 7.0% (315); **no noise on the vowel nuclei 6.7%**; **no noise on any phone or blank token (the model's median durations) 7.3%**; a bounded shared tempo draw (rho 0.9, |a| <= 1, the `pace_variation` knob of 5.4) instead of per-token noise 5.7% (seed CV of the sentence length 6.1% against 2.9% for the independent draws). All e/i syllables: forced 0.77%, sampled 1.88%, no-nucleus-noise 1.88%, no phone noise 2.22%, shared 1.53%. So removing, shrinking or coupling the duration noise does **not** bring the error back to the forced level; the **expected** durations of the sampler differ from the clip's own alignment in a way that matters (vowel region 6.1 frames sampled or median against 6.5 real, sentence 120.7 against 128.3 frames), and the clip's own durations carry information the text does not (the vowel region of the same syllable: the failing draws are the ones 2 or more frames shorter than that clip's).
- **Nor the pace (`tmp/review/forced_render4.py`).** Length scale 1.063 (mean sentence length 127.8 frames against 128.3 real; vowel nucleus 2.20 against 2.15, region 6.58 against 6.52, nuclei <= 2 frames 69% against 70%: **every marginal matches the real alignments**) leaves the e + ng error at **7.9%** with the usual draws and **7.6%** with median durations (forced real durations 1.9%).
- **The failures are a few brittle instances.** *(Annotation 2026-11-11, section 9.8: the instances are persistent, but the "1-frame change of the neighbouring durations" explanation below was a correlation; editing the counts by hand did not move the errors.)* Of 105 e + ng instances (rows 0-99) 7 fail in at least 2 of 3 seeds with median durations, 5 with matched pace, 5 with the usual draws (4 shared between the first two); with the clip's own durations 2 instances fail (both also fail with the median ones). The same instances fail whatever the noise, the failing ones are `meng` (2), `zeng` (2), `geng`, `seng`, `heng`, and their median durations differ from the real ones by one frame in a blank or the nucleus (row 35 `zeng`: median 3 2 4 against real 3 2 3 for blank / nucleus / blank; row 28 `meng`: 3 2 3 against 4 2 4; row 63 `meng`: 2 1 4 against 4 1 2). So the vowel quality in these contexts flips on a 1-frame change of the neighbouring durations, and the durations the feature stages were trained with (MAS, consistent with the real acoustics) are not the ones they get at inference.
- **Reading (a hypothesis, not tested).** Both feature stages are trained only on durations that are perfectly consistent with the target (`decoder_h` aligned by MAS); the sampler's durations are never exactly that, and in a few contexts the rendering is brittle to the difference. No inference-side knob tried here (floor, no noise, shared noise, pace) removes it; what removes it is the clip's own alignment. The cure to try is at training time: **train the feature stages on durations that are not the ground truth** (jitter or sampled durations with the target warped to them), with an e / i vowel-quality term, and measure this same table. Section 7.2 ran it for ProsodyCFM: **negative**. Section 8 carries the consequence.

### 7.2 The ProsodyCFM jitter experiment (2026-11-11): negative, and ProsodyCFM is not where the error is

Hypothesis of 7.1: ProsodyCFM is trained only on durations that match its target, so it is brittle to the sampler's. Test: fine-tune the shipped set A ProsodyCFM (`checkpoints/best/prosody_cfm_mix1.pt`, epoch 60, val 0.1951) for 16 more epochs on the cached prosody rows (`~/teacher/prosody_cache_{teacher,corpus}.pt`, 25,381 pooled rows per epoch, lr 1e-4), **control** (no change) and **jitter** (`jyutvoice/prosody/duration_jitter.py`: 70% of the rows get their token durations multiplied by exp(N(0, 0.3)), rounded, at least 1 frame, tokens of 8 frames or more use 0.1; the target `decoder_h` is warped segment by segment to the new durations; `--dur-jitter-prob 0.7 --dur-jitter-sigma 0.3` in `scripts/train_prosody_cfm.py`, default off, 6 unit tests). Then render and decode (run22) the same 30 sentences with an e + ng/k syllable x 4 voices x 4 seeds (set A ONNX, length scale 1.0, deployed settings, no floor; scripts `tmp/review/jit_render.py`, `jit_analyse.py`, `jit_train/`; the same seeds give the same sampled durations in every variant, so the comparison is paired). 576 e + ng/k syllables, 74% of them <= 2 frames.

| e before ng / k, run22 heard the vowel as another vowel | errors / 576 | any mismatch | other syllables, vowel-only |
|---|---|---|---|
| shipped ProsodyCFM (baseline, strength 0.75) | 19 (3.3%) | 8.9% | 1.97% |
| control fine-tune (no jitter) | 23 (4.0%) | 9.5% | 1.97% |
| **jitter fine-tune** | 22 (3.8%) | 9.5% | 1.92% |
| baseline at prosody strength 0 (encoder mean only, ProsodyCFM off) | 20 (3.5%) | 10.8% | 1.89% |
| baseline at prosody strength 1.0 | 20 (3.5%) | 8.5% | 1.97% |

- **Jitter does nothing to this error.** Paired against the baseline: control 0 fixed, 4 broken, 19 wrong in both (Fisher p 0.64); jitter 2 fixed, 5 broken, **17 of the 19 baseline failures fail again** (p 0.75). By type, baseline / jitter: `seng` 9 / 11 of 96, `peng` 5 / 4 of 32, `zeng` 2 / 3 of 48, `geng` 2 / 2 of 48, `heng` 1 / 1 of 32, the other eight types 0 / 1.
- **ProsodyCFM does not carry the error at all.** Switching it off (strength 0) gives 20 of 576, switching it fully on (1.0) 20 of 576, the deployed 0.75 gives 19; paired, strength 0 against 0.75 is 5 fixed, 4 broken, 15 wrong in both. This agrees with the zeng sweep of section 6 (9 / 7 / 6 / 6 / 8 of 48 for strength 0 to 1) and means **no change to ProsodyCFM, including the e / i vowel-quality term I proposed for it, can fix this error**. I should have drawn that consequence from section 6 before choosing the experiment.
- **Training did what it should otherwise.** Sampled R2 on the corpus rows 0.715 control, 0.706 jitter (shipped 0.713 at the first eval); std ratio 0.967 / 0.961; delta ratio 1.095 / 1.085; best val 0.1902 / 0.1925 (clean rows, slightly worse with jitter as expected). Caveat on the experiment itself: fine-tuning from the shipped weights is gentle (mean |log-mel| difference between the renders of the variants at the same seed 0.19-0.24, against 4.1 between two voices), so it shows that **this** change leaves the error alone; the strength sweep is what shows no ProsodyCFM can matter.
- **Where it is, then.** With ProsodyCFM off, the decoder input is the encoder mean of every token repeated for its frame count. That sequence depends on the durations only through the counts, and the same counts that the clip's own alignment gives render correctly (7.1: 2.4% at strength 0 with forced real durations), the sampler's give 3.5 times as many errors. So the cause is the **interaction of the counts with the encoder means and the frozen decoder** (the decoder's reading of a 1-frame vowel between two blanks, with fixed position-indexed noise), not the learned prosody. Remaining levers, none tested: (1) the **duration side**: the sampler's joint pattern of blank / nucleus / blank (7.1: 11.3% when the region is 2 or more frames shorter than the real one) and its 6% speed; (2) the **decoder side**: a decoder trained or distilled on jittered durations against real mels is the place where the jitter augmentation can still act (the IntMeanFlow-style student of 8.3 should take this table as one of its gates); (3) the **encoder-mean anchor** (`mu_x`) made more separable for e against i. The targeted floor (8.2) stays the only measured mitigation.

## 8. Pre-training check: control / inpainting, duration and phone, speed (2026-11-11)

The user's three requirements for the text-side flow models before the next training run: (1) control and inpainting, (2) good prosody and duration, and the jing case says duration and phone are closely related, (3) speed (important). "Measured" = a number from a probe in this repo; "proposed" = a design, nothing trained.

### 8.1 Control and inpainting

**Today.** Neither net takes the clean values of any part of the utterance, so there is no inpainting; "control" is an override applied after sampling (SSML pauses / rate / volume / phoneme, `api/`) plus the semantic control channels of `semantic-prosody.md` (per-unit energy and pitch with known-flags, ProsodyCFM only, not the duration sampler).

**The frozen decoder is local enough (measured, `tmp/review/inpaint_probe.py`; 2 voices x 3 sentences of 156-249 frames, mean |log-mel difference| per frame, no listening).** The decoder is deterministic (two decodes of the same input: difference 0.00000). Replacing 16 frames (0.32 s) of `mu_y` by other frames of the same utterance changes the mel inside the span by 2.36, **at 1-3 frames outside 0.67, at 4-16 frames 0.21, at 17-32 0.14, at 65 and more 0.115**; for scale, CFM-5 against CFM-10 on the same input is 0.287. If the edit changes the length (+8 frames) the tail shifts against the decoder's **fixed per-position noise** (`rand_noise[:, :, :T]`) and the whole tail changes by 0.56-0.67 whatever the distance (the noise misalignment, about twice the CFM-5 / CFM-10 gap); **giving the tail its own noise back (`rand_noise` built so that the preserved frames keep their noise) brings it to 0.27 at 4-16 frames and 0.12-0.15 at 17 frames and more**, the same as a same-length edit; the 1-3 frames at the seam move by 1.1-1.2 (a transition: crossfade or re-render a margin). So at the decoder no training is needed for an edit: keep the noise of the preserved frames, optionally paste the original mel outside the edit. Not yet heard.

**What has to be trained (proposed): masked-context conditioning in both nets, in the run that is planned anyway.**
- Duration sampler: a zero-initialised input `ctx_proj: Conv1d(2, 256, 1)` of (clean log-duration, known flag) per token, added to `cond` before the dilated blocks (`extract_cond`; receptive field 61 tokens, so a whole short sentence); ProsodyCFM: a zero-initialised `Conv1d(80 + 1, 256, 1)` of (clean `decoder_h` frame, known flag), added to `cond` before its blocks (receptive field 85 frames = +-0.84 s, so utterance-level context needs a **pooled summary** of the known frames as a second input).
- Training masks, random per row, loss only on the unknown positions: a contiguous span (1-60%) for inpainting; a prefix (0-40%) for prompt / continuation, which is what CosyVoice's own flow does with its mel prompt; sparse per-unit clamps (durations, energy, pitch of chosen words) for control, the semantic stream's `ctrl` channels with known-flags are the same idea; no context at all in about 30% of the rows, which is exactly the shipped behaviour (zero-init makes step 0 identical to the shipped models, as `sem_film` already does).
- One mechanism, four uses: inpainting (edit a word, keep the rest), **in-context pace and delivery from a prompt clip** (the user's point 2 of 2026-11-11: pace and timbre from sampling and context, not the x-vector; R10 / R12 need exactly this input), exact control (clamp a pause, a word duration, a pitch peak), and **chunked streaming** (the next sentence is generated with the previous one's frames as the prefix, continuity for free).
- Cost: well under 0.1M parameters, no inference cost except two small convolutions; the API has to keep the state of a generation (tokens, durations, features, decoder noise) to edit it; editing a real recording would also need the speech tokenizer, the flow encoder and MAS (not planned).
- Limit: both nets are pointwise in the noisy state, so inside a long masked span the frames are still independent given the conditioning (continuity comes from the context at the seam); for long spans R2 / R11 are needed. Short spans (a word, a phrase) are the intended use.

### 8.2 Duration and phone

What the jing case showed (sections 6, 7, 7.1; all by the run22 recogniser and one listener, the ears agree with it in 6 of 9 distinguishing rows):
1. It is real and **concentrated**: e before ng or k, a few syllable types (about 5% of e + ng instances fail consistently); the other vowels are not affected.
2. **The feature stage can render e + ng correctly with 1-2 frame vowels** when it gets the clip's own alignment (1.8% error against 1.2% for the real audio), so a short vowel is not too short for the frozen decoder.
3. The sampler's durations give 3.5 times the error, **whatever its noise** (no noise on the nuclei 6.7%, none on any token 7.3%, a shared tempo draw 5.7%, usual 7.0%) and **whatever its pace and marginals** (matched: 7.6-7.9%). A blanket floor is wrong, a targeted floor on e before ng is right for `geng` `zeng` `ceng` `leng` (33 -> 11 wrong of 208 renders) and wrong for `heng` (breaks it): the right minimum depends on phone and context.
4. The failures are a few brittle instances that flip on a 1-frame change of the neighbouring durations. *(Superseded by 9.8: persistent cells; the duration-flip account is not supported.)*

So "duration and phone are closely related" is true in this sense: the realised vowel depends on the exact local durations, and the stages that render it were only ever trained on durations that are consistent with the target. Proposed, in this order of cost:
- **Inference guard now (default off):** the targeted floor (e before ng or k >= 3 frames before the length scale) helps about 2 of 3 takes of the real-e types; it needs the user's call because `heng` gets worse; per-phone minimums would come from the training alignments' low quantiles, not a global number.
- **Train ProsodyCFM on non-ground-truth durations: tested, negative (7.2).** Jitter fine-tuning left the e + ng error where it was (19 -> 22 of 576, 17 of 19 failures repeat), and ProsodyCFM is not the carrier (strength 0 / 0.75 / 1.0: 20 / 19 / 20). Dropped from the next run, and so is the e / i vowel-quality term for ProsodyCFM. What is left to try are the duration pattern, a decoder trained or distilled on jittered durations (the student of 8.3), and a more separable encoder mean.
- **Keep the order durations first, features given durations** (it is the right one: the features need the durations), **and make the two share the utterance latent z** (R11) so pace and delivery are one draw; this does not by itself fix the jing case (shared noise: 5.7% against 7.0%).
- **Duration model details to carry into the next run:** the sampler is 6% faster than its alignments at length scale 1.0 (118.0 against 125.8 frames per sentence; the deployed 1.1 hides it), a masked norm instead of `GroupNorm(1, C)` (R3, padding sensitivity), and the explicit rate scalar R6 as the pace anchor once the x-vector stops carrying pace (R10).

### 8.3 Speed

Measured costs (`inference-and-api.md`, `decisions-and-known-issues.md`): the ONNX text side (encoder, sampler, ProsodyCFM) is **0.03-0.06 s per sentence** on the CPU; a 5.4 s sentence takes 7.5 s in total with CFM-10 (decoder 6.3 s, HiFT about 1 s) and 1.3 s with a 1-step MeanFlow decoder (decoder 0.27 s; HiFT then 75-80% of the call); estimator 661 GFLOP (CFM-10 with guidance) against 33 GFLOP (1 step) per 5 s of mel; HiFT 30.5 GFLOP per second of audio (about 150 per 5 s); ProsodyCFM one pass about 1.6 GFLOP per 5 s. On the GPU the decoder costs 340-450 ms whatever the length up to 14 s (13k kernel launches), so fewer steps help there too.

Consequences for the architecture (proposed):
- **The text-side models are not the speed problem and must stay that way.** The additions above cost nothing measurable: the context input is two small convolutions; R2 (the nets see the noisy state, 10 steps) would add about 16 GFLOP, +7% of a call with a 1-step decoder, +3% at 4 steps; keep both nets pointwise-cheap (about 6M and 2.4M) and few-step (ProsodyCFM at 2-4 steps is a later distillation of a 3.6M net, cheap).
- **The levers are the frozen parts, and they do not depend on retraining the text side** (the interface `decoder_h` stays): (1) the decoder to 1 step: the existing MeanFlow weights are voice-dependent (hiss on bright voices by ear, 2026-11-10), so the way is the IntMeanFlow-style distillation of our own student from the frozen CosyVoice2 flow, gated by R8 error, similarity, DNSMOS and high-band energy per voice, then blind listening; (2) **HiFT becomes the bottleneck after that (75-80% of the call)**: a lighter vocoder trained on the decoder's own mel (Vocos-type, 13.5M, reported about 29x faster on a CPU, not compared with HiFT's iSTFT head) has to be measured before anything else about speed is decided; (3) streaming through the prefix context of 8.1 gives a short time to first audio without a different decoder.
- Order that keeps the training run unblocked: the next text-side run (context input, shared latent; the jittered-duration ProsodyCFM training was tested and dropped, 7.2) and the decoder distillation can run in parallel; the vocoder study first measures, then decides.

### 8.4 What I need from the user

1. Put the masked-context input (8.1) into the next run of both nets, zero-initialised from the shipped checkpoints? (recommended)
2. ~~Run the small ProsodyCFM experiment of 8.2~~ (done 2026-11-11, negative, 7.2: nothing to decide; the jitter code stays in the repository, default off).
3. The targeted floor as an option (default off)? It breaks `heng`.
4. Go ahead with the IntMeanFlow-style decoder distillation (asked on 2026-11-10, unanswered) and a measurement-only vocoder study?
5. Page `/e/`: which row was missing (13 picks for 14 rows)?
6. Text-side options from section 9.5 (keep blanks; a final embedding on nucleus / coda; soft upsampling test; tone gate): which go into the architecture before any training?

## 9. Mandarin / Cantonese diffusion and flow TTS: text units, blanks, duration, prosody (web research 2026-11-11)

Asked by the user before any training: how other Cantonese / Mandarin-capable diffusion or flow TTS handle duration and prosody, how they process phones and text in the text encoder, and whether anyone else uses blank tokens. Three research agents read papers and repository code (every cell below was READ on the page or in the code by an agent; I did not re-open the sources, and the agents' fetch tool passes pages through a small summarising model, so re-open a page before quoting a number); a fourth read arXiv 2606.16417 (Joycent). Marked INFERRED where a statement is a reading and not a fact on a page. Nothing here was trained or changed.

### 9.1 Blank tokens

| system | blanks | reason given / evidence | source |
|---|---|---|---|
| Glow-TTS | optional (`add_blank`, `configs/base_blank.json`) | README: "to improve pronunciation"; paper silent; no numbers | 2005.11129, repo README |
| Grad-TTS, Matcha-TTS | yes (default on, id 0 or `len(symbols)`) | Matcha wiki: from "multiple states per phone in a HMM", the extra state is "a placeholder for the MAS"; no ablation | 2105.06337, 2309.03199, Matcha wiki |
| VITS | yes | "following the implementation of Glow-TTS", no reason | 2106.06103 |
| VITS2 | **no** | lists the blank token among VITS's problems, "computational efficiency would be improved"; MOS 4.47 vs 4.38 (LJ Speech), confounded (linear spectrogram also dropped) | 2307.16430 |
| Bert-VITS2 (zh and the Cantonese fork), MeloTTS zh, Piper, icefall Matcha-zh, StableTTS | yes | no reason; Bert-VITS2 gives blanks tone 0 and language 0 | repos |
| PaddleSpeech VITS | optional; **one blank per syllable** (after each final), not per phone | pretrained CSMSC model has it | `zh_frontend.py` |
| ESPnet CSMSC VITS, vits_chinese | no | no reason | repos |
| GPT-SoVITS | config key present, **unused** in code; length comes from 25 Hz semantic tokens | | repo |
| StyleTTS 2, Kokoro, FastSpeech 2, DiffSinger, Mega-TTS 3 | no (external aligner) | | repos |
| F5 / E2 / ZipVoice | no blanks; **filler tokens appended to the mel length** (ZipVoice: each token repeated floor(T/N) times first) | ZipVoice: without the uniform repeat WER 1.69 -> 20.19 | 2410.06885, 2406.18009, 2506.13053 |
| MaskGCT, CosyVoice 1/2/3, Seed-TTS, IndexTTS, Fish, MiniMax, Qwen3-TTS | none (text is a prefix or an LLM input) | | papers |

- **Ours (4.0% vs 8.7% syllable error with and without blanks) is the only blank-vs-no-blank number any agent found, for any language.** Most systems that train with MAS keep blanks; those with an external aligner or no alignment do not.
- A blank is an ordinary token with its own duration everywhere: `ceil(exp(logw) * length_scale)` in VITS / Bert-VITS2 / MeloTTS / Piper, `ceil(w) * length_scale` in Grad-TTS / Matcha; MAS is "monotonic and surjective" (2105.06337), so a blank takes at least 1 frame (INFERRED from the code read).
- The only reported downside: MAGIC-TTS appendix B (2604.21164): in a probe of the VITS-based YourTTS, setting blank durations to zero (positive only after word gaps) degraded quality and rhythm transfer; their reading is that blank durations are internal scaffolding, not clean controls.
- Our own numbers (`forced2` data, set C, real alignments of 160 rows, 3-seed sampler; e or i before ng / k): vowel region (blank + nucleus + blank) real **e 6.66 / i 5.75 frames**, sampled **e 6.19 / i 5.31**; nucleus token alone real 2.21 / 2.00, sampled 2.07 / 1.79. So the e/i length contrast (e before ng/k is the long [E:], i the short one, per the Cantonese phonology sources the agent read) is about 1 frame and lives mostly in the blanks; the sampler keeps it but runs about half a frame short (its e, 6.19, is closer to the real i, 5.75, than to the real e, 6.66). Descriptive, n(i) = 71 real, not a causal test; it fits 7.1 (the error follows the vowel region) and the targeted floor.

### 9.2 Text units and tone

| system | unit | tone | added to the token embedding | source |
|---|---|---|---|---|
| ours | Jyutping initial / nucleus / coda, blanks | separate id, **summed** | + language + word_pos + syllable_pos | |
| Bert-VITS2 zh, MeloTTS zh | initial / final | separate list, **summed** (tone 0 on blanks) | + language + BERT 1024-d projections (zh only) | repos |
| Mega-TTS 3 (zh + en) | phone | separate tensor, summed | + phone-position embedding | 2502.18924, repo |
| PaddleSpeech FastSpeech 2 | initial / final | separate `tone_ids`, added **after** the encoder (before duration / pitch / energy) | | repo |
| Kokoro-zh v1.1, AMNet | initial / final | separate **token** after the final (AMNet: removing tone MOS 4.11 -> 4.02, intervals overlap) | | misaki, 2504.09225 |
| GPT-SoVITS (zh, yue), ESPnet CSMSC, vits_chinese, StableTTS, icefall Matcha-zh, ZipVoice | initial + final | **fused** into the final or syllable (`Yeoi5`, `a1`, `zhong1`) | GPT-SoVITS AR stage adds BERT for zh only | repos |
| F5-TTS | full toned pinyin syllable (one vocab token each, tone sandhi on) plus a space token before each Chinese syllable | fused | | 2410.06885 |
| Cantonese: Bert-VITS2-Cantonese, GPT-SoVITS yue, PaddleSpeech canton | **initial + whole final** (`eng`, `ek`, `aak`; nucleus and coda stay together) | separate (Bert-VITS2-Cantonese) or fused (the other two); no entering-tone special case in any | pyjyutping / ToJyutping | repos |
| canto-tts-nano | Jyutping onset / rime / tone tokens | separate tokens | CER 11.82%, tone accuracy 84.22% (self-reported, Qwen3-ASR judge, 100 sentences) | HF card |
| CosyVoice 1/2/3, SoulX, MiniMax, Fish S2, Step, MOSS v1.5 | characters (BPE) + a dialect tag or prompt; **no Jyutping** | none | Cantonese WER 30-34 (MiniMax, Fish S2), CER 9.8-19.5 (SoulX), MER 10.3 after 12k h of fine-tuning (CosyVoice2-Yue) vs 14.4 zero-shot | 2505.07916, 2603.08823, 2510.23541, 2509.03959 |

- **Ablations on tone:** separate tone embedding summed with the phone vs a separate token: comparable MOS (CH 4.34 vs 4.35, 2110.07187); split embeddings judged best (2210.11429, figures only). **No controlled fused-vs-separate ablation exists for Mandarin or Cantonese**, so our separate summed tone (Bert-VITS2 style) is as well supported as the alternatives.
- **Only we split nucleus from coda** among the Cantonese front ends found; the other three keep the final whole. INFERRED link to the e/i error (a rhyme-level cue absent from our nucleus token); cheap test: an extra summed embedding of the Jyutping final (about 58 finals) on the nucleus and coda tokens.
- Nobody else uses word- or syllable-position ids (Mega-TTS 3 has a phone index). Prosodic-boundary tags #1-#4 enter as pause tokens only (vits_chinese, PaddleSpeech `rhy`); DurIAN: Mandarin MOS 3.890 with automatic boundaries, 3.808 manual, 2.799 none (2206.07956): large for Mandarin; there is no Cantonese counterpart. Bai 2022 (CanTTS, Tacotron 2): a classifier label for question / statement took perceived rising intonation on declarative questions from 21.8% to 85-98% (Interspeech 2022).
- Large-model Cantonese accuracy and tone: CanTTSo (Princeton thesis 2026; the agent described it as on the JyutVoice framework, which I have not verified): frozen CosyVoice2 flow decoder (71.3M) + trained 7.2M text encoder and duration predictor on ZoengjyutGaai: tonal accuracy 0.365 against Google 0.610, CER 0.791 against 0.743; the author blames the frozen decoder (metric undefined on the page). **We have no reliable tone metric** (run22's tone labels are unreliable), so a tone gate does not exist yet.

### 9.3 Duration and prosody in the systems that matter here

| family | duration | prosody | source |
|---|---|---|---|
| Glow-TTS, Grad-TTS, Matcha | deterministic, 2-conv, log-MSE from MAS, stop-gradient | none | papers |
| VITS family (Bert-VITS2, MeloTTS, Piper) | stochastic flow duration predictor; Bert-VITS2 blends it with a deterministic one (`sdp_ratio`, default 0) | Bert-VITS2: reference encoder + word-level BERT | 2106.06103, repo |
| StyleTTS 2, ProsodyFlow, ReaFlow-TTS | duration, F0 and energy read one style latent z (section 5.2) | same z | 2306.07691 |
| Mega-TTS 3 | external aligner; one anchor frame per phoneme, mask token elsewhere; phoneme-level pace by scaling anchor times; minimum durations for pause tokens | accent CFG | 2502.18924 |
| F5 / E2 / ZipVoice / MaskGCT / DiTTo / Seed-DiT | total length only (reference ratio, or a total-length predictor) | from data and prompt; MaskGCT: semantic tokens make prosody hard "especially for tonally rich languages" | papers |
| IndexTTS2 | embedding of the target token count tied to the positional table, **zeroed 30% of the time** so one model serves free and fixed length | | 2506.21619 |
| MOSS-TTS, Spark-TTS | `tokens=N` prompt (12.5 tok/s, mean error 0.71% zh); Spark: syllables per second, 5 levels or a number | | 2603.18090, 2503.01710 |
| Joycent (accent TTS, Singapore Mandarin) | Grad-TTS monotonic aligner, details not given | accent and speaker via conditional layer norm **inside the text encoder** (blocks 1 and 6); encoder-only: accent accuracy 0.44 against decoder-only 0.02; RTF 0.069 on an A5000 | 2606.16417 |

### 9.4 Short phones and ground-truth vs predicted durations

- No paper names the "short vowel gets the wrong quality" problem. Closest:
  - **TalkNet** (2005.05514): durations between adjacent characters randomly shifted with the total preserved, because predictor errors exist; no ablation. This is the idea of `jyutvoice/prosody/duration_jitter.py` (section 7.2, which found no effect on this error).
  - **Non-Attentive Tacotron** (2010.04301): training uses target durations; **Gaussian upsampling with a learned range per token** instead of hard repeat. A soft expansion removes the hard 1-frame boundaries the decoder sees; untested here (an inference-only test: smooth `mu_y` across token boundaries, then re-measure the 576-render table).
  - Rossenbach 2023 (2310.08132): TTS duration distributions differ from real ones; a random-walk shift toward real ones helped an ASR trained on the synthetic speech.
- Cantonese phonology (Wikipedia, Interspeech 2004 / 2011 papers read by the agent): entering tones end in an unreleased p / t / k and are shorter; vowel length is contrastive (long [E:] in `eng` / `ek` against short in `ing` / `ik`); listeners perceive vowel duration categorically.

### 9.5 What it means for the next run (options, none decided)

1. **Keep the blanks.** Our ablation is the only evidence found, most MAS-trained Chinese systems keep them, and the one system that dropped them (VITS2) has a confounded result. Known cost: each blank has at least 1 frame and its own noisy duration, so a vowel's length is the sum of three tokens (9.1).
2. **A final (rhyme) embedding on nucleus and coda tokens** (summed, like word_pos): cheap, encoder-only, matches what every other Cantonese front end does by keeping the final whole. Needs an encoder retraining.
3. **Soft (Gaussian) upsampling instead of hard repeat** in the expand step: testable without training.
4. **A tone gate**: a tone accuracy metric we trust (none today) before any claim about tone, given CanTTSo's 0.365 with a frozen decoder.
5. **Entering-tone flag** (a checked-syllable feature): backed by phonetics, no precedent in any codebase; low priority.
6. **From Joycent:** where speaker / style conditioning enters the text encoder matters (encoder-only beat decoder-only for accent), relevant to R10's rewiring.
7. **From IndexTTS2:** a total-length or rate embedding dropped 30% of the time lets one model serve free and fixed length (fits R6 and the masked-context input of 8.1).

Not found: any controlled blank on/off ablation for Chinese or Cantonese; fused-vs-separate tone ablation; Cantonese sentence-final-particle prosody work; BERT-for-duration in Chinese; any F5 / ZipVoice Cantonese checkpoint.

### 9.6 The user's diagnosis (2026-11-11): the short-phone problem comes from splitting the syllable into tokens and from an encoder that is independent of duration

Checked against the 576 e + ng/k renders of section 7.2 (`tmp/review/region_probe.py`; set A, length scale 1.0; the five variants of 7.2 share their durations, so pooled numbers are not independent evidence). The error follows the **blanks around the vowel** more than the nucleus token:

| baseline (19 errors in 576) | error | n |
|---|---|---|
| nucleus 1 / 2 / 3 / 4+ frames | 1.3% / 3.3% / 6.4% / 2.4% | 151 / 275 / 109 / 41 |
| the two blanks together 2 / 3 / 4 / 5 / 6+ frames | 8.6% / 4.2% / 3.4% / 1.6% / 2.1% | 58 / 95 / 149 / 128 / 146 |
| nucleus 2 frames: blanks sum <= 3, against >= 5 | 5.6%, against 0.8% | 71, 132 (Fisher p 0.05) |
| nucleus 3 frames: blanks sum <= 3, against >= 5 | 11.8%, against 5.0% | 34, 60 |
| region <= 5 frames with a nucleus of 3 or more (blanks of about 1 frame) | 20% (pooled over the variants 24%) | 15 (75) |
| blank before the nucleus 1 / 2 / 3 / 4+ frames | 6.1% / 4.8% / 0.7% / 1.5% | 114 / 186 / 141 / 135 |

- **The shortest nuclei (1 frame) are the safest here; the worst pattern is a nucleus of 3 frames squeezed between 1-frame blanks.** With blanks of 3 frames or fewer in total, 9 of 153 fail; with 4 or more, 10 of 423 (p 0.06). The 19 baseline errors are mostly `seng` and `peng` with a 1-frame blank and a 1-frame ng coda after the vowel (e.g. `seng` (blank, nucleus, blank, coda) = 1,3,1,1). *(Annotation 2026-11-11: this association was tested as a cause in 9.8 and is NOT causal; flooring the blanks to 2 or 3 frames leaves the errors at 19 and 16 of 576.)* This revises the section 7 / 7.1 wording "nucleus too short": the blanks carry the transitions into and out of the vowel, and the sampler draws the three tokens independently.
- It fits the rest of the evidence: the error is already present with ProsodyCFM off (7.2), the clip's own alignment (boundaries where the features change) renders correctly, the brittle instances of 7.1 differ from the real alignment by one frame in a blank or the nucleus, and all three open Cantonese front ends keep nucleus and coda in one token (9.2).
- **What is not separated yet:** "token splitting" and "the phone encoder is independent of duration" both fit. `mu_x` of the token `e` is the same vector whatever the durations, so the decoder gets a step function of three constant segments; the only duration-aware stage after the expansion is ProsodyCFM, which follows `mu_y` (strength 1.0 gives the same error) and was trained on alignment-consistent durations. Direct tests without training: floor the blanks around the vowel (not the nucleus) in e + ng/k syllables and re-measure; smooth the step function (9.4) and re-measure.
- **Architecture consequences (options):** (a) onset + final tokens (nucleus and coda in one token, as the other Cantonese front ends), the inner timing left to a duration-aware stage; (b) a duration-aware stage between the expansion and the decoder that produces the features from the token content **and** the counts (tau, dur, neighbour counts), trained on jittered durations, inside the delivery module of 8.1 / the joint module. Both need an encoder / cache rebuild; (b) is the smaller change.

**User proposal (2026-11-11): split a syllable as initial + final + tone (`seng1` -> `s`, `eng`, tone 1) instead of onset / nucleus / coda.** Numbers for it (`pycantonese` on HKCanCor, 161k syllable tokens; encoder timing on the shipped ONNX encoder, 8 test sentences, 6 threads):
- Inventory: 19 initials (+ the empty one) and **56 finals** (6 of them under 0.05% of tokens: `ot ut ep oe eu et`), against 19 onsets, 12 nuclei and 8 codas today; with distinct initial and final ids the Cantonese part of the vocabulary goes from 28 shared symbols to about 75 (vocabulary 97 -> about 144). Finals of e: `e` 8,286, `ei` 8,702, `eng` 1,188, `ek` 408; of i: `i` 9,844, `in` 3,332, `ik` 3,128, `ing` 2,871, `iu` 1,888, `im` 1,090, `it` 368, `ip` 243. Stop-final syllables carry tones 1, 3, 6 (8,459 / 3,256 / 5,576), so the 7-9 entering tones are already coded as 1 / 3 / 6.
- Tokens per syllable (HKCanCor-weighted): phones 2.58 -> 1.92 (25% fewer), with blanks 5.16 -> 3.85. The ONNX text encoder takes 10.0 ms per sentence at today's length and 6.1 ms at 2/3 of it, so about 3 ms saved at 25% fewer tokens (interpolated): under 1% of a 1.3 s call (1-step decoder), 0.04% of a 7.5 s call (CFM-10). The real gains are training speed (shorter sequences, cheaper MAS), 33% more text per 1,024-token chunk, and fewer independently drawn durations per syllable.
- Assumptions to confirm: tone stays an id on the tokens (as now), not a token with its own duration; no placeholder for the empty initial; rare finals share a **factored embedding** (final + nucleus + coda embeddings summed) so they borrow from common parts. **A final has one mean vector, so the motion from the vowel into the coda inside `eng` is lost unless a duration-aware frame stage (option (b)) or several states per token supplies it: (a) should not be built without (b).**
- Cost: every text-side model is retrained (encoder, duration net, ProsodyCFM) and all caches that hold token layouts are rebuilt (the audio-side `decoder_h` targets stay valid); g2p, vocabulary, ONNX export, typed-Jyutping input and output, SSML phoneme override, BERT alignment and the unit map change; sets A, B, C become obsolete. The frozen decoder and HiFT are untouched.

### 9.7 Decision (user, 2026-11-11): keep onset / nucleus / coda; make the features duration-aware with a residual path

> **Status after 9.8: the e + ng premise of this head is not supported** (hand-edited counts did not move the error). The decision to keep the splitting stands; the head is not justified by this error and waits for a different reason (naturalness, control, inpainting).

The initial + final split is dropped (it would lose the vowel-to-coda motion inside a token, cost a full retraining of the text side, and the encoder-speed gain is about 3 ms per sentence). The current split stays; the model must become duration-aware.

User's idea: "a residual network from the duration loss to the phone encoder". Two readings, both useful, only the second makes the features depend on the sampled durations:
1. **Gradient path (duration loss -> encoder):** exists as `grad_scale` 0.1 in `FlowDurationPredictor.extract_cond`, but the shipped recipe freezes the encoder while the sampler trains, so nothing reaches it. Unfreezing makes the encoder's features duration-informative. At inference the encoder runs before any duration exists, so its output (`mu_x`, `x_enc`) is identical whatever counts are sampled: this alone does not make the decoder input depend on them.
2. **Information path (durations -> features, residual, zero-initialised):** the counts (and what they imply for each frame) become an input of a stage after the expansion; its output is added to the encoder mean. This is what makes the realisation depend on the sampled counts.

Proposed module (not built): a **duration-aware residual mean head** between the expansion and ProsodyCFM:
- input per frame: `x_enc` and `mu_x` expanded by the counts, tau, distance to the start and end of the token, log durations of this, previous and next token (the blanks and the nucleus around a vowel are neighbours, which is exactly what the section 9.6 probe says matters);
- body: 3-4 ConvNeXt blocks (k7, 256 channels, about 2M parameters, one deterministic pass, about 1 GFLOP per 5 s of mel, under 1% of a call); zero-initialised output, so `mu_y' = mu_y + delta` starts as the shipped model;
- training: on the existing caches (`x`, `mu`, `dur`, `h`; encoder and duration net stay frozen), MSE to `decoder_h` as the encoder's anchor already does, with the real MAS counts **and** jittered counts with the target warped (`jyutvoice/prosody/duration_jitter.py`), so the head learns how the realisation depends on the counts; ProsodyCFM is then trained on `mu_y'`;
- unfreezing the encoder with the scaled gradient from the duration loss (reading 1) can be added on top inside the joint delivery module.
- success criterion: the 576-render table of section 7.2 (e + ng/k vowel-only error, baseline 19, goal about the forced level of 2% = about 12), no regression on the other syllables (about 2%) and on R2 / std ratio / delta ratio.
- Why this is not the failed jitter experiment of 7.2: that changed ProsodyCFM, which does not carry the error (strength 0 / 0.75 / 1.0: 20 / 19 / 20); this changes the mean path, where the error already is.
- Gate before building it (no training): floor the blanks around the vowel in e + ng/k syllables and re-measure (9.6). If the error does not move when the counts are changed by hand, a head that reads the counts cannot fix it either.

### 9.8 Gate test result (2026-11-11): blank-only edits do nothing; set A is the wrong set to test the nucleus floor on

> **Correction (user, 2026-11-11, same day).** The user's point: a longer **e nucleus** does fix the real-e types (already measured in section 7 on set C, 33 -> 11 -> 7 wrong of 208 renders for `geng` `zeng` `ceng` `leng`), and the duration module cannot be repaired by changing the blanks alone, because the feature stages learned the three tokens (blank, nucleus, blank) together from the real alignment. That is consistent with the table below and I had over-read it: the blank-only variants (bf2, bf3) test the wrong lever, and the nucleus-floor variant (nf3) was run on **set A, where the real-e types barely fail** (per type, nucleus-only errors / renders, baseline -> nf3: `geng` 2/48 -> 1, `zeng` 2/48 -> 2, `ceng` 0/64 -> 2, `leng` 0/48 -> 0; against set C's deployed 15/48, 6/48, 10/64, 2/48). Set A's 19 errors are 9 `seng` + 5 `peng` + `zeng`/`geng`/`heng` 5, i.e. mostly the types that many speakers say with i, where the floor never worked even on set C (`seng` 49 -> 46 -> 33 of 96). So the gate test does **not** refute the floor, and it does **not** show that a duration-aware head cannot help the real-e types: what it shows is that (1) editing blanks alone changes nothing, (2) set A's remaining errors are the reading-ambiguous cells. The consequence bullets at the end of this section are to be read with this correction.

Run on the free GPU of winrex2 (container `jyutvoice-api:winrex-1104` on GPU 2, scripts `tmp/review/gate/`; decoder, vocoder and speaker-model weights identical to local by sha256, tokens and x-vectors exported from the baseline run so both machines render identical inputs). Same 30 sentences x 4 voices x 4 seeds, set A, length scale 1.0, strength 0.75; 576 e + ng/k syllables; baseline = `jit_B0` (19 vowel-only errors).

| variant | errors / 576 | instances whose counts changed: errors before -> after | paired fixed / broken / wrong in both | other syllables, any mismatch |
|---|---|---|---|---|
| winrex2, no change (control) | 20 | 0 changed | 0 / 1 / 19 | 3.43% |
| blanks around the vowel floored to 2 frames | 19 | 10 -> 10 (n 285) | 4 / 4 / 15 | 3.46% |
| blanks floored to 3 frames | 16 | 16 -> 13 (n 512; sign p 0.63) | 10 / 7 / 9 | 3.59% |
| nucleus floored to 3 frames (the old targeted floor) | 22 | 12 -> 14 (n 454) | 7 / 10 / 12 | 3.61% |
| binomial blur (sigma 1 frame) of the expanded features | 22 | 19 -> 22 (n 576) | 4 / 7 / 15 | 4.55% |

- **The control reproduces the local baseline** (20 against 19, all 19 baseline failures fail again): the failures are deterministic functions of the inputs, not GPU numerics.
- **The blank-length reading of 9.6 is not confirmed by the intervention.** Among the 153 baseline instances with a blank sum of 3 frames or less (error 5.9% there), raising both blanks to 3 frames or more leaves 8 failures (from 9). The nucleus floor, which helped `geng` / `zeng` / `leng` on set C (section 7), could not show that on set A, where those types hardly fail (see the correction above); on set A it moved `seng` 9 -> 15 and `peng` 5 -> 1 (totals 12 -> 14 where changed). Smoothing the step function does not help and costs 1.1 points elsewhere. The earlier association (error higher with short blanks, p 0.06) was a correlation.
- **The failures are fixed cells.** 22 of the 144 (voice, sentence, syllable) cells ever fail in the ten set-A renders of 7.2 and 9.8; three of them fail in at least 20 of 40 render-variants: `seng` in sentence 40 with `demo-1` (27), `peng` in sentence 37 with `yue-high-1` (26), `zeng` in sentence 5 with `zoeng` (20). By voice: `zoeng` 7-10 of 144 renders, `yue-low-1` 0-3 (the same in every variant).
- **The syllables are the colloquial readings of characters that also have a literary `-ing` reading:** 成日 `seng4 jat6` (the `seng` cells, sentences 40, 12, 23), 平 `peng4`, 正 `zeng3`, 鏡 `geng3`, 輕 `heng1` (literary: sing4, ping4, zing3, ging3, hing1). This is the same class as the 好正 report of section 6.
- **Consequences:** (1) the "brittle to 1-frame neighbour changes" reading of 7.1 (three rows whose median durations differed from the real ones by a frame) was a correlation, not a cause; (2) **(revised after the correction above)** the gate only showed that blank-only edits do not help; the real-e types are still fixed by a longer nucleus (section 7), so the open design question is how the duration module should produce that nucleus (per-phone / per-context minimum learned from the alignments, or the joint module of R11 so that the three tokens come out coherent), not whether duration matters; (3) the remaining candidates are on the reading / voice side: how these characters are actually spoken in the training audio (the heard-Jyutping run of the speech dataset can count -eng against -ing per character), the voice's own habits carried by the x-vector into the frozen decoder (`zoeng` is the voice with the most errors), and the encoder mean for these contexts. None tested yet.
- Files on winrex2: `~/projects/jyutvoice-1104/tmp/gate_test/` (code copy, ONNX set A, 5 x 480 wavs); the container was removed (`--rm`).

### 9.9 Real against sampled vowel lengths by type, and what a duration-aware encoder can and cannot do (2026-11-11, zero training)

Script `tmp/review/vowel_len_by_type.py` on the 7.1 data (`tmp/review/forced2`, set C, 160 rows; `forced` = the row's own MAS durations, `sampled` = the duration sampler, 3 seeds).

| class | durations | n | nucleus frames | nucleus >= 3 frames | vowel region (blank + nucleus + blank) |
|---|---|---|---|---|---|
| e + ng | real (MAS) | 165 | 2.21 | 34% | 6.68 |
| e + ng | sampled | 495 | 2.07 | 23% (Fisher p 0.010) | 6.20 (Mann-Whitney p 0.016) |
| i + ng | real (MAS) | 52 | 2.25 | 27% | 6.21 |
| i + ng | sampled | 156 | 1.99 | 23% (p 0.58) | 5.79 (p 0.28) |

- **The real alignments do not give e a longer nucleus than i before ng** (2.21 against 2.25 frames; >= 4 frames 6% against 19%). The "e is long, i is short" contrast of Cantonese is not visible in the 50 Hz MAS durations of this subset (teacher / studio speech, 165 e + ng syllables); it lives in the features. So a per-phone minimum learned from these alignments would not find a longer e, and the floor works as a push toward a region that renders as e more reliably, not as a restoration of a measured duration.
- **The sampler shortens the vowel region of e + ng by about 0.5 frame (7%) and loses the tail of 3-frame-or-longer vowels** (34% -> 23%), significant for e + ng, not for i + ng (n 52). This is the same 6% speed bias as in 7.1 and 8.2 (118.0 against 125.8 frames per sentence), concentrated where the vowel is long.
- **What a duration-aware encoder can do.** (A) The gradient path (duration loss -> encoder, `grad_scale` 0.1 in `FlowDurationPredictor.extract_cond`; the shipped recipe freezes the encoder while the sampler trains, so nothing reaches it) makes `x_enc` / `mu_x` *informative about duration*, but they stay identical whatever counts get sampled (the encoder runs before any duration exists), and it cannot correct a bias in the sampler (7% short region). (B) A residual path that takes the **sampled count** as input after the duration stage (the duration-aware residual mean head of 9.7, trained by the feature loss) is the only one that changes what the decoder sees for a given sampled pattern. Recommended: B as the mechanism, A as an optional cheap addition (keep the 0.1 scale so the prior loss on `mu_x` is not distorted); the sampler's speed bias is fixed on the duration side (calibration), not by either. Gate for B, same table as 7.1 / 9.8: sampled-duration vowel-only error of the real-e types (`geng` `zeng` `ceng` `leng`, set C) from 6.4% toward the forced 1.8%, with the other syllables unchanged. Not trained.

### 9.10 Gradient-path experiment on the H800 pod (2026-11-11): leak 0 / 0.3 / 1.0 does not make short e pronounce correctly

**Question (user):** is a gradient path from the duration loss into the phone encoder already enough (leak 50% or less) to make the encoder "learn the duration directly"? **Prediction (mine, 9.9):** no, because the encoder runs before any count is sampled, so the decoder input cannot change with the sampled count through this path alone.

**Design.** Fine-tune stage 2 (flow duration sampler) for 8 epochs, lr 1e-4, from the set C stage-2 checkpoint (`dp_full` ep019), data = teacher x1 + MCE feature rows x2 (no zjg: not on the pod; no audio on the pod). One run per variant on an AISS H800 MIG slice: `ctrl` encoder frozen (the shipped recipe), `u0` encoder unfrozen with `grad_scale` 0 (prior loss only), `u3` unfrozen 0.3, `u10` unfrozen 1.0. `u0` against `u3`/`u10` isolates the duration-loss gradient. Final validation (duration / prior loss) was the same in all four (ctrl 0.5295/0.9420, u0 0.5355/0.9411, u3 0.5277/0.9431, u10 0.5265/0.9442). Evaluation: ONNX export of each checkpoint with the set C ProsodyCFM, 30 sentences x 4 voices x 4 seeds = 576 renders of target syllables (e before ng/k), prosody strength 0, run22 recogniser, nucleus-only errors. `GX_C` = set C as deployed, rendered the same way (winrex2). Scripts: `tmp/review/gradexp/{gate_render_c,analyse,analyse2}.py`.

| | GX_C (deployed) | ctrl | u0 | u3 | u10 |
|---|---|---|---|---|---|
| nucleus-only errors, 576 target renders | 113 (19.6%) | 106 (18.4%) | 78 (13.5%) | 119 (20.7%) | 79 (13.7%) |
| geng + zeng + ceng + leng (of 208) | 36 | 33 | 27 | 37 | 26 |
| mean sampled nucleus frames | 2.26 | 2.27 | 2.75 | 2.33 | 2.80 |
| utterance length against ctrl | 0.97 | 1.00 | 1.11 | 0.98 | 1.06 |
| error % at 1 / 2 / 3 / >= 4 nucleus frames | 18 / 26 / 11 / 10 | 22 / 20 / 13 / 13 | 16 / 23 / 6 / 3 | 34 / 22 / 11 / 4 | 28 / 21 / 7 / 4 |
| error % standardised to ctrl's frame profile | 19.5 | 18.4 | 16.1 | 20.5 | 17.6 |

Paired against ctrl (same sentence / voice / seed / syllable): u0 fixes 65 and breaks 37 (sign test p 0.007), u10 fixes 63 and breaks 36 (p 0.009), u3 fixes 50 and breaks 63 (p 0.26). **u0 against u10: fixes 42, breaks 43 (p 1.0).** By type, `ceng` is worse in every unfrozen variant (9 / 13 / 15 / 24 / 22), `geng` and `zeng` better in u0 and u10, `seng` follows the totals.

**Reading.**
1. The raw gain of u0 and u10 (about 5 points) comes from **longer sampled nuclei** (mean 2.75-2.80 against 2.27 frames; 141-142 renders with >= 4 frames against 67) and a slower pace (+11% and +6% utterance length). Standardised to the same frame-count profile the gain shrinks to 1-2 points, inside the run-to-run spread (ctrl against C, same recipe, is 7 errors apart).
2. At the frame counts where the errors actually are (1 and 2 frames, 68% of ctrl's renders), **no variant is better**: 20-28% wrong everywhere, and u3 is worse at 1 frame (34%). A leak of 1.0 (u10) does not help short e.
3. **The duration-loss gradient is not the cause of what improved:** u0 (no duration gradient) equals u10 (full gradient) pair by pair, and u3 (in between) shows nothing. What the unfrozen runs share is that the prior loss moves the encoder, which changed what the sampler draws for e + ng in two of the three runs. It is one run per variant, so whether that is a stable effect or run-to-run variation is not known.
4. The `ceng` regression and the pace shift are side effects the user would need to weigh; u0 and u10 also overshoot the real mean nucleus length of e + ng (2.21 frames by MAS, 9.9).
5. Consistent with 9.9: path (A) cannot give the decoder a count-dependent input, and the data agree. Only path (B), a residual head that receives the sampled counts, can. This experiment does not test (B).

**Caveats.** One training run per variant, no seed replicates; the sign test only reflects render noise (shared seeds), not training noise; mix without zjg (the deployed set C used zjg); strength 0 for the table above (at 0.75: set C 111 errors, ctrl 101, against 113 and 106 at 0, so strength does not change the picture; u0/u3/u10 were not rendered at 0.75); renders on winrex2 compared with local ones are near-identical (earlier check 20 vs 19 errors).

**Decision pending (user):** try (B) in stage 2 (a head on the per-token count, added to `mu_x` before the decoder, fine-tuned on the pod like these four runs, about 1.5 h), or keep set C and fix the short nuclei on the sampler side (a nucleus floor or a pace correction).

### 9.11 How English TTS handles text encoder + duration (user question 2026-11-11; NAT, StyleTTS 2 and FastSpeech 2 texts read; the rest from memory)

- **Same structure.** The text encoder runs on phones before any duration exists; durations come from MAS (Glow-TTS, VITS, Grad-TTS, Matcha) or an external aligner (FastSpeech 2: MFA; StyleTTS 2; Kokoro); the decoder trains on real counts and meets predicted ones at inference. FastSpeech 2 says it directly: ground-truth duration, pitch and energy go into the hidden sequence in training, the predictors supply them at inference. So the train / inference mismatch is general, not Cantonese-specific.
- **The English fixes sit after the expansion, not in the text encoder.**
  - FastSpeech 2: the variance adaptor (duration, pitch, energy) works on the phoneme hidden sequence and the decoder sees the expanded frames.
  - **Non-Attentive Tacotron (2010.04301):** the range-parameter predictor takes the encoder output **concatenated with the durations**, and after the (Gaussian) upsampling a sinusoidal embedding of **the frame index within its token** is concatenated ([2, 1, 3] gives indices [1, 2, 1, 1, 2, 3]). The decoder is told each token's length and where it is inside it. Reported as significantly more natural than vanilla (hard-repeat) upsampling.
  - **StyleTTS 2 (2306.07691):** the decoder gets `h_text · a_pred` (hard expansion at inference) plus style plus pitch and energy curves predicted from the text features; the duration predictor is trained end to end with the speech-LM adversarial loss through a **differentiable upsampler**, so the audio-side gradient reaches the duration predictor (the stronger form of the user's backward-gradient idea, and it goes through a soft expansion, not through the encoder alone).
- **Why English may show the problem less (INFERRED, no paper tests it; 9.4 found none naming it):** (1) English vowel quality is carried mostly by the phone token and its stress mark, duration is a secondary cue, while Cantonese e / i before ng / k is contrastive in length (9.4); (2) one token per phone at a higher frame rate gives tokens of several frames, ours splits the syllable into onset / nucleus / coda plus blanks at 50 Hz, nuclei of about 2 frames, where a 1-frame error is half the token; (3) English TTS is judged by MOS and WER, where an ASR language model hides a vowel slip, our syllable-level run22 test does not.
- **Consequence for us:** NAT's within-token position plus the token's duration is the cheapest form of the count-fed residual (B); the soft (Gaussian) upsampling test of 9.5 item 3 needs no training and has not been run.

### 9.12 Soft (Gaussian) upsampling at inference, no training (2026-11-11, user asked to run it): does not help

**Method.** `tmp/review/gradexp/soft_render.py`: in `OnnxAcousticModel.__call__` the hard repeat `expand_frames(mu_x, counts)` is replaced by a Gaussian expansion, frame t = sum_i w(t, i) mu_x[:, i] with w proportional to exp(-(t - c_i)^2 / (2 sigma^2)), c_i the centre of token i's frames, normalised over tokens (fixed sigma in frames; Non-Attentive Tacotron learns it per token). Set C (`onnx_models_zjg_full`), strength 0 (so only the mean path changes), same 30 sentences x 4 voices x 4 seeds, 576 target renders per setting, same seeds so the sampled counts are identical to the hard baseline. sigma 0 reproduces the earlier hard render bit for bit (32 clips checked). Decoded with run22; `analyse.py C_ps0 S_s10 S_s15 S_s25`.

| | hard (C_ps0) | sigma 1.0 | sigma 1.5 | sigma 2.5 |
|---|---|---|---|---|
| nucleus-only errors on the 576 target renders | 113 (19.6%) | 109 (18.9%) | 105 (18.2%) | 71 (12.3%) |
| any error on the target syllables | 25.0% | 26.0% | 30.4% | **71.7%** |
| any error on all other syllables (6352) | 4.61% | 4.83% | **8.42%** | **56.4%** (deleted 20.7%) |
| paired against hard: fixed / broken (Fisher p) | | 25 / 21 (0.82) | 41 / 33 (0.60) | 77 / 35 (0.001) |

**Reading.** Sigma 1.0 changes nothing. Sigma 1.5 leaves the vowel error where it was and doubles the errors on the other syllables (onset 0.9% -> 2.9%). Sigma 2.5 lowers the nucleus-only count only because the speech is destroyed: three quarters of the target syllables and more than half of all the others are wrong, a fifth deleted, so the errors move out of the "nucleus-only" class. **Inference-only smoothing of the token means does not fix the e error** (the target rows by type move with the damage, e.g. `seng` 50 -> 34 -> 12, not with the vowel).

**Caveats.** The flow decoder was trained on hard-repeat means (`mu_x` is anchored to `decoder_h` through the MAS alignment), so a smoothed mean is out of distribution for it; Non-Attentive Tacotron and StyleTTS 2 train with the soft upsampling, which this does not test. Fixed sigma, strength 0 only (deployed is 0.75, where ProsodyCFM still reads the hard `mu_y`).

**What is left:** a count-fed residual after the expansion (9.7, with the within-token position and the token's duration as inputs, the Non-Attentive Tacotron form) trained on the caches; the targeted nucleus floor as a default-off option (the by-hand longer `e` fixed the real-e types, 9.8).


### 9.13 The count-fed residual head, trained and tested (2026-11-11 / 12): does not fix e -> i

**What was built.** `jyutvoice/models/duration_head.py` (`DurationResidualHead`, `frame_features`), trained by `scripts/train_duration_head.py` on the teacher and MCE caches (`tmp/head/`). It sits after the hard expansion: `mu_y' = mu_y + head(mu_y, h_text_y, 6 per-frame features)`, the features being the position of the frame in its token (tau, log1p index, log1p frames left) and the log frames of this, the previous and the next token. Four ConvNeXt blocks (k7, 256 channels), zero-initialised output, trained on real counts and on jittered counts (log-normal sigma 0.3, `h` warped). A control has the same inputs with the features zeroed (`--no-feats`). Rendered with `tmp/review/gradexp/head_render.py`, strength 0, 30 sentences x 4 voices x 4 seeds, scored by the run22 recogniser (`vowel_analyse.py`).

| 576 target renders, strength 0 | hard (baseline) | head with counts | control, counts zeroed |
|---|---|---|---|
| nucleus-only errors | 113 | 113 | 116 |
| fixed / broken against hard | | 14 / 14 | 12 / 15 |
| geng + zeng + ceng + leng errors | 36 | 30 | |
| any error on the other syllables (6352) | 4.61% | 3.76% | 4.00% |

**Reading.** The counts add nothing for the vowel: the head with counts and the head without them land on the same 113 and 116 errors. The small gain on the other syllables (4.61% -> 3.76%, unpaired p about 0.02) is mostly the richer input, since the control gets 4.00%. A count-fed head is therefore not justified by this result, and the targeted nucleus floor (`min_e_nucleus`, default off, `heng` gets worse) is the only thing that moves the vowel, and only for the types that are duration-limited (9.14).

### 9.14 Is the e / i label wrong in the training data? (user hypothesis 2026-11-12; run22 on 7,586 real MCE clips): yes for some words, and it explains most of the remaining error

**Question.** The user suspected that some training samples have `e` and `i` mixed up. Two checks, neither needs training.

**Check 1, a probe on the caches.** Balanced logistic regression on the real flow-encoder states (`decoder_h`) of the vowel region, per word pair: overall AUC e against i 0.91. Lowest separability for the types that have a literary and a colloquial reading: meng / ming 0.72, heng / hing 0.74, peng / ping 0.83, ceng / cing 0.87, seng / sing 0.88; highest for single-reading types: sek / sik 0.96, beng / bing 0.96, gek / gik 0.95. Correlational only.

**Check 2, what the recogniser hears in the real training audio** (`tmp/head/mce_check/`: `export.py` writes the 7,586 clips, `zing_decode.py` run22 decodes them, `analyse.py` compares with the label, `compare.py` joins it to the renders). 14,757 target syllables, e or i before ng / k.

| label | n | heard the same | heard the other vowel (same onset and coda) | other mismatch |
|---|---|---|---|---|
| e | 1,217 | 75.0% | **14.4%** | 10.6% |
| i | 13,540 | 92.3% | **0.6%** | 6.8% |

The mix-up runs one way: the label says `e` and the audio sounds like `i`, almost never the reverse. By type (label `e`, n >= 20, share heard as the `i` partner): seng 41.5% (n 200), meng 37.5% (32), peng 29.4% (34), geng 22.5% (80), jeng 16.7% (30), sek 15.0% (20), zeng 14.3% (21), teng 5.0% (240), zek 4.1% (193), beng 2.0% (49), and **leng 0.0% (37), kek 0.0% (197), hek 0.0% (21)**. The label-`i` types are all under 3%. So the recogniser does hear real `e` before ng / k where the speech has it (kek, leng, hek), and the swaps sit on words that have a literary and a colloquial reading.

**Join with the synthetic errors** (hard repeat, strength 0, same 576 renders; `compare.py`):

| type | real audio heard as `i` | synthetic heard as `i` | synthetic, nucleus <= 2 frames | synthetic, nucleus >= 3 frames |
|---|---|---|---|---|
| peng | 29.4% | 56.2% | 76.9% (13) | **42.1% (19)** |
| seng | 41.5% | 52.1% | 58.1% (74) | **31.8% (22)** |
| geng | 22.5% | 31.2% | 38.2% (34) | **14.3% (14)** |
| heng | 44.4% (n 18) | 21.9% | 22.2% (27) | 20.0% (5) |
| zeng | 14.3% | 16.7% | 40.0% (20) | **0.0% (28)** |
| ceng | 61.5% (n 13) | 14.1% | 16.1% (56) | 0.0% (8) |
| leng | 0.0% | 8.3% | 12.9% (31) | 0.0% (17) |
| kek, teng, beng, zek, tek | 0 to 5% | 0% | 0% | 0% |
| meng | 37.5% | 0.0% | 0.0% (23) | 0.0% (9) |

Spearman between the real-audio swap rate and the synthetic `e -> i` rate over the 13 types with n >= 5 is 0.60 (p 0.03).

**Reading: two separate mechanisms.**
1. **Label-driven (peng, seng, geng, heng):** the synthetic error stays at 14-42% even when the sampled nucleus has 3 or more frames. Making the vowel longer does not fix it, and neither does any duration-aware head, because the training audio for these labels is already `i`-like a third of the time. The model is reproducing its data.
2. **Duration-limited (zeng, ceng, leng):** 0% at 3 frames or more, 13-40% at 2 frames or fewer; the training audio is clean (leng 0%, zeng 14%). These are what the nucleus floor and a longer sampled vowel fix, and what 9.7 to 9.12 were about.
3. `meng` is the exception (real 37.5%, synthetic 0%): only 32 real rows and the test sentences may use the clean reading. `heng` and `ceng` have 18 and 13 real rows, too few to read.

**Caveats.** (a) The recogniser (run22) is trained on Jyutping labels of its own and may lean towards `i` for some words, so check 2 shows that the real audio sounds like `i` to it, not who is right: the labeller (g2p picked the colloquial reading) or the speaker (said the literary one). The word-specific pattern (kek, leng, hek at 0%) argues against a blanket bias, but only an ear check separates the two; ten to twenty clips of seng / peng / geng heard as `i` would settle it. (b) Whichever side is wrong, the effect on the model is the same: the `e` token of these words has `i` audio behind it. (c) Per-type n is small for the rare types and the test sentences use one reading per type.

**What it means for the evaluation.** The earlier error counts (113 of 576) mix the two mechanisms. The label-driven types (peng, seng, geng, heng) should be scored separately, or against what the training audio itself shows, otherwise a model that copies the data is counted as wrong.

**Options (none decided).**
- **A. Fix the reading, not the model:** list the characters / words whose label disagrees with the heard reading (needs the g2p word for each flagged syllable; the front end's tokens give it, a plain char <-> syllable count match worked for only 51 of the 1,217 label-`e` rows (the MCE clips are code-mixed, so a real map needs the front end's word tokens)), override them in `jyutvoice/text/cantonese/readings.py` or relabel from the heard Jyutping (`scripts/correct_readings.py`), and retrain. Decide per word whether the speakers say it with `i` (then the label is wrong) or the labeller is (then it is a g2p reading error).
- **B. Keep the labels, add the nucleus floor for the duration-limited types only** (`min_e_nucleus`, already built, default off). It cannot touch peng / seng / geng.
- **C. Do nothing about the vowel** and treat the remaining error as the data's own variation; score peng / seng / geng separately.

#### 9.14.1 Ear check (user, 2026-11-12, 21 of 39 clips answered)

`tmp/head/ear_check/` (build.py, serve.py, score.py; blind page on the LAN, key in `tmp/head/ear_check_key.json`, answers in `tmp/head/ear_check_answers.json`). 39 real MCE clips, the user picked which vowel the highlighted word has in the recording.

| group | n answered | user heard `e` | user heard `i` |
|---|---|---|---|
| P: label `e`, recogniser heard `i` (成日, 驚, 名) | 5 | **0** | **5** |
| E: label `e`, recogniser heard `e` (成日, 醒, 叫聲, 平, 鏡頭, 驚) | 8 | 6 | 2 |
| CE: clean `e` types (劇, 悲劇, 靚, 靚景) | 5 | 2 | 3 |
| CI: label `i`, recogniser heard `i` (精神, 精力) | 3 | 0 | 3 |

**Reading.**
- Where the recogniser heard `i` against an `e` label the user also hears `i` (5 of 5): the audio really is `i` and the label is wrong for the speech. The recogniser is not inventing the swaps.
- The recogniser agrees with the user on 16 of 21 clips. All 5 disagreements go the same way: the recogniser heard the label vowel (`geng` 鏡頭 and 驚, `kek` 劇 and 悲劇, `leng` 靚) and the user hears `i`. So the recogniser leans towards the label, and the 14.4% swap rate of 9.14 is a **lower bound** of the mismatch. There was no clip where the user heard `e` and the recogniser `i`.
- Even the nominally clean types are not clean to the user's ear (劇 as `kik`, 靚 as `ling` in one of three).
- The mismatch is **per utterance, not per word**: 成日 heard `sing` in 2 clips (the recogniser's swaps) and `seng` in 2 clips (the recogniser heard `seng`). A word-level override list cannot capture this; a per-clip relabel from the heard syllable can.
- Not answered: 18 clips (11 of the 16 P clips: 成日 x4, 平 x4, 驚 / 鏡頭 x3; and 7 of the E, CE and CI clips), so the 平 and 驚 cases of group P are unconfirmed.

**What follows for option A of 9.14.** Relabel per clip, not per word: where the aligned recogniser output shows the e / i partner on a target syllable, replace the vowel of that syllable in the training phone sequence with what was heard (only that vowel, the rest of the g2p reading stays). The `e` class then has only `e` audio behind it, so a requested `seng` / `geng` / `peng` renders as `e` without any duration trick; the front end can keep the canonical reading by word. The recogniser's leaning towards the label means this under-corrects rather than over-corrects. Whether the product should say the merged readings (成日 as `sing`) by default is a separate choice for the user.

#### 9.14.2 the hosted phone-recogniser endpoint as a second recogniser (2026-11-12): the same model, so not independent

The user asked whether the hosted phone-recogniser endpoint (`POST /phoneme`, multipart `file`, Cloudflare Access pair from the repo's git-ignored `.env`, `tmp/head/yp_check/run.py`) can tell. It can: it returns `sing4` for 成日 in the swapped clips. But on the 39 ear-check clips its **full transcripts are identical to run22's, tones included (39 of 39)**. It agrees with the user on the same 16 of 21 clips and misses the same 5 (it hears the label's `e` in 鏡頭, 驚, 劇, 悲劇, 靚 where the user hears `i`). So it is run22 (or the same checkpoint) behind a public endpoint, not a second opinion; the lean towards the label is shared. Only an ear or a recogniser trained on different labels can add information. No extra bulk run on the service was made.

#### 9.14.3 The same mislabelled clips have the other vowel's duration (user, 2026-11-12: "the big error is duration, but duration is confused with e / i")

`tmp/head/mce_check/dur_by_heard.py`: the real MAS nucleus frames (MCE cache `dur`) of all 14,757 target syllables (every one joined to a cache row by its token ids), split by what the recogniser heard.

| group | n | mean frames | median | <= 2 frames | <= 3 frames |
|---|---|---|---|---|---|
| label `e`, heard `e` | 1,042 | **2.42** | 2 | 63.3% | 85.0% |
| label `e`, heard `i` | 175 | **1.98** | 2 | **81.1%** | 92.6% |
| label `i`, heard `i` | 13,456 | 1.93 | 2 | 81.5% | 94.0% |

The label-`e` clips that are really `i` have the `i` duration profile (81% at two frames or fewer, the same as real `i`), while real `e` is longer (63%). Per type, mean real frames heard `e` against heard `i`: seng 2.61 vs 1.54 (n 117 / 83), meng 2.50 vs 2.08, teng 2.71 vs 1.92, geng 2.47 vs 2.50, peng 2.71 vs 3.20 (n 24 / 10, too few).

**Reading.** The `e` token's duration target is a blend of real `e` durations and `i` durations. The duration sampler therefore draws many short `e` nuclei (a 2-frame vowel is exactly where the decoder says `i`), and the encoder's `e` mean is a blend of `e` and `i` audio. The two mechanisms of 9.14 are one data problem seen twice: the label-driven errors (peng, seng, geng) and the duration-limited ones (a short sampled `e`). A relabel of the mislabelled clips cleans both the audio under the `e` token and its duration distribution (for seng the real mean goes from 2.19 blended to 2.61); that cannot be done by any change after the expansion (9.10 to 9.13).
