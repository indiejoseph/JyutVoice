# Fallback checkpoints (the `prosody-cfm` state)

Weights are not in git (`*.ckpt *.pt *.onnx`, `checkpoints*/` and `onnx_models*/` are ignored), so the branch alone cannot restore a model. This page records which files make up the
last known-good models (state of branch `prosody-cfm`, commit `fa74adc`, 2026-10-21/22), how to tell they are intact, and how to switch back to them if experimental training (for example
[semantic-prosody.md](semantic-prosody.md)) does not pan out. Verify with `sha256sum`; every number below was computed on 2026-10-22.

Three sets exist. **Which one is "the fallback" is the maintainer's call**:

| set | what it is | choose it when |
|---|---|---|
| **A. Cantonese-only best** (`checkpoints/best/`) | the model chosen and approved by ear on 2026-10-21 ("mix, noise 0.5"); no English | Cantonese quality matters more than code-mixing |
| **B. English-capable pipeline** (`checkpoints/best_en/`) | what `onnx_models/` holds and what the API and the playground served until 2026-10-24; costs about one point of Cantonese syllable error rate; known English problem (`Zoom`, `interview` stress) | you need English words, or you want the same encoder the semantic runs are built on |
| **C. zoengjyutgaai `full` pair** (`checkpoints/zjg_full/`, `onnx_models_zjg_full/`) | what the API and the playground served 2026-10-24 to 2026-11-28 (now replaced by D-labels): B's encoder with a duration sampler and a ProsodyCFM trained with the zoengjyutgaai storytelling clips (see [training.md](training.md)); by ear better than B only with the actor's own dramatic reference clip, no audible difference with other voices | the maintainer's choice of 2026-10-24 |

Semantic-prosody runs read caches of **B's** encoder and warm-start from a **B**-encoder ProsodyCFM, and nothing in the deployed path (ONNX, API, playground) uses them yet, so a failed
semantic run leaves B untouched; going "back" means using B's ProsodyCFM instead of the semantic checkpoint.

## A. Cantonese-only best

| file | bytes | sha256 |
|---|---|---|
| `checkpoints/best/jyutvoice_flowdp_epoch019.ckpt` | 58,147,915 | `ccb99f3c3f6454e581a3b60ea570c642b777590c86f15a5e6925dabe610f16c9` |
| `checkpoints/best/prosody_cfm_mix1.pt` | 14,532,553 | `25042ab60a95acff9fa631f819b882eaeb65b3d6e942cd49689c9a24d40db0f3` |
| `checkpoints/init/yue_nobert_epoch009.ckpt` (the encoder alone, the "before" baseline) | 87,904,099 | `22ac2b419ecb646712e6e9e1e1b7122990fd932e0fbb8a73d9324aa6a10e637e` |
| `onnx_models_best/text_encoder.onnx` | 28,162,250 | `3990357f6b98944f41ed6e28b104fd2ae6a885e0b72a3bf48bf3d9fb4bb5e8f6` |
| `onnx_models_best/flow_duration_sampler.onnx` | 9,715,548 | `09fdcd37b3499287814d5d650942609ea23b57848b6da37d8ff9ef44830d922a` |
| `onnx_models_best/prosody_sampler.onnx` | 14,603,488 | `1eea9ebf7018bfa97cea45ea7247ccc52d765fc708199e460e702a37d51d7a99` |
| `onnx_models_best/manifest.json` | | `02cea495be8680cddf3003601bcba6191e3ea772a0b4a928d52d3ce5dc085ea6` |

- `jyutvoice_flowdp_epoch019.ckpt`: frozen Cantonese encoder (no BERT, blanks kept) + flow duration sampler trained on the teacher rows (`configs/teacher_flowdp.yaml`, epoch 19).
  `prosody_cfm_mix1.pt`: ProsodyCFM 3.6M, 60 epochs on 20,000 corpus rows + 5,381 teacher rows, EMA weights, validation 0.1951.
  A copy of both is kept on the training machine (checksums identical, checked 2026-10-22). A challenger, the residual variant `mixres1` (validation 0.1934), was never scored by ear or ASR.
- Settings it was judged with: duration sampler temperature 0.3, pause tokens 1.0, guidance 0, `cumulative` rounding; prosody noise 0.5, guidance 0, 10 Euler steps; CosyVoice2 flow
  decoder cfg 0.7, 10 steps, with a reference-clip prompt; HiFT. On 60 held-out sentences: syllable error rate 3.48% (encoder mean 2.87%), phrase pitch decline 2.93 / reset 2.17
  (teacher 2.57 / 2.14). Preferred by ear over the encoder mean, corpus-only and teacher-only prosody models. `checkpoints/best/README.md` has the render command.
- It has **no English phones**: the encoder was trained without English, so code-mixed text is not served well (not tested through the API).

Rebuild the ONNX files, if `onnx_models_best/` is lost: `python scripts/export_onnx.py --checkpoint checkpoints/best/jyutvoice_flowdp_epoch019.ckpt --prosody-ckpt checkpoints/best/prosody_cfm_mix1.pt --output-dir onnx_models_best`
(the export checks every graph against PyTorch). Run it: `python infer_onnx.py --onnx_dir onnx_models_best ...`.

## B. English-capable pipeline (served until 2026-10-24)

| file | bytes | sha256 |
|---|---|---|
| `checkpoints/best_en/yue_en_encoder_epoch014.ckpt` (copy of `checkpoints_yue_en/checkpoint_epoch=014.ckpt`) | 88,443,094 | `a5e46482e71c0649f1cdfd896df999566e324f6a91fe4d83abba3f1361f47057` |
| `checkpoints/best_en/yue_en_flowdp_epoch018.ckpt` (copy of `checkpoints_yue_en_flowdp/checkpoint_epoch=018.ckpt`) | 58,492,926 | `2ec300fc2e0d4db48e93b5115298b711c4c87f75c46d1f638ab56a0a8fa49545` |
| `checkpoints/best_en/prosody_cfm_mix_en.pt` (+ `prosody_cfm_mix_en.run.json`, its training arguments) | 14,532,138 | `f460d35a57ec6ec1946e5fd8eabb86b1a81e302ee74935475239ed62142425b8` |
| `onnx_models/text_encoder.onnx` | | `bc22abebe639147b33eb4d88b62c484a64d39d2a7f52b5a18a792c3a3e11f7da` |
| `onnx_models/flow_duration_sampler.onnx` | | `1aa180d0787669c503d6e0513cdc22d481d316016f39e6cf0cd1132c17a3cf84` |
| `onnx_models/prosody_sampler.onnx` | | `96f533ef98d0fa98d47f4e1e50f62ee0968dc4214b57aca9d3d605d8b2b9d103` |
| `onnx_models/manifest.json` | | `caa9a4525123235c60e462f276011e75b2e4045699484e96048f1b02d3bbcfa1` |

- Encoder: `configs/yue_en_encoder.yaml`, validation 1.1542 (15 epochs). Duration sampler: `configs/yue_en_flowdp.yaml`, validation 1.5148 (`pause_bonus: 10`). ProsodyCFM: 60 epochs, hidden 256,
  6 blocks, kernel 7, batch 16, lr 3e-4, EMA 0.999, caches teacher x1 + MCE x1 + corpus x2, validation 0.1939. The full recipe is in [training.md](training.md).
- The `checkpoints/best_en/` files are copies made on 2026-10-22 because the encoder and the ProsodyCFM existed only in working directories that a later training run or a clean-up could overwrite
  (the sampler also exists, byte-identical, on the training machine). They are the source of `onnx_models/`; `configs/export_onnx.yaml` still points at the original locations, which hold the same bytes.
- After any **encoder retrain**, this whole set and all ProsodyCFM caches are obsolete: keep these files if the new encoder might lose.
- The cache files used to train the ProsodyCFM (`cache_*.pt`) no longer exist; rebuilding them is `scripts/build_prosody_cache.py` per kind of row (see training.md).

Rebuild the ONNX files: `python scripts/export_onnx.py --checkpoint checkpoints/best_en/yue_en_flowdp_epoch018.ckpt --prosody-ckpt checkpoints/best_en/prosody_cfm_mix_en.pt --output-dir onnx_models`
(add `--base-config configs/synth_flowdp.yaml` if you changed the config's default). The exported graphs are not guaranteed to be byte-identical to the ones above (compare behaviour, not hashes).

## C. zoengjyutgaai `full` pair (served 2026-10-24 to 2026-11-28)

| file | bytes | sha256 |
|---|---|---|
| `checkpoints/zjg_full/zjg_full_flowdp_epoch019.ckpt` (encoder frozen, identical to B's; duration sampler trained with the teacher, MCE and all zoengjyutgaai rows) | 59,885,259 | `8bdf26879dafe9ff086979d93d54d77d26cf062acbc1cd911c27e00fbfb55515` |
| `checkpoints/zjg_full/prosody_cfm_zjg_full.pt` (+ `prosody_cfm_zjg_full.run.json`, its training arguments) | 14,532,553 | `8f3a9f21fe4df1b1920de74c7ae99f802e34e3200fb937c631e28b399b7aefcc` |
| `onnx_models_zjg_full/text_encoder.onnx` (same bytes as B's: the encoder is shared) | | `bc22abebe639147b33eb4d88b62c484a64d39d2a7f52b5a18a792c3a3e11f7da` |
| `onnx_models_zjg_full/flow_duration_sampler.onnx` | | `6ccc1865d9998ac042f063d9f43463d877df19969fa5e2a007aed61d896d0faa` |
| `onnx_models_zjg_full/prosody_sampler.onnx` | | `34921f475a0c8f62ef842dc7b8663f4d917e05be0ad900e20c33d50decb30858` |
| `onnx_models_zjg_full/manifest.json` (its `source` paths were rewritten to the `checkpoints/zjg_full/` copies) | | `551fe6e79b3596295deb10569941f71d7c93bd882f13bbf9e617d35a7e21d422` |

- Validation: sampler 1.4509 (epoch 19, the best), ProsodyCFM 0.1943; the losses cannot be compared with B's (different data). The ONNX graphs were checked against PyTorch at export (largest difference 5e-6).
- The API container serves it with `LENGTH_SCALE` unchanged at 1.1: over five voices and 18 sentences its renders are as long as B's (ratio 0.99; it varies by voice, 0.88 to 1.18, see
  [evaluation.md](evaluation.md)). A live render (lower voice 1, seed 100) is sample-identical to the render made with these files before the switch.
- Measured: with one reference clip it scores 0.8 points better adjusted Cantonese SER than B at the same pace, and English words 99% (B 97%); by ear the difference shows only with the actor's own dramatic
  clip. Weights came from `checkpoints_*` runs on a GPU cluster (`scripts/genkai/`); copies of the training outputs are outside the repository.

## D. Set D `D-labels` (archived and exported 2026-11-26; SERVED since 2026-11-28 at `LENGTH_SCALE` 1.15)

Shipped epoch-14 encoder (frozen, so `text_encoder.onnx` is byte-identical to B's and C's), same-speaker x-vector swap, corrected zoengjyutgaai labels in stages 2-3
([training-set-d.md](training-set-d.md)). Copied from winrex2 `tmp/zjg_train/runs/`; the winrex2 originals are kept.

| file | bytes | sha256 |
|---|---|---|
| `checkpoints/d_labels/dp_lblonly_epoch018.ckpt` (`dp_lblonly/ckpt/checkpoint_epoch=018.ckpt`, the best of epochs 16-18) | 59,885,451 | `2e11bbf7ae1c6445fbda2034b8826fbf70aa4bf6633b3004d612dd6244bb019d` |
| `checkpoints/d_labels/prosody_cfm_lblonly.pt` (`prosody_lblonly/prosody_cfm_best.pt`, + `prosody_cfm_lblonly.run.json`) | 14,532,553 | `30cc0a1db841a066c806a453271cda14d18857b4368cc0454f8d80af35ecbd58` |
| `onnx_models_d_labels/text_encoder.onnx` | | `bc22abebe639147b33eb4d88b62c484a64d39d2a7f52b5a18a792c3a3e11f7da` |
| `onnx_models_d_labels/flow_duration_sampler.onnx` | | `a6ad6df48f555ffb9592d6889828b571c5b44ba2bdb8f9ab849aee69561696f7` |
| `onnx_models_d_labels/prosody_sampler.onnx` | | `425ee4e5622b4ea8efc8b53c9e4610bf7cace58e93fd7b8913fbc5b4206f9dc7` |
| `onnx_models_d_labels/manifest.json` | | `d2a9c890888e7d16e4dba1e1a171b0581972f1a470cf11b8ad0c12659d8d6ab0` |
| `onnx_models_d_labels/events/` | | copy of `onnx_models_zjg_full/events/` (the event sounds are decoder-side; they work with any acoustic model) |

- Validation: sampler (Lightning stage-2 val loss) **1.4922** at epoch 18 (epochs 16 / 17: 1.4933 / 1.4948; set C's 1.4509 and D-swap's 1.49 are on different data / speaker input and not comparable); ProsodyCFM **0.2023**
  (epoch 60 of 60 rerun). The ONNX graphs were checked against PyTorch at export on three sentences up to 445 tokens (largest difference 8.6e-6, the chain through rounding and ProsodyCFM 7.8e-6).
- Not deployed: `docker/.env` still says `ONNX_MODELS_DIR=../onnx_models_zjg_full` (set C). To try D-labels: the same line with `../onnx_models_d_labels`; see the pace note below first.
- Pace against set C, same API defaults (`LENGTH_SCALE` 1.1), 20 Cantonese sentences, seed 100+i, total audio seconds (`tmp/sanity_d_labels`): see [training-set-d.md](training-set-d.md) "Export and API sanity".

## Switching back

1. **Code.** `git switch prosody-cfm` (commit or stash work on `semantic-prosody` first; its files are untracked or modified, not committed as of 2026-10-22). The `semantic-prosody` code is optional and
   changes nothing for a checkpoint trained without `--semantic`; a ProsodyCFM from either set loads on that branch as is.
2. **API / playground with set B** (what they served until 2026-10-24): `docker/.env` (git-ignored) has a line `ONNX_MODELS_DIR=../onnx_models_zjg_full` (added 2026-10-24); change it to `ONNX_MODELS_DIR=../onnx_models`
   and run `docker compose -f docker/docker-compose.yml up -d jyutvoice-api` (the container restarts in about 30 s; the playground proxies the API and needs no change). Set C is the same line with `../onnx_models_zjg_full`. **Since 2026-11-28 the line is `ONNX_MODELS_DIR=../onnx_models_d_labels` together with `LENGTH_SCALE=1.15`; to go back to set C use `../onnx_models_zjg_full` and delete the `LENGTH_SCALE` line (default 1.1), then `up -d --no-build` for `docker-compose.yml` and `docker-compose.gpu.yml`.**
3. **API with set A**: `ONNX_MODELS_DIR=../onnx_models_best docker compose -f docker/docker-compose.yml up -d jyutvoice-api` (the mount is read-only; the playground proxies the API and needs no change).
   A variable on the command line wins over `docker/.env`; to make a choice stay, edit the `ONNX_MODELS_DIR` line in `docker/.env`. Not run end to end; check a code-mixed sentence first, set A has no English.
4. **Command line**: `python infer_onnx.py --onnx_dir onnx_models_best` (A) or `--onnx_dir onnx_models` (B).
5. **Using a fallback ProsodyCFM inside a new experiment** (for example as the baseline of a semantic run): `scripts/train_prosody_cfm.py --init-from checkpoints/best_en/prosody_cfm_mix_en.pt ...`
   or `scripts/export_onnx.py --prosody-ckpt <it>`. A ProsodyCFM only works with the encoder it was trained on: A's `prosody_cfm_mix1.pt` with A's encoder, B's with B's.

Never delete any file listed here without the maintainer's confirmation.
