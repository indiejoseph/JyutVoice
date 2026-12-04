#!/bin/sh
# End-to-end Fix #1 pilot on winrex2 (pinned to GPU 2):
#   0. Build cv_noaudio (~45h, cap 400/spk) + en_noaudio (~60h, 35k rows) + unified spk_swap_all.npz
#   1. Train shared Stage-1 TextEncoder (with word_pos, pause_bonus=10, spk_swap) on CV + EN + MCE(x2) + zjg
#   2. Build Stage-3 caches (zjg0..3, mce, cv, en)
#   3. Train StyleFlowPrior
#   4. Train Arm W0 (Pointwise DP + Pointwise ProsodyCFM)
#   5. Train Arm W1 (Fix #1 Coupled ODE DP + Coupled ODE ProsodyCFM + StyleFlowPrior)
#
# Resumable: every completed stage skips cleanly on rerun.
set -eu

ZR=${ZR:-$HOME/projects/JyutVoice/tmp/zjg_train}
EXP=${EXP:-$HOME/projects/JyutVoice/tmp/w2_exp}
PY=${PY:-$ZR/env/bin/python}
CODE=${CODE:-$EXP/code}
GPU=${GPU:-2}

export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export OPENBLAS_NUM_THREADS=6
export NUMEXPR_NUM_THREADS=6
export NLTK_DATA=${NLTK_DATA:-$ZR/nltk_data}
export PYTHONPATH=$CODE

cd "$CODE"
mkdir -p "$EXP/data" "$EXP/runs" "$EXP/caches" "$EXP/logs"

echo "=== [$(date)] winrex2 Fix #1 pilot starting on GPU $GPU ==="

# --- Step 0: Build CV + EN noaudio shards + unified spk_swap_all.npz ---
if [ ! -f "$EXP/data/spk_swap_all.npz" ]; then
  echo "=== [$(date)] Step 0: Building CV + EN shards & spk_swap_all.npz ==="
  $PY scripts/build_w2_cv_en_shards.py \
    --s1-cache "$HOME/projects/JyutVoice/tmp/s1_data/s1_cache" \
    --cv-text "$EXP/cv_text.parquet" \
    --en-text "$EXP/en_text.parquet" \
    --zjg-dir "$ZR/data/zjg/shards" \
    --base-spk-swap "$ZR/spk/spk_swap.npz" \
    --out-dir "$EXP/data" \
    --cv-cap 400 \
    --en-max-rows 45000
fi

# --- Step 1: Shared Stage-1 TextEncoder (10 epochs, warm start from best_en ep14) ---
ENC_DIR="$EXP/runs/enc_w2"
mkdir -p "$ENC_DIR/ckpt"
if [ ! -f "$ENC_DIR/DONE" ]; then
  echo "=== [$(date)] Step 1: Training shared Stage-1 TextEncoder ==="
  DS_LINES="    - $ZR/data/zjg/shards/shard_*\n    - $ZR/data/mce_noaudio/shard_*\n    - $ZR/data/mce_noaudio/shard_*\n    - $EXP/data/cv_noaudio/shard_*\n    - $EXP/data/en_noaudio/shard_*"
  $PY scripts/genkai/render_config.py configs/w2_enc_fix1_pilot.yaml "$ENC_DIR/config.yaml" \
    OUT="$ENC_DIR/ckpt" EPOCHS=10 WORKERS=8 \
    INIT="$ZR/ckpt/best_en/yue_en_encoder_epoch014.ckpt" \
    PHONE_OVERRIDE="$ZR/labels/phone_override_run.json" \
    SPK_OVERRIDE="$EXP/data/spk_swap_all.npz" \
    EXCLUDE="$ZR/drop/drop_fa_yue.txt" \
    DATASETS="$DS_LINES"
  $PY -m jyutvoice.train --config "$ENC_DIR/config.yaml"
  touch "$ENC_DIR/DONE"
fi

# Pick best encoder checkpoint from Lightning's ModelCheckpoint state in last.ckpt (fallback: newest)
ENC_CKPT=$($PY -c '
import glob, os, torch
d = "'"$ENC_DIR/ckpt"'"
best = ""
last = os.path.join(d, "last.ckpt")
if os.path.exists(last):
    ck = torch.load(last, map_location="cpu", weights_only=False)
    for k, v in ck.get("callbacks", {}).items():
        if "ModelCheckpoint" in k and isinstance(v, dict) and v.get("best_model_path"):
            p = v["best_model_path"]
            if os.path.exists(p):
                best = p
if not best:
    cands = sorted(glob.glob(os.path.join(d, "checkpoint_epoch=*.ckpt")), key=os.path.getmtime, reverse=True)
    best = cands[0] if cands else last
print(best)
')
echo "Using encoder checkpoint: $ENC_CKPT"

# --- Step 2: Build Stage-3 caches ---
echo "=== [$(date)] Step 2: Building Stage-3 caches ==="
CACHE_CFG="$EXP/caches/config.yaml"
$PY scripts/genkai/render_config.py configs/yue_en_zjg_flowdp.yaml "$CACHE_CFG" \
  OUT="$EXP/caches/unused" EPOCHS=1 WORKERS=4 BATCH=16 LR=3e-4 \
  EXCLUDE="$ZR/drop/drop_fa_yue.txt" \
  SPK_OVERRIDE="$EXP/data/spk_swap_all.npz" \
  PHONE_OVERRIDE="$ZR/labels/phone_override_run.json" \
  ENCODER="$ENC_CKPT" \
  DATASETS="    - $ZR/data/mce_noaudio/shard_*"

build_cache() {
  name=$1; shift
  if [ -f "$EXP/caches/cache_${name}.pt" ]; then
    echo "  have cache_${name}.pt"
    return
  fi
  echo "  building cache_${name}.pt ..."
  $PY scripts/build_prosody_cache.py --config "$CACHE_CFG" --ckpt "$ENC_CKPT" --out "$EXP/caches/cache_${name}.pt" --device cuda --workers 4 --dataset-path "$@"
}

build_cache mce "$ZR/data/mce_noaudio/shard_*"
build_cache cv "$EXP/data/cv_noaudio/shard_*"
build_cache en "$EXP/data/en_noaudio/shard_*"
for k in 0 1 2 3; do
  ZPARTS=$($PY scripts/genkai/zjg_shards.py "$ZR/data/zjg/shards" --mod 4 --keep $k)
  build_cache "zjg$k" $ZPARTS
done

CACHES="$EXP/caches/cache_mce.pt $EXP/caches/cache_cv.pt $EXP/caches/cache_en.pt $EXP/caches/cache_zjg0.pt $EXP/caches/cache_zjg1.pt $EXP/caches/cache_zjg2.pt $EXP/caches/cache_zjg3.pt"
# Repeats: mce x3 (~83h eff), cv x1 (~45h), en x1 (~60h), zjg0..3 x1 (~137h)
REPEATS="3 1 1 1 1 1 1"

# --- Step 3: Train StyleFlowPrior ---
PRIOR_DIR="$EXP/runs/style_prior"
if [ ! -f "$PRIOR_DIR/style_prior_best.pt" ]; then
  echo "=== [$(date)] Step 3: Training StyleFlowPrior ==="
  $PY scripts/train_fix1_stage23.py --mode prior --cache $CACHES --repeat $REPEATS \
    --epochs 20 --batch-size 64 --lr 1e-3 --out-dir "$PRIOR_DIR" --device cuda
fi

# --- Step 4: Arm W0 (Pointwise baseline on CV + EN + MCE + zjg) ---
W0_DP="$EXP/runs/w0_dp"
if [ ! -f "$W0_DP/duration_best.pt" ]; then
  echo "=== [$(date)] Step 4a: Training W0 Pointwise Duration ==="
  $PY scripts/train_fix1_stage23.py --mode duration --cache $CACHES --repeat $REPEATS \
    --model '{"velocity":"pointwise","norm":"group","spk_embed_dim":192,"cfg_dropout":0.15}' \
    --epochs 20 --batch-size 64 --lr 6e-4 --out-dir "$W0_DP" --device cuda
fi

W0_PRO="$EXP/runs/w0_prosody"
if [ ! -f "$W0_PRO/prosody_cfm_best.pt" ]; then
  echo "=== [$(date)] Step 4b: Training W0 Pointwise ProsodyCFM ==="
  $PY scripts/train_fix1_stage23.py --mode prosody --cache $CACHES --repeat $REPEATS \
    --model '{"velocity":"pointwise","norm":"group","spk_embed_dim":192,"cfg_dropout":0.15}' \
    --epochs 40 --batch-size 64 --lr 6e-4 --out-dir "$W0_PRO" --device cuda
fi

# --- Step 5: Arm W1 (Fix #1 Coupled ODE + StyleFlowPrior on exact same encoder & caches) ---
W1_DP="$EXP/runs/w1_dp"
if [ ! -f "$W1_DP/duration_best.pt" ]; then
  echo "=== [$(date)] Step 5a: Training W1 Coupled ODE Duration ==="
  $PY scripts/train_fix1_stage23.py --mode duration --cache $CACHES --repeat $REPEATS \
    --style-prior "$PRIOR_DIR/style_prior_best.pt" \
    --model '{"velocity":"ode","norm":"channel","spk_embed_dim":0,"pause_embed":true,"clause_pos":true,"n_vel_attn":2,"vel_heads":4,"aux_total_weight":0.1,"cfg_dropout":0.0}' \
    --epochs 20 --batch-size 64 --lr 4e-4 --sample-steps 8 --out-dir "$W1_DP" --device cuda
fi

W1_PRO="$EXP/runs/w1_prosody"
if [ ! -f "$W1_PRO/prosody_cfm_best.pt" ]; then
  echo "=== [$(date)] Step 5b: Training W1 Coupled ODE ProsodyCFM ==="
  $PY scripts/train_fix1_stage23.py --mode prosody --cache $CACHES --repeat $REPEATS \
    --style-prior "$PRIOR_DIR/style_prior_best.pt" \
    --model '{"velocity":"ode","norm":"channel","spk_embed_dim":0,"n_ode_attn":2,"ode_heads":4,"cfg_dropout":0.0}' \
    --epochs 40 --batch-size 48 --lr 4e-4 --out-dir "$W1_PRO" --device cuda
fi

echo "=== [$(date)] ALL STAGES COMPLETE ==="
