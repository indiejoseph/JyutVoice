#!/bin/sh
#PJM -L rscgrp=c-batch
#PJM -L gpu=1
#PJM -L elapse=8:00:00
#PJM -j
#PJM -N e1Stg23
# Train Arm E1 Stage 2/3 on Genkai H100 80GB: StyleFlowPrior -> E1 Coupled ODE DP (regularized) -> E1 Coupled ODE ProsodyCFM.
# Resumable: skips any stage whose *_best.pt already exists.
set -eu

export SE=${SE:-$HOME/jc/projects/jyutvoice-20261202}
export ZR=${ZR:-$HOME/jc/projects/jyutvoice-zjg}
export PY=${PY:-$ZR/venv/bin/python}
export PYTHONPATH=$SE/code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

cd "$SE/code"
echo "== $(date) host $(hostname) Arm E1 Stage 2/3"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

CACHES="$SE/caches/cache_mce.pt $SE/caches/cache_cv.pt $SE/caches/cache_en.pt $SE/caches/cache_zjg0.pt $SE/caches/cache_zjg1.pt $SE/caches/cache_v37_0.pt $SE/caches/cache_v37_1.pt $SE/caches/cache_v37_2.pt $SE/caches/cache_v37_3.pt $SE/caches/cache_v37_4.pt $SE/caches/cache_v37_5.pt"
# Repeats: mce x8 (~220h eff), cv x1 (74h), en x1 (159h), zjg x2 (274h), v37 x1 (1000h) -> ~1727h eff
REPEATS="8 1 1 2 2 1 1 1 1 1 1"

PRIOR_DIR="$SE/runs/e1_style_prior"
if [ ! -f "$PRIOR_DIR/style_prior_best.pt" ]; then
  echo "=== [$(date)] Training E1 StyleFlowPrior ==="
  $PY -u scripts/train_fix1_stage23.py --mode prior --cache $CACHES --repeat $REPEATS \
    --epochs 12 --batch-size 128 --lr 1e-3 --out-dir "$PRIOR_DIR" --device cuda
fi

DP_DIR="$SE/runs/e1_dp"
if [ ! -f "$DP_DIR/duration_best.pt" ]; then
  echo "=== [$(date)] Training E1 Coupled ODE Duration (regularized style_z) ==="
  $PY -u scripts/train_fix1_stage23.py --mode duration --cache $CACHES --repeat $REPEATS \
    --style-prior "$PRIOR_DIR/style_prior_best.pt" \
    --style-noise 0.15 --style-prior-prob 0.25 \
    --model '{"velocity":"ode","norm":"channel","spk_embed_dim":0,"pause_embed":true,"clause_pos":true,"n_vel_attn":2,"vel_heads":4,"aux_total_weight":0.1,"style_dropout":0.35,"cfg_dropout":0.0}' \
    --epochs 15 --batch-size 128 --lr 4e-4 --sample-steps 8 --out-dir "$DP_DIR" --device cuda
fi

PRO_DIR="$SE/runs/e1_prosody"
if [ ! -f "$PRO_DIR/prosody_cfm_best.pt" ]; then
  echo "=== [$(date)] Training E1 Coupled ODE ProsodyCFM ==="
  $PY -u scripts/train_fix1_stage23.py --mode prosody --cache $CACHES --repeat $REPEATS \
    --style-prior "$PRIOR_DIR/style_prior_best.pt" \
    --style-noise 0.05 --style-prior-prob 0.15 \
    --model '{"velocity":"ode","norm":"channel","spk_embed_dim":0,"n_ode_attn":2,"ode_heads":4,"style_dropout":0.15,"cfg_dropout":0.0}' \
    --epochs 25 --batch-size 96 --lr 4e-4 --out-dir "$PRO_DIR" --device cuda
fi

echo "=== [$(date)] ARM E1 COMPLETE ==="
