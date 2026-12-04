#!/bin/sh
#PJM -L rscgrp=c-batch
#PJM -L gpu=1
#PJM -L elapse=2:55:00
#PJM -j
#PJM -N e2Sem
# Train Arm E2 (SemanticEncoder + E2 Coupled ODE DP + E2 Coupled ODE ProsodyCFM) on E1's exact Stage-3 caches.
set -eu

export SE=${SE:-$HOME/jc/projects/jyutvoice-20261202}
export ZR=${ZR:-$HOME/jc/projects/jyutvoice-zjg}
export PY=${PY:-$ZR/venv/bin/python}
export PYTHONPATH=$SE/code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

cd "$SE/code"
CACHES="$SE/caches/cache_mce.pt $SE/caches/cache_cv.pt $SE/caches/cache_en.pt $SE/caches/cache_zjg0.pt $SE/caches/cache_zjg1.pt $SE/caches/cache_v37_0.pt $SE/caches/cache_v37_1.pt $SE/caches/cache_v37_2.pt $SE/caches/cache_v37_3.pt $SE/caches/cache_v37_4.pt $SE/caches/cache_v37_5.pt"
REPEATS="8 1 1 2 2 1 1 1 1 1 1"
PRIOR="$SE/runs/e1_style_prior/style_prior_best.pt"
V37M="$SE/data/v37_meta.parquet"

SEM_DIR="$SE/runs/e2_semantic"
if [ ! -f "$SEM_DIR/semantic_best.pt" ]; then
  echo "=== [$(date)] Step E2a: Pretraining SemanticEncoder ==="
  $PY -u scripts/train_e2_semantic.py --mode semantic --cache $CACHES --repeat $REPEATS --v37-meta "$V37M" \
    --epochs 4 --batch-size 128 --lr 1e-3 --out-dir "$SEM_DIR" --device cuda
fi

DP_DIR="$SE/runs/e2_dp"
if [ ! -f "$DP_DIR/duration_best.pt" ]; then
  echo "=== [$(date)] Step E2b: Training E2 Semantic + Coupled ODE Duration ==="
  $PY -u scripts/train_e2_semantic.py --mode duration --cache $CACHES --repeat $REPEATS --v37-meta "$V37M" \
    --style-prior "$PRIOR" --semantic-ckpt "$SEM_DIR/semantic_best.pt" \
    --style-noise 0.15 --style-prior-prob 0.25 --sem-dropout 0.15 --aux-weight 0.1 \
    --epochs 8 --batch-size 128 --lr 4e-4 --out-dir "$DP_DIR" --device cuda
fi

PRO_DIR="$SE/runs/e2_prosody"
if [ ! -f "$PRO_DIR/prosody_cfm_best.pt" ]; then
  echo "=== [$(date)] Step E2c: Training E2 Semantic + Coupled ODE ProsodyCFM ==="
  $PY -u scripts/train_e2_semantic.py --mode prosody --cache $CACHES --repeat $REPEATS --v37-meta "$V37M" \
    --style-prior "$PRIOR" --semantic-ckpt "$SEM_DIR/semantic_best.pt" \
    --style-noise 0.05 --style-prior-prob 0.15 --sem-dropout 0.15 --aux-weight 0.1 \
    --epochs 10 --batch-size 96 --lr 4e-4 --out-dir "$PRO_DIR" --device cuda
fi

echo "=== [$(date)] ARM E2 COMPLETE ==="
