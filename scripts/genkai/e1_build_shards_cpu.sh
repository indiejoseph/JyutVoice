#!/bin/sh
#PJM -L rscgrp=a-batch
#PJM -L vnode=1
#PJM -L vnode-core=8
#PJM -L elapse=1:00:00
#PJM -j
#PJM -N e1ShdCPU
# Build CPU-friendly Set E shards (PART=en or PART=meta) on Genkai a-batch.
set -eu

export SE=${SE:-$HOME/jc/projects/jyutvoice-20261202}
export ZR=${ZR:-$HOME/jc/projects/jyutvoice-zjg}
export PY=${PY:-$ZR/venv/bin/python}
export PYTHONPATH=$SE/code
export NLTK_DATA=$ZR/nltk_data
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

PART=${PART:-en}
WORKERS=${WORKERS:-16}
MOD=${MOD:-1}
KEEP=${KEEP:-0}
cd "$SE/code"
echo "== $(date) host $(hostname) PART=$PART WORKERS=$WORKERS MOD=$MOD KEEP=$KEEP (a-batch CPU)"
$PY -u scripts/genkai/build_set_e_shards.py \
  --part "$PART" \
  --s1-cache "$ZR/s1/cache" \
  --s1-new "$SE/s1_new" \
  --v37-meta "$SE/data/v37_meta.parquet" \
  --cv-text "$SE/data/cv_text.parquet" \
  --en-text "$SE/data/en_text.parquet" \
  --zjg-dir "$ZR/data/zjg/shards" \
  --mce-dir "$ZR/data/mce_noaudio" \
  --base-spk-swap "$ZR/spk/spk_swap.npz" \
  --out-dir "$SE/data" \
  --cv-cap 1000 \
  --workers "$WORKERS" \
  --mod "$MOD" \
  --keep "$KEEP"
echo "== done $(date)"
