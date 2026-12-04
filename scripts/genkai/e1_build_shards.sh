#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L elapse=3:00:00
#PJM -L gpu=1
#PJM -j
#PJM -N e1Shards
# Build Set E HF noaudio shards (PART=cv, en, v37, or meta).
# Usage: pjsub -x PART=cv scripts/genkai/e1_build_shards.sh
set -eu

export SE=${SE:-$HOME/jc/projects/jyutvoice-20261202}
export ZR=${ZR:-$HOME/jc/projects/jyutvoice-zjg}
export PY=${PY:-$ZR/venv/bin/python}
export PYTHONPATH=$SE/code
export NLTK_DATA=$ZR/nltk_data
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

PART=${PART:-cv}
cd "$SE/code"
echo "== $(date) host $(hostname) PART=$PART"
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
  --cv-cap 1000
echo "== done $(date)"
