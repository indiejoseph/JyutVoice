#!/bin/sh
#PJM -L rscgrp=a-batch
#PJM -L vnode=1
#PJM -L vnode-core=32
#PJM -L elapse=3:00:00
#PJM -j
#PJM -N e37CPU
# Featurize missing Set E final_v37 clips on Genkai a-batch CPU nodes (zero GPU queue wait;
# cooperates atomically via --claim-dir with GPU featurization jobs).
set -eu

export SE=${SE:-$HOME/jc/projects/jyutvoice-20261202}
export ZR=${ZR:-$HOME/jc/projects/jyutvoice-zjg}
export PY=${PY:-$ZR/venv/bin/python}
export PYTHONPATH=$SE/code
export JV_ROOT=$SE/code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH=$PATH:$HOME/jc/ffmpeg-master-latest-linux64-gpl-shared/bin

NAME=${NAME:-e37}
WORKERS=${WORKERS:-32}
SEL=${SEL:-$SE/data/v37_need_featurize.txt}
SRC=${SRC:-$HOME/jc/projects/speech-dataset-final/diar_run/final_v37/*.parquet}
OUT=${OUT:-$SE/s1_new}
mkdir -p "$OUT" "$SE/claims_$NAME"

echo "== $(date) host $(hostname) NAME=$NAME WORKERS=$WORKERS OUT=$OUT (a-batch CPU)"
START=$(date +%s)
$PY -u "$SE/code/scripts/featurize_s1_rows.py" \
  --parquet "$SRC" \
  --name "$NAME" \
  --out "$OUT" \
  --workers "$WORKERS" \
  --device cpu \
  --min-frames 100 \
  --pretrained "$ZR/pretrained_models" \
  --id-col seg_id \
  --source-col src \
  --duration-col dur_s \
  --lang yue \
  --select "$SEL" \
  --claim-dir "$SE/claims_$NAME" \
  --no-summary
echo "== done $(date) elapsed $(( $(date +%s) - START )) s"
