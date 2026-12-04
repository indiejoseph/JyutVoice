#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=8:00:00
#PJM -j
#PJM -N e1EncMIG
# Train Set E shared Stage-1 TextEncoder (word_pos(5), ~1,329 h real speech) on a Genkai H100 MIG slice
# (1g.12gb, 4 cores, 33 GB RAM): batch_size=32 x accum=2 (eff 64), workers=4, 6 epochs (~160k steps).
set -eu

export SE=${SE:-$HOME/jc/projects/jyutvoice-20261202}
export ZR=${ZR:-$HOME/jc/projects/jyutvoice-zjg}
export PY=${PY:-$ZR/venv/bin/python}
export PYTHONPATH=$SE/code
export NLTK_DATA=$ZR/nltk_data
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

EPOCHS=${EPOCHS:-6}
RUN="$SE/runs/enc_e1"
mkdir -p "$RUN/ckpt"
cd "$SE/code"

# Per-epoch balance: v37 (998h x1), zjg (137h x2 = 274h), MCE (27.6h x10 = 276h), EN (95.6h x1), CV (70.5h x1)
MCE_10=""
for k in 1 2 3 4 5 6 7 8 9 10; do
  MCE_10="${MCE_10}    - $ZR/data/mce_noaudio/shard_*\n"
done
DS_LINES="    - $SE/data/v37_noaudio/shard_*\n    - $ZR/data/zjg/shards/shard_*\n    - $ZR/data/zjg/shards/shard_*\n${MCE_10}    - $SE/data/en_noaudio/shard_*\n    - $SE/data/cv_noaudio/shard_*"

$PY scripts/genkai/render_config.py configs/e1_enc_set_e.yaml "$RUN/config.yaml" \
  OUT="$RUN/ckpt" EPOCHS="$EPOCHS" WORKERS=4 \
  DEVICES=1 STRATEGY=auto BATCH=32 ACCUM=2 LR=2e-4 \
  INIT="$ZR/ckpt/best_en/yue_en_encoder_epoch014.ckpt" \
  PHONE_OVERRIDE="$SE/data/phone_override_run.json" \
  SPK_OVERRIDE="$SE/data/spk_swap_e.npz" \
  EXCLUDE="$ZR/drop/drop_fa_yue.txt" \
  VAL_IDS="$SE/data/val_ids_e.txt" \
  DATASETS="$DS_LINES"

echo "== $(date) host $(hostname) starting Stage-1 enc_e1 on MIG (BATCH=32x2, EPOCHS=$EPOCHS)"
nvidia-smi -L
$PY -u -m jyutvoice.train --config "$RUN/config.yaml"
touch "$RUN/DONE"
echo "== done $(date)"
