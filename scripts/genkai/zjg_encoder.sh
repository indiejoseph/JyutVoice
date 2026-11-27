#!/bin/sh
#PJM -L rscgrp=b-batch
#PJM -L gpu=1
#PJM -L elapse=3:00:00
#PJM -N zjg-encoder
#PJM -j
# Stage 1 (text encoder) retrained like the shipped best_en (configs/yue_en_encoder.yaml: corpus subset + MCE, 15 epochs, warm start from the
# Cantonese-only encoder), with the stage 2-3 data choices. Environment:
#   VARIANT  name of the run (default enc)   PHONE_OVERRIDE  {row id: phone string} json (default null)   SPK_OVERRIDE  .npz (default null)
#   EXCLUDE  YAML list of drop lists (default null)   INIT  warm-start checkpoint (default $ZR/ckpt/init/yue_nobert_epoch009.ckpt)
# The best epoch by validation loss is what stages 2-3 should take as ENCODER (ls $ZR/runs/enc_<VARIANT>/ckpt).
set -e
. ${ZR:-$HOME/jc/projects/jyutvoice-zjg}/code/scripts/genkai/zjg_env.sh
VARIANT=${VARIANT:-enc}; PHONE_OVERRIDE=${PHONE_OVERRIDE:-null}; SPK_OVERRIDE=${SPK_OVERRIDE:-null}; EXCLUDE=${EXCLUDE:-null}
INIT=${INIT:-$ZR/ckpt/init/yue_nobert_epoch009.ckpt}
RUN=$ZR/runs/enc_$VARIANT; mkdir -p $RUN
$PY scripts/genkai/render_config.py configs/yue_en_encoder_run.yaml $RUN/config.yaml OUT=$RUN/ckpt WORKERS=12 INIT=$INIT \
  PHONE_OVERRIDE="$PHONE_OVERRIDE" SPK_OVERRIDE="$SPK_OVERRIDE" EXCLUDE="$EXCLUDE" DATASETS="    - $ZR/data/corpus_noaudio/data\n    - $ZR/data/mce_noaudio/shard_*"
echo "node $(hostname); run $RUN"; grep -nE "dataset_path|corpus_noaudio|mce_noaudio|phone_override|spk_override|exclude_ids|init_ckpt|dirpath" $RUN/config.yaml
$PY -m jyutvoice.train --config $RUN/config.yaml
