#!/bin/sh
#PJM -L rscgrp=b-batch
#PJM -L gpu=1
#PJM -L elapse=8:00:00
#PJM -N zjg-dp
#PJM -j
# Stage 2 (flow duration sampler, encoder frozen) on teacher rows + MCE + the zoengjyutgaai rows. Variants by environment (pjsub -x):
#   VARIANT  name of the run (default full)
#   ZJG_MOD  "M:k1 k2" keeps the zoengjyutgaai shards whose number mod M is k1 or k2 (default: all shards)
#   REP_TEACHER, REP_MCE  how many times those sets are listed (default 1)    EPOCHS (default 20)
#   EXCLUDE  YAML list of forced-alignment drop lists (default null = every row)
#   SPK_OVERRIDE  .npz of speaker-level x-vectors (scripts/build_spk_override.py) instead of each row's own (default null)
#   PHONE_OVERRIDE  {row id: phone string} json of corrected labels (default null)   ENCODER  frozen stage-1 checkpoint (default the shipped best_en)
#   BATCH, LR  batch size and AdamW learning rate (default 16 / 3e-4 = the shipped recipe; batch 64 / 6e-4 is 4x faster on a 3080, winrex 2026-11-25)
set -e
. ${ZR:-$HOME/jc/projects/jyutvoice-zjg}/code/scripts/genkai/zjg_env.sh
VARIANT=${VARIANT:-full}; EPOCHS=${EPOCHS:-20}; EXCLUDE=${EXCLUDE:-null}; REP_TEACHER=${REP_TEACHER:-1}; REP_MCE=${REP_MCE:-1}; BATCH=${BATCH:-16}; LR=${LR:-3e-4}; SPK_OVERRIDE=${SPK_OVERRIDE:-null}
PHONE_OVERRIDE=${PHONE_OVERRIDE:-null}; ENCODER=${ENCODER:-$ZR/ckpt/best_en/yue_en_encoder_epoch014.ckpt}
RUN=$ZR/runs/dp_$VARIANT; mkdir -p $RUN
LINES=""
add() { LINES="${LINES}    - $1\\n"; }
i=0; while [ $i -lt $REP_TEACHER ]; do add "$ZR/data/teacher/rows_main"; i=$((i+1)); done
i=0; while [ $i -lt $REP_MCE ]; do add "$ZR/data/mce_noaudio/shard_*"; i=$((i+1)); done
if [ -n "$ZJG_MOD" ]; then
  for d in $($PY scripts/genkai/zjg_shards.py $ZR/data/zjg/shards --mod ${ZJG_MOD%%:*} --keep ${ZJG_MOD#*:}); do add "$d"; done
else
  add "$ZR/data/zjg/shards/shard_*"
fi
$PY scripts/genkai/render_config.py configs/yue_en_zjg_flowdp.yaml $RUN/config.yaml OUT=$RUN/ckpt EPOCHS=$EPOCHS WORKERS=24 BATCH=$BATCH LR=$LR EXCLUDE="$EXCLUDE" SPK_OVERRIDE="$SPK_OVERRIDE" PHONE_OVERRIDE="$PHONE_OVERRIDE" ENCODER="$ENCODER" DATASETS="${LINES%\\n}"
echo "node $(hostname); run $RUN; batch $BATCH lr $LR"; grep -n -A6 "dataset_path:" $RUN/config.yaml; grep -nE "exclude_ids|spk_override|phone_override|init_ckpt|batch_size|lr:" $RUN/config.yaml
$PY -m jyutvoice.train --config $RUN/config.yaml
