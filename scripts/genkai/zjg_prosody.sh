#!/bin/sh
#PJM -L rscgrp=b-batch
#PJM -L gpu=1
#PJM -L elapse=8:00:00
#PJM -N zjg-prosody
#PJM -j
# Stage 3: ProsodyCFM on the caches (scripts/genkai/zjg_caches.sh). Variants by environment (pjsub -x): VARIANT (run name), CACHES (names, default all), REPEAT (matching integers),
# EPOCHS (default 60). The recipe of the deployed model: teacher 1, MCE 1, corpus 2 (see docs/training.md); the zoengjyutgaai parts are added with the repeat you choose.
set -e
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
VARIANT=${VARIANT:-full}; EPOCHS=${EPOCHS:-60}
CACHES=${CACHES:-"teacher mce corpus zjg0 zjg1 zjg2 zjg3"}; REPEAT=${REPEAT:-"1 1 2 1 1 1 1"}
RUN=$ZR/runs/prosody_$VARIANT; mkdir -p $RUN
FILES=""; for c in $CACHES; do FILES="$FILES $ZR/runs/caches/cache_$c.pt"; done
echo "node $(hostname); run $RUN; caches: $CACHES; repeat: $REPEAT"
$PY scripts/train_prosody_cfm.py --cache $FILES --repeat $REPEAT --epochs $EPOCHS --out-dir $RUN --device cuda
