#!/bin/sh
#PJM -L rscgrp=b-batch
#PJM -L gpu=1
#PJM -L elapse=8:00:00
#PJM -N zjg-prosody
#PJM -j
# Stage 3: ProsodyCFM on the caches (scripts/genkai/zjg_caches.sh). Variants by environment (pjsub -x): VARIANT (run name), CACHES (names, default all), REPEAT (matching integers),
# EPOCHS (default 60), CACHE_DIR (default $ZR/runs/caches), BATCH / LR (default 16 / 3e-4; batch 64 / 6e-4 is 2.8x faster on a 3080). The recipe of the deployed model: teacher 1, MCE 1, corpus 2
# (see docs/training.md); the deployed `full` zoengjyutgaai model used REPEAT "1 2 2 1 1 1 1" (MCE x2, its log on Genkai), not the default below.
set -e
. ${ZR:-$HOME/jc/projects/jyutvoice-zjg}/code/scripts/genkai/zjg_env.sh
VARIANT=${VARIANT:-full}; EPOCHS=${EPOCHS:-60}; BATCH=${BATCH:-16}; LR=${LR:-3e-4}
CACHES=${CACHES:-"teacher mce corpus zjg0 zjg1 zjg2 zjg3"}; REPEAT=${REPEAT:-"1 1 2 1 1 1 1"}
RUN=$ZR/runs/prosody_$VARIANT; mkdir -p $RUN; CACHE_DIR=${CACHE_DIR:-$ZR/runs/caches}
FILES=""; for c in $CACHES; do FILES="$FILES $CACHE_DIR/cache_$c.pt"; done
echo "node $(hostname); run $RUN; caches: $CACHES; repeat: $REPEAT; batch $BATCH lr $LR"
$PY scripts/train_prosody_cfm.py --cache $FILES --repeat $REPEAT --epochs $EPOCHS --batch-size $BATCH --lr $LR --out-dir $RUN --device cuda
