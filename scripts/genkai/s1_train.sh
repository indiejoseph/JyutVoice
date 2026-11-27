#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L elapse=6:00:00
#PJM -L gpu=1
#PJM -j
#PJM -N s1Train
# S1 distillation (scripts/train_s1.py) on one H100 MIG slice (1g.12gb). A run is a CHAIN of these jobs: train_s1.py stops cleanly after TL seconds (checkpoint, exit code 3) and this script
# submits the next job with --resume until the run is finished. pjsub -x takes commas between variables and no spaces, so values cannot contain commas:
#   pjsub -x RUN=pilot,TOTAL=800,BS=8 scripts/genkai/s1_train.sh
#   RUN  directory name under $ZR/s1/runs (default pilot)   CACHE  default $ZR/s1/cache   TOTAL  optimizer steps (multiple of GS)   BS  default 8   GS  group-steps, default 4
#   LR   peak learning rate (default 3e-5)   TL   seconds before the clean stop (default 19800 = 5.5 h of the 6 h limit)   TEMP  source temperature (default 0.5)   EVAL  eval every N steps (default 0 = start and end of each job)
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
RUN=${RUN:-pilot}; CACHE=${CACHE:-$ZR/s1/cache}; TOTAL=${TOTAL:-800}; BS=${BS:-8}; GS=${GS:-4}; TL=${TL:-19800}; TEMP=${TEMP:-0.5}; EVAL=${EVAL:-0}; LR=${LR:-3e-5}
export JV_ROOT=$ZR/code
OUT=$ZR/s1/runs/$RUN
mkdir -p $OUT
echo "== $(date) host $(hostname) RUN=$RUN CACHE=$CACHE TOTAL=$TOTAL BS=$BS GS=$GS TL=$TL TEMP=$TEMP LR=$LR"
nvidia-smi -L | head -2
$PY -u $ZR/code/scripts/train_s1.py --cache $CACHE --out $OUT --pretrained $ZR/pretrained_models --total-steps $TOTAL --bs $BS --group-steps $GS \
  --source-temp $TEMP --lr $LR --eval-every $EVAL --ckpt-every 200 --resume --time-limit-s $TL
RC=$?
echo "== train_s1 exit code $RC $(date)"
if [ $RC -eq 3 ]; then
  # 2026-11-27: on a compute node pjsub was "command not found" (the chain stopped at step 11,048 for 30 min). Prefer one long job: pjsub -L elapse=9:00:00 -x ...,TL=31000 (accepted on b-batch-mig).
  cd $ZR/code && { command -v pjsub >/dev/null || PATH=$PATH:/usr/local/bin; pjsub -x RUN=$RUN,CACHE=$CACHE,TOTAL=$TOTAL,BS=$BS,GS=$GS,TL=$TL,TEMP=$TEMP,EVAL=$EVAL,LR=$LR scripts/genkai/s1_train.sh; } && echo "next job of the chain submitted" || echo "RESUBMIT FAILED: submit by hand from a login node"
fi
exit $RC
