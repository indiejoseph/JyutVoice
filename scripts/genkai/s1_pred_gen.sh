#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L elapse=4:00:00
#PJM -L gpu=1
#PJM -j
#PJM -N s1PredGen
# Stage 2 of the production-mu fine-tune data (scripts/generate_s1_teacher_mel.py) on one H100 MIG slice: the teacher's own 10-step output for every `mu` that scripts/build_s1_pred_cache.py made (stage-1 parts
# uploaded to $ZR/s1/pred/stage1), written as finished cache parts `$ZR/s1/cache/pred_stage_*.{mel,mu,meta}`. Resumable (a part that exists is skipped): if it stops at TL (exit 3) submit it again.
#   pjsub scripts/genkai/s1_pred_gen.sh        STAGE  default $ZR/s1/pred/stage1   CACHE  default $ZR/s1/cache   TL  clean stop after N seconds (default 13000)
#                                          SHARD  k/n (default 0/1): n jobs side by side, e.g. `for k in 0 1 2 3; do pjsub -x SHARD=$k/4 scripts/genkai/s1_pred_gen.sh; done`
# Runs from $ZR/code_pred (a copy of $ZR/code with the newer scripts), so the shared code tree and the jobs that use it stay untouched.
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
STAGE=${STAGE:-$ZR/s1/pred/stage1}; CACHE=${CACHE:-$ZR/s1/cache}; TL=${TL:-13000}; SHARD=${SHARD:-0/1}
export JV_ROOT=$ZR/code_pred PYTHONPATH=$ZR/code_pred
cd $JV_ROOT
echo "== $(date) host $(hostname) STAGE=$STAGE CACHE=$CACHE TL=$TL SHARD=$SHARD"
nvidia-smi -L | head -2
$PY -u $JV_ROOT/scripts/generate_s1_teacher_mel.py --stage $STAGE --cache $CACHE --pretrained $ZR/pretrained_models --shard $SHARD --time-limit-s $TL
RC=$?
echo "== generate_s1_teacher_mel exit code $RC $(date)"
exit $RC
