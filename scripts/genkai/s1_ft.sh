#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L elapse=9:00:00
#PJM -L gpu=1
#PJM -j
#PJM -N s1Ft
# Fine-tune of the S1 student on production-style `mu` (scripts/train_s1.py --init-student, data from build_s1_pred_cache.py + generate_s1_teacher_mel.py, parts `pred_*` in the S1 cache) mixed with the real-token
# sources, optionally with a high-band weight on the velocity loss. One long job (pjsub inside a compute-node job is not available): TL stops it cleanly with a checkpoint (exit code 3); the same command resumes it.
#   pjsub -x RUN=s1_ft_a,TOTAL=8000,HF=0 scripts/genkai/s1_ft.sh        pjsub -x RUN=s1_ft_b,TOTAL=8000,HF=1 scripts/genkai/s1_ft.sh
#   RUN  directory under $ZR/s1/runs   INIT  student to start from (default $ZR/s1/runs/s1_lr1e5/student_estimator.pt)   TOTAL  optimizer steps (multiple of GS, default 8000)   BS  default 8   GS  default 4
#   LR  peak learning rate (default 1e-5)   HF  extra weight on the 4-8 kHz mel bins (default 0 = the plain loss)   SHARE  prefix=share of the draws from the production-style sources (default pred_=0.5)
#   TL  seconds before the clean stop (default 31000 of the 9 h limit)   EVAL  eval every N steps (default 1000)   TEMP  source temperature inside each group (default 0.5)
# Runs from $ZR/code_pred (a copy of $ZR/code with the newer scripts), so the shared code tree and the jobs that use it stay untouched.
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
RUN=${RUN:-s1_ft}; INIT=${INIT:-$ZR/s1/runs/s1_lr1e5/student_estimator.pt}; TOTAL=${TOTAL:-8000}; BS=${BS:-8}; GS=${GS:-4}; LR=${LR:-1e-5}; HF=${HF:-0}; SHARE=${SHARE:-pred_=0.5}; TL=${TL:-31000}; EVAL=${EVAL:-1000}; TEMP=${TEMP:-0.5}
export JV_ROOT=$ZR/code_pred PYTHONPATH=$ZR/code_pred
cd $JV_ROOT
OUT=$ZR/s1/runs/$RUN
mkdir -p $OUT
echo "== $(date) host $(hostname) RUN=$RUN INIT=$INIT TOTAL=$TOTAL BS=$BS GS=$GS LR=$LR HF=$HF SHARE=$SHARE TL=$TL EVAL=$EVAL TEMP=$TEMP"
nvidia-smi -L | head -2
$PY -u $JV_ROOT/scripts/train_s1.py --cache $ZR/s1/cache --out $OUT --pretrained $ZR/pretrained_models --total-steps $TOTAL --bs $BS --group-steps $GS --lr $LR --warmup 200 \
  --source-temp $TEMP --prefix-share $SHARE --hf-weight $HF --init-student $INIT --eval-every $EVAL --ckpt-every 250 --resume --time-limit-s $TL
RC=$?
echo "== train_s1 exit code $RC $(date)"
exit $RC
