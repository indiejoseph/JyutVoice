#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L elapse=9:00:00
#PJM -L gpu=1
#PJM -j
#PJM -N s3Train
# S3 (scripts/train_s3.py) on one H100 MIG slice (1g.12gb): IntMeanFlow re-distillation of the S2 model T2 (10 steps, follows the contour) into the 1-2 step student, which is initialised FROM T2 (estimator + contour
# projection) plus an identity-initialised `r` mixer. Run it only after S2 has passed its gate (docs/intmeanflow-decoder-plan.md, section 3). ONE long job (no pjsub inside compute-node jobs); TL stops it cleanly
# with a checkpoint (exit code 3), the same command with --resume continues it.
#   pjsub -x RUN=s3_main,TOTAL=25000,BS=16,S2RUN=s2_main scripts/genkai/s3_train.sh      (pjsub -x takes commas between variables, no spaces)
#   RUN  directory under $ZR/s3/runs   TOTAL  optimizer steps (a multiple of 4)   BS  default 16   LR  default 1e-5   S2RUN  the S2 run whose ckpt.pt is the teacher (default s2_main)   TEACHER  a checkpoint path instead
#   INIT  an S1 student (student_estimator.pt) to start the student's estimator from (only with a T2 whose backbone is the S1 teacher's, i.e. S2 variant b): then only the contour path is new
#   W  contour guidance weight of the teacher (default 1; any other value costs a third teacher branch)   CTRDROP  contour dropout (default 0.25)   TL  clean stop after N seconds (default 30000)   EVAL  eval every N steps (default 1000)
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
RUN=${RUN:-s3_pilot}; TOTAL=${TOTAL:-100}; BS=${BS:-16}; LR=${LR:-1e-5}; S2RUN=${S2RUN:-s2_main}; W=${W:-1}; CTRDROP=${CTRDROP:-0.25}; TL=${TL:-30000}; EVAL=${EVAL:-1000}; INIT=${INIT:-}
INITARG=""; [ -n "$INIT" ] && INITARG="--init-estimator $INIT"
TEACHER=${TEACHER:-$ZR/s2/runs/$S2RUN/ckpt.pt}
export JV_ROOT=$ZR/code
OUT=$ZR/s3/runs/$RUN
mkdir -p $OUT
echo "== $(date) host $(hostname) RUN=$RUN TOTAL=$TOTAL BS=$BS LR=$LR TEACHER=$TEACHER W=$W CTRDROP=$CTRDROP TL=$TL EVAL=$EVAL INIT=$INIT"
nvidia-smi -L | head -2
$PY -u $ZR/code/scripts/train_s3.py --cache $ZR/s1/cache --ctr $ZR/s1/ctr --partners $ZR/s1/ctr/partners.npz --prefix s1ds --teacher $TEACHER --out $OUT --pretrained $ZR/pretrained_models \
  --total-steps $TOTAL --bs $BS --lr $LR --w-contour $W --ctr-drop $CTRDROP --eval-every $EVAL --ckpt-every 250 $INITARG --resume --time-limit-s $TL
RC=$?
echo "== train_s3 exit code $RC $(date)"
exit $RC
