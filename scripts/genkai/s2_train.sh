#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L elapse=9:00:00
#PJM -L gpu=1
#PJM -j
#PJM -N s2Train
# S2 (scripts/train_s2.py) on one H100 MIG slice (1g.12gb): fine-tune the CosyVoice2 flow decoder on real mel with the three relative contour channels (the `s1ds` parts of the S1 cache + $ZR/s1/ctr). Meant to run as ONE
# long job (pjsub inside a compute-node job is not available: the S1 chain broke on it 2026-11-27): TL stops it cleanly with a checkpoint (exit code 3) and the same command with --resume continues it.
#   pjsub -x RUN=s2_main,TOTAL=30000,BS=16 scripts/genkai/s2_train.sh      (pjsub -x takes commas between variables, no spaces)
#   RUN  directory under $ZR/s2/runs   TOTAL  optimizer steps   BS  default 16   LR  estimator lr (default 1e-5)   PLR  contour projection lr (default 3e-4)   TL  clean stop after N seconds (default 30000)
#   EVAL  eval every N steps (default 1000)   CTRDROP  contour dropout (default 0.25)   SWAP  x-vector swap probability (default 1)   TEMP  source temperature (default 0.5)
#   Variant b (2026-11-27, after the first probes: the full fine-tune drifted the unconditioned decoder, register -1..-3 st and tilt, and the flat voices stayed flat):
#   FREEZE=1  train only the contour adapter (the estimator stays the teacher's)   HIDDEN=N  conv adapter with N hidden channels (0 = the 1x1 projection)
#   FLATP=p  probability that the x-vector partner is a flatter clip of the same speaker   FLATM=1.5  how many semitones of F0 sd flatter
#   pjsub -x RUN=s2_b,TOTAL=30000,BS=16,FREEZE=1,HIDDEN=64,PLR=1e-3,FLATP=0.5 scripts/genkai/s2_train.sh
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
RUN=${RUN:-s2_pilot}; TOTAL=${TOTAL:-300}; BS=${BS:-16}; LR=${LR:-1e-5}; PLR=${PLR:-3e-4}; TL=${TL:-30000}; EVAL=${EVAL:-1000}; CTRDROP=${CTRDROP:-0.25}; SWAP=${SWAP:-1}; TEMP=${TEMP:-0.5}
FREEZE=${FREEZE:-0}; HIDDEN=${HIDDEN:-0}; FLATP=${FLATP:-0}; FLATM=${FLATM:-1.5}
EXTRA=""; [ "$FREEZE" = "1" ] && EXTRA="--freeze-estimator"
export JV_ROOT=$ZR/code
OUT=$ZR/s2/runs/$RUN
mkdir -p $OUT
echo "== $(date) host $(hostname) RUN=$RUN TOTAL=$TOTAL BS=$BS LR=$LR PLR=$PLR TL=$TL EVAL=$EVAL CTRDROP=$CTRDROP SWAP=$SWAP TEMP=$TEMP FREEZE=$FREEZE HIDDEN=$HIDDEN FLATP=$FLATP FLATM=$FLATM"
nvidia-smi -L | head -2
$PY -u $ZR/code/scripts/train_s2.py --cache $ZR/s1/cache --ctr $ZR/s1/ctr --partners $ZR/s1/ctr/partners.npz --prefix s1ds --out $OUT --pretrained $ZR/pretrained_models --total-steps $TOTAL --bs $BS --lr $LR --proj-lr $PLR \
  --eval-every $EVAL --ckpt-every 250 --ctr-drop $CTRDROP --swap-prob $SWAP --source-temp $TEMP --proj-hidden $HIDDEN --swap-flat-prob $FLATP --swap-flat-margin $FLATM $EXTRA --resume --time-limit-s $TL
RC=$?
echo "== train_s2 exit code $RC $(date)"
exit $RC
