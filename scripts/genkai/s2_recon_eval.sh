#!/bin/sh
#PJM -L rscgrp=a-batch
#PJM -L elapse=1:30:00
#PJM -L vnode-core=16
#PJM -j
#PJM -N s2Recon
# S2 reconstruction probe (scripts/eval_s2_recon.py) on CPU: held-out real clips rendered with their own mu / x-vector / contour by the teacher and by the S2 checkpoints.
#   pjsub -x TAG=a,FULL=s2_main,ADAPTER=s2_b2,PER=4 scripts/genkai/s2_recon_eval.sh      (FULL / ADAPTER: run directories under $ZR/s2/runs; ADAPTER may be empty; output $ZR/s2/eval/recon_TAG)
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
export JV_ROOT=$ZR/code
export PYTHONPATH=$ZR/pylibs_s2
TAG=${TAG:-a}; FULL=${FULL:-s2_main}; ADAPTER=${ADAPTER:-}; PER=${PER:-4}
OUT=$ZR/s2/eval/recon_$TAG
mkdir -p $OUT
CK=""
for R in $FULL $ADAPTER; do cp $ZR/s2/runs/$R/ckpt.pt $OUT/ckpt_$R.pt; CK="$CK --ckpt $R=$OUT/ckpt_$R.pt"; done
echo "== $(date) host $(hostname) TAG=$TAG FULL=$FULL ADAPTER=$ADAPTER PER=$PER"
$PY -u $ZR/code/scripts/eval_s2_recon.py --cache $ZR/s1/cache --ctr $ZR/s1/ctr --out $OUT --pretrained $ZR/pretrained_models --per-source $PER --threads 16 --save-wavs $CK
echo "== done $(date)"
