#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L elapse=1:00:00
#PJM -L gpu=1
#PJM -j
#PJM -N s2MuProbe
# scripts/probe_s2_mu.py: does T2 follow a real contour less well with acoustic-model `mu` than with real-token `mu`? (docs/intmeanflow-decoder-plan.md section 9.1)
#   pjsub -x TAG=a,ROWS=24 scripts/genkai/s2_mu_probe.sh        T2 = $ZR/s2/runs/$T2RUN/ckpt.pt (default s2_b2)   output $ZR/s2/eval/mu_probe_$TAG
set -e
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
set +e
CODE=${CODE:-$ZR/code_ctr}
export PYTHONPATH=$CODE:$ZR/pylibs_s2 JV_ROOT=$CODE
export PATH=$PATH:$HOME/jc/ffmpeg-master-latest-linux64-gpl-shared/bin
cd $CODE
TAG=${TAG:-a}; ROWS=${ROWS:-24}; T2RUN=${T2RUN:-s2_b2}; CACHE=${CACHE:-$ZR/runs/caches_ctr/cache_zjgc0.pt}; HEAD=${HEAD:-$ZR/runs/ctr_head/prosody_cfm_best.pt}
OUT=$ZR/s2/eval/mu_probe_$TAG
mkdir -p $OUT
echo "== $(date) host $(hostname) TAG=$TAG ROWS=$ROWS T2RUN=$T2RUN CACHE=$CACHE HEAD=$HEAD"
nvidia-smi -L | head -2
$PY -u scripts/probe_s2_mu.py --cache $CACHE --head $HEAD --t2 $ZR/s2/runs/$T2RUN/ckpt.pt --voices $ZR/voices_probe.npz --out $OUT --pretrained $ZR/pretrained_models \
  --rows $ROWS --device cuda --threads 4 --save-wavs
RC=$?
echo "== probe_s2_mu exit code $RC $(date)"
exit $RC
