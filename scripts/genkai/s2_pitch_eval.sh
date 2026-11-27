#!/bin/sh
#PJM -L rscgrp=a-batch
#PJM -L elapse=1:00:00
#PJM -L vnode-core=16
#PJM -j
#PJM -N s2Pitch
# S2 pitch gate probe (scripts/eval_s2_pitch.py) on CPU: oracle-contour cross-resynthesis of expressive held-out clips with the six evaluation voices' x-vectors.
#   pjsub -x RUN=s2_main,TAG=a,NCLIPS=12,W=1.5 scripts/genkai/s2_pitch_eval.sh   G=1.5+2: also render with the oracle contour's f0_rel scaled by 1.5 and 2 (conditions s2_g1.5, s2_g2); in W and G a '+' stands for ','     (RUN: $ZR/s2/runs/RUN/ckpt.pt (a COPY is made first: the trainer rewrites it)   output $ZR/s2/eval/RUN_TAG)
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
export JV_ROOT=$ZR/code
export PYTHONPATH=$ZR/pylibs_s2   # pyworld (the contour tracker)
RUN=${RUN:-s2_main}; TAG=${TAG:-a}; NCLIPS=${NCLIPS:-12}; W=${W:-}; G=${G:-}
W=$(echo "$W" | tr '+' ','); G=$(echo "$G" | tr '+' ',')
OUT=$ZR/s2/eval/${RUN}_$TAG
mkdir -p $OUT
cp $ZR/s2/runs/$RUN/ckpt.pt $OUT/ckpt_copy.pt
echo "== $(date) host $(hostname) RUN=$RUN TAG=$TAG NCLIPS=$NCLIPS W=$W G=$G"
$PY -u $ZR/code/scripts/eval_s2_pitch.py --cache $ZR/s1/cache --ctr $ZR/s1/ctr --voices $ZR/voices_probe.npz --ckpt $OUT/ckpt_copy.pt --out $OUT --pretrained $ZR/pretrained_models \
  --n-clips $NCLIPS --threads 16 --w "$W" --f0-gains "$G" --save-wavs
echo "== done $(date)"
