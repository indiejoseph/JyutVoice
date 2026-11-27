#!/bin/sh
#PJM -L rscgrp=a-batch
#PJM -L elapse=0:30:00
#PJM -L vnode-core=16
#PJM -j
#PJM -N s2Part
# S2 x-vector swap partners (scripts/build_s2_partners.py) for the s1ds parts of the S1 cache -> $ZR/s1/ctr/partners.npz. CPU only (a chunked cosine-similarity matrix per source).   pjsub scripts/genkai/s2_partners.sh
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
export JV_ROOT=$ZR/code OMP_NUM_THREADS=16
echo "== $(date) host $(hostname)"
$PY -u $ZR/code/scripts/build_s2_partners.py --cache $ZR/s1/cache --prefix s1ds --out $ZR/s1/ctr/partners.npz --k 8 --min-cos ${MINCOS:-0.7}
echo "== done $(date)"
