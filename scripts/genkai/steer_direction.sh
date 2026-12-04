#!/bin/sh
#PJM -L rscgrp=a-batch
#PJM -L elapse=0:40:00
#PJM -L vnode-core=4
#PJM -j
#PJM -N steerDir
# scripts/steer_direction.py on two zjg contour caches (CPU): the delivery direction in x-vector space -> $ZR/steer/steer_dir.npz
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
mkdir -p $ZR/steer
echo "== $(date) host $(hostname)"
$PY -u $ZR/code_ctr/scripts/steer_direction.py --cache $ZR/runs/caches_ctr/cache_zjgc0.pt $ZR/runs/caches_ctr/cache_zjgc1.pt --out $ZR/steer/steer_dir.npz --frac 0.2
echo "== exit code $? $(date)"
