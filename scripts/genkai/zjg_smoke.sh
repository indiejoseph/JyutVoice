#!/bin/sh
#PJM -L rscgrp=b-batch
#PJM -L gpu=1
#PJM -L elapse=0:25:00
#PJM -N zjg-smoke
#PJM -j
# Smoke test of the zoengjyutgaai row builder on a compute node (offline): a few hundred clips planned, a few rows built and verified.
set -e
. ${ZR:-$HOME/jc/projects/jyutvoice-zjg}/code/scripts/genkai/zjg_env.sh
D=$ZR/data/zjg_smoke
rm -rf $D
echo "node $(hostname), $(nproc) cores"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
$PY scripts/build_zjg_dataset.py plan --parquet "$ZR/data/zjg_raw/data/mouzaakdung-*.parquet" --out-dir $D --workers 8 --limit 600
$PY scripts/build_zjg_dataset.py build --out-dir $D --pretrained $ZR/pretrained_models --probe $ZR/ckpt/silence_probe.npz --workers 8 --limit-rows 6 --shards 0,1
$PY scripts/build_zjg_dataset.py verify --out-dir $D --sample 3
