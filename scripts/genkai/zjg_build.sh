#!/bin/sh
#PJM -L rscgrp=b-batch
#PJM -L gpu=1
#PJM -L elapse=3:00:00
#PJM -N zjg-build
#PJM -j
# The zoengjyutgaai rows (5-25 s clips): plan (normalise, segment with pydips), build (CAMPPlus, S3 tokens, flow-encoder decoder_h, silence flags), verify.
set -e
. ${ZR:-$HOME/jc/projects/jyutvoice-zjg}/code/scripts/genkai/zjg_env.sh
D=$ZR/data/zjg
echo "node $(hostname), $(nproc) cores"
$PY scripts/build_zjg_dataset.py plan --parquet "$ZR/data/zjg_raw/data/*.parquet" --out-dir $D --workers 28
$PY scripts/build_zjg_dataset.py build --out-dir $D --pretrained $ZR/pretrained_models --probe $ZR/ckpt/silence_probe.npz --workers 28
$PY scripts/build_zjg_dataset.py verify --out-dir $D
