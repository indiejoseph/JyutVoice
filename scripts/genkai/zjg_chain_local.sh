#!/bin/sh
# Whole retrain on one box with two GPUs (winrex2): stage 1 encoder on GPU A, then stage 2 (dp, GPU B) and the ProsodyCFM caches (GPU A) in parallel,
# then stage 3 ProsodyCFM (GPU A). Run detached with scripts/genkai/zjg_run_local.sh.
#   ZR PY  work tree and python;  VARIANT  run name;  GPU_A GPU_B  device ids;  PHONE_OVERRIDE SPK_OVERRIDE EXCLUDE  as in the job scripts;
#   ENCODER  a stage-1 checkpoint: skip stage 1 and train stages 2-3 on it;  BATCH LR  stages 2-3 (default 64 / 6e-4);  REPEAT  ProsodyCFM cache repeats (default "1 2 2 1 1 1 1" = the deployed `full`)
set -e
cd $ZR/code
V=${VARIANT:?}; A=${GPU_A:-1}; B=${GPU_B:-2}; export BATCH=${BATCH:-64} LR=${LR:-6e-4}
export PHONE_OVERRIDE SPK_OVERRIDE EXCLUDE
L=$ZR/logs
if [ -n "$ENCODER" ]; then  # ENCODER given (e.g. the shipped $ZR/ckpt/best_en/yue_en_encoder_epoch014.ckpt): no stage 1, stages 2-3 on top of it
  echo "$(date) stage 1 skipped: encoder $ENCODER"
else
echo "$(date) stage 1 encoder on GPU $A"
CUDA_VISIBLE_DEVICES=$A VARIANT=$V sh scripts/genkai/zjg_encoder.sh > $L/${V}_encoder.out 2>&1
ENCODER=$($PY -c "
import glob, torch, sys
c = torch.load('$ZR/runs/enc_$V/ckpt/last.ckpt', map_location='cpu', weights_only=False)['callbacks']
best = [v['best_model_path'] for k, v in c.items() if 'ModelCheckpoint' in k][0]
print(best)")
fi
export ENCODER
echo "$(date) best encoder: $ENCODER"
echo "$(date) stage 2 dp on GPU $B, caches on GPU $A"
CUDA_VISIBLE_DEVICES=$B VARIANT=$V REP_MCE=2 sh scripts/genkai/zjg_dp.sh > $L/${V}_dp.out 2>&1 &
DP=$!
CUDA_VISIBLE_DEVICES=$A CACHE_DIR=$ZR/runs/caches_$V sh scripts/genkai/zjg_caches.sh > $L/${V}_caches.out 2>&1
echo "$(date) stage 3 ProsodyCFM on GPU $A"
CUDA_VISIBLE_DEVICES=$A VARIANT=$V CACHE_DIR=$ZR/runs/caches_$V REPEAT="${REPEAT:-1 2 2 1 1 1 1}" sh scripts/genkai/zjg_prosody.sh > $L/${V}_prosody.out 2>&1
wait $DP
echo "$(date) all stages done"
