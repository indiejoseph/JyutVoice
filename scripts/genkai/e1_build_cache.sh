#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L elapse=2:00:00
#PJM -L gpu=1
#PJM -j
#PJM -N e1Cache
# Build one Stage-3 cache split with --with-text (shared by Arms E1 and E2!).
# Usage: pjsub -x NAME=mce,SRC="$ZR/data/mce_noaudio/shard_*" scripts/genkai/e1_build_cache.sh
# Or for sharded splits: pjsub -x NAME=v37_0,DIR="$SE/data/v37_noaudio",MOD=6,KEEP=0 scripts/genkai/e1_build_cache.sh
set -eu

export SE=${SE:-$HOME/jc/projects/jyutvoice-20261202}
export ZR=${ZR:-$HOME/jc/projects/jyutvoice-zjg}
export PY=${PY:-$ZR/venv/bin/python}
export PYTHONPATH=$SE/code
export NLTK_DATA=$ZR/nltk_data
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

NAME=${NAME:?must set NAME}
ENC_DIR="$SE/runs/enc_e1/ckpt"
ENC_CKPT=${ENC_CKPT:-$($PY -c '
import glob, os, torch
d = "'"$ENC_DIR"'"
best = ""
last = os.path.join(d, "last.ckpt")
if os.path.exists(last):
    ck = torch.load(last, map_location="cpu", weights_only=False)
    for k, v in ck.get("callbacks", {}).items():
        if "ModelCheckpoint" in k and isinstance(v, dict) and v.get("best_model_path"):
            p = v["best_model_path"]
            if os.path.exists(p):
                best = p
if not best:
    cands = sorted(glob.glob(os.path.join(d, "checkpoint_epoch=*.ckpt")), key=os.path.getmtime, reverse=True)
    best = cands[0] if cands else last
print(best)
')}

cd "$SE/code"
mkdir -p "$SE/caches"
CFG="$SE/caches/cfg_${NAME}.yaml"
$PY scripts/genkai/render_config.py configs/e1_enc_set_e.yaml "$CFG" \
  OUT="$SE/caches/unused" EPOCHS=1 WORKERS=4 \
  DEVICES=1 STRATEGY=auto BATCH=16 ACCUM=1 LR=2e-4 \
  INIT="$ENC_CKPT" \
  PHONE_OVERRIDE="$SE/data/phone_override_run.json" \
  SPK_OVERRIDE="$SE/data/spk_swap_e.npz" \
  EXCLUDE="$ZR/drop/drop_fa_yue.txt" \
  VAL_IDS="$SE/data/val_ids_e.txt" \
  DATASETS="    - $ZR/data/mce_noaudio/shard_*"

if [ -n "${DIR:-}" ]; then
  PARTS=$($PY -c '
import glob, os, sys
d, mod, keep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
shards = sorted(p for p in glob.glob(os.path.join(d, "shard_*")) if not p.endswith(".tmp"))
sel = [p for i, p in enumerate(shards) if mod <= 1 or (i % mod) == keep]
print(" ".join(sel))
' "$DIR" "${MOD:-1}" "${KEEP:-0}")
else
  PARTS="$SRC"
fi

echo "== $(date) host $(hostname) building cache_${NAME}.pt from $ENC_CKPT"
$PY -u scripts/build_prosody_cache.py \
  --config "$CFG" --ckpt "$ENC_CKPT" \
  --out "$SE/caches/cache_${NAME}.pt" \
  --device cuda --workers 4 --with-text \
  --dataset-path $PARTS
echo "== done $(date)"
