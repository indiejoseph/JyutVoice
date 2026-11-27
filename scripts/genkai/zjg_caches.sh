#!/bin/sh
#PJM -L rscgrp=b-batch
#PJM -L gpu=1
#PJM -L elapse=3:00:00
#PJM -N zjg-caches
#PJM -j
# ProsodyCFM caches from the frozen English-capable encoder: one file per kind of row (teacher, MCE, corpus subset) and the zoengjyutgaai rows in four parts
# (a cache is one pickle read whole into memory; the parts are interleaved shards, see zjg_shards.py). Rebuilds the three older caches, which were not kept.
set -e
. ${ZR:-$HOME/jc/projects/jyutvoice-zjg}/code/scripts/genkai/zjg_env.sh
C=${CACHE_DIR:-$ZR/runs/caches}; mkdir -p $C  # CACHE_DIR: a new directory for a new data selection (existing caches there are reused, not rebuilt)
SPK_OVERRIDE=${SPK_OVERRIDE:-null}  # speaker-level x-vectors (.npz from scripts/build_spk_override.py) for the encoder input and the cached spk
PHONE_OVERRIDE=${PHONE_OVERRIDE:-null}  # {row id: phone string} json of corrected labels
ENCODER=${ENCODER:-$ZR/ckpt/best_en/yue_en_encoder_epoch014.ckpt}  # frozen stage-1 checkpoint
EXCLUDE=${EXCLUDE:-null}  # YAML list of drop-list files, e.g. EXCLUDE="[$ZR/drop/drop_mce.txt, $ZR/drop/drop_zjg.txt]"
$PY scripts/genkai/render_config.py configs/yue_en_zjg_flowdp.yaml $C/config.yaml OUT=$C/unused EPOCHS=1 WORKERS=4 BATCH=16 LR=3e-4 EXCLUDE="$EXCLUDE" SPK_OVERRIDE="$SPK_OVERRIDE" PHONE_OVERRIDE="$PHONE_OVERRIDE" ENCODER="$ENCODER" DATASETS="    - $ZR/data/teacher/rows_main"
ENC=$ENCODER
ONLY=${ONLY:-all}  # pjsub -x ONLY="teacher mce corpus" builds just those; the default builds every cache that is missing
cache() { name=$1; shift; [ "$ONLY" = all ] || case " $ONLY " in *" $name "*) ;; *) return;; esac; [ -f $C/cache_$name.pt ] && { echo "have $name"; return; }; $PY scripts/build_prosody_cache.py --config $C/config.yaml --ckpt $ENC --out $C/cache_$name.pt --device cuda --dataset-path "$@"; }
cache teacher "$ZR/data/teacher/rows_main"
cache mce "$ZR/data/mce_noaudio/shard_*"
cache corpus "$ZR/data/corpus_noaudio/data"
# four interleaved parts (shard number mod 4), so that any one part or pair of parts covers all four works
zpart() { $PY scripts/genkai/zjg_shards.py $ZR/data/zjg/shards --mod 4 --keep $1; }
for k in 0 1 2 3; do cache zjg$k $(zpart $k); done
ls -la $C/*.pt
