#!/bin/sh
#PJM -L rscgrp=b-batch
#PJM -L gpu=1
#PJM -L elapse=3:00:00
#PJM -N zjg-caches
#PJM -j
# ProsodyCFM caches from the frozen English-capable encoder: one file per kind of row (teacher, MCE, corpus subset) and the zoengjyutgaai rows in four parts
# (a cache is one pickle read whole into memory; the parts are interleaved shards, see zjg_shards.py). Rebuilds the three older caches, which were not kept.
set -e
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
C=$ZR/runs/caches; mkdir -p $C
$PY scripts/genkai/render_config.py configs/yue_en_zjg_flowdp.yaml $C/config.yaml ZR=$ZR OUT=$C/unused EPOCHS=1 WORKERS=4 DATASETS="    - $ZR/data/teacher/rows_main"
ENC=$ZR/ckpt/best_en/yue_en_encoder_epoch014.ckpt
ONLY=${ONLY:-all}  # pjsub -x ONLY="teacher mce corpus" builds just those; the default builds every cache that is missing
cache() { name=$1; shift; [ "$ONLY" = all ] || case " $ONLY " in *" $name "*) ;; *) return;; esac; [ -f $C/cache_$name.pt ] && { echo "have $name"; return; }; $PY scripts/build_prosody_cache.py --config $C/config.yaml --ckpt $ENC --out $C/cache_$name.pt --device cuda --dataset-path "$@"; }
cache teacher "$ZR/data/teacher/rows_main"
cache mce "$ZR/data/mce_noaudio/shard_*"
cache corpus "$ZR/data/corpus_noaudio/data"
# four interleaved parts (shard number mod 4), so that any one part or pair of parts covers all four works
zpart() { $PY scripts/genkai/zjg_shards.py $ZR/data/zjg/shards --mod 4 --keep $1; }
for k in 0 1 2 3; do cache zjg$k $(zpart $k); done
ls -la $C/*.pt
