#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L elapse=3:00:00
#PJM -L gpu=1
#PJM -j
#PJM -N s1Feat
# S1 features (mel, mu = flow-encoder decoder_h, x-vector) of a subset of speech-dataset-final on one H100 MIG slice (1g.12gb, 4 cores): scripts/featurize_s1_rows.py. Several of these jobs fill ONE cache
# (claims by mkdir), submit as many as you like:   pjsub -x NAME=ds,MAXU=0 scripts/genkai/s1_featurize.sh      (pjsub -x takes commas between variables, no spaces)
#   NAME   part prefix (default s1ds)         MAXU  only the first N units, 0 = all (benchmark: 8)       WORKERS  default 4
#   SEL    id list (default $ZR/s1/ids_cap4.txt)   SRC  shard glob (default final_v32/*.parquet)         OUT  cache dir (default $ZR/s1/cache_$NAME-less: $ZR/s1/cache)
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
export PATH=$PATH:$HOME/jc/ffmpeg-master-latest-linux64-gpl-shared/bin
NAME=${NAME:-s1ds}; MAXU=${MAXU:-0}; WORKERS=${WORKERS:-4}
SEL=${SEL:-$ZR/s1/ids_cap4.txt}
SRC=${SRC:-$HOME/jc/projects/speech-dataset-final/diar_run/final_v32/*.parquet}
OUT=${OUT:-$ZR/s1/cache}
export JV_ROOT=$ZR/code
mkdir -p $OUT $ZR/s1/claims_$NAME
echo "== $(date) host $(hostname) NAME=$NAME MAXU=$MAXU WORKERS=$WORKERS OUT=$OUT"
nvidia-smi -L | head -2
START=$(date +%s)
$PY -u $ZR/code/scripts/featurize_s1_rows.py --parquet "$SRC" --name $NAME --out $OUT --workers $WORKERS --device cuda --min-frames 250 --pretrained $ZR/pretrained_models \
  --id-col seg_id --source-col src --duration-col dur_s --lang yue --select $SEL --claim-dir $ZR/s1/claims_$NAME --no-summary --max-units $MAXU
echo "== done $(date) elapsed $(( $(date +%s) - START )) s"
