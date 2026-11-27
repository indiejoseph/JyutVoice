#!/bin/sh
#PJM -L rscgrp=a-batch
#PJM -L elapse=2:00:00
#PJM -L vnode-core=16
#PJM -j
#PJM -N s2Ctr
# S2 contour channels (scripts/build_s2_contours.py) for the cache parts that came from the Genkai dataset shards (part prefix s1ds). CPU only: pyworld DIO + ffmpeg Opus decoding, about 18x real time per core.
# Several of these jobs fill ONE output directory (a part is taken by mkdir in the claim directory), so submit as many as you like (about 8; a-batch memory limit is 61,840 MiB per job):
#   pjsub -x NAME=s1ds,WORKERS=14 scripts/genkai/s2_contours.sh        (pjsub -x takes commas between variables, no spaces)
#   NAME  part prefix (default s1ds)   WORKERS  default 14   SRC  shard glob (default final_v33/*.parquet)   OUT  default $ZR/s1/ctr   MAXP  only the first N parts, 0 = all
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
export PATH=$PATH:$HOME/jc/ffmpeg-master-latest-linux64-gpl-shared/bin
export PYTHONPATH=$ZR/pylibs_s2   # pyworld, installed with `pip install --no-deps --target`; the shared venv is left alone
NAME=${NAME:-s1ds}; WORKERS=${WORKERS:-14}; MAXP=${MAXP:-0}
SRC=${SRC:-$HOME/jc/projects/speech-dataset-final/diar_run/final_v33/*.parquet}
OUT=${OUT:-$ZR/s1/ctr}
export JV_ROOT=$ZR/code
mkdir -p $OUT $ZR/s1/claims_ctr
echo "== $(date) host $(hostname) NAME=$NAME WORKERS=$WORKERS OUT=$OUT SRC=$SRC"
START=$(date +%s)
$PY -u $ZR/code/scripts/build_s2_contours.py --parquet "$SRC" --name $NAME --cache $ZR/s1/cache --out $OUT --id-col seg_id --source-col src --duration-col dur_s --lang yue \
  --workers $WORKERS --claim-dir $ZR/s1/claims_ctr --max-parts $MAXP
echo "== done $(date) elapsed $(( $(date +%s) - START )) s"
