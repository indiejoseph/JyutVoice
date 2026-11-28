#!/bin/sh
#PJM -L rscgrp=b-batch-mig
#PJM -L elapse=9:00:00
#PJM -L gpu=1
#PJM -j
#PJM -N ctrHead
# ProsodyCFM contour head (docs/intmeanflow-decoder-plan.md section 2, "ProsodyCFM extra output channels"): samples the three relative contour channels (f0_rel, voiced, energy_rel) the S2 / S3 decoder takes,
# jointly with decoder_h, from the text side only. ONE job on one H100 MIG slice (4 cores), three resumable stages (pjsub inside a compute-node job is not available, and TL stops cleanly with exit code 3):
#   A  contour caches: the zoengjyutgaai parts rebuilt with `build_prosody_cache.py --contours` (the contour is computed from each row's own audio inside the loader workers, so it sits on the row's 50 Hz grid:
#      no id join). A 32-row smoke build is checked first (shapes, coverage); a part that already exists is skipped; a part is written to *.tmp and renamed, so a killed job leaves no half file.
#   B  train only the head (`--contour --ctr-only`) on top of the deployed ProsodyCFM ($INIT), whose decoder_h branch stays bit-identical (frozen, loss not computed). `--resume` continues after TL.
#   C  the gate (scripts/eval_contour_head.py: F0 sd, voiced fraction, jitter, energy sd / range, seed spread, expressiveness correlation) on held-out valid rows -> $RUN/gate.json (does not change the exit code).
#   pjsub -x RUN=ctr_a TL=30000 scripts/genkai/zjg_contour_head.sh        (pjsub -x takes commas between variables, no spaces)
#   RUN     directory under $ZR/runs (default ctr_head)   STAGES  letters, default ABC (STAGES=A with PARTS=2 builds one part: submit four such jobs to build in parallel, then one with STAGES=BC)
#   PARTS   zjg parts to use, joined with + (default 0+1+2+3: every 4th shard each, 63,810 clips / 137 h in total; the contour is the cost: pyworld DIO, ~18x real time per core, ~34 audio-h per part)
#   CACHE_DIR  where the contour caches go (default $ZR/runs/caches_ctr)   WORKERS  loader workers while building (default 4 = the slice's cores)
#   INIT    the ProsodyCFM to put the head on (default $ZR/runs/prosody_full/prosody_cfm_best.pt = the deployed set C `full` model; it MUST be the model whose encoder, labels and speaker overrides built the caches:
#           ENCODER / SPK_OVERRIDE / PHONE_OVERRIDE / EXCLUDE as in zjg_caches.sh, defaults are those of runs/caches)
#   EPOCHS (20)  BATCH (16)  LR (3e-4)  CTRW contour loss weight (1.0)  EXPRDROP expressiveness-scalar dropout (0.3)  TL clean stop after N seconds in total (default 30000)  GATE_ROWS (300)
#   CODE    code tree to run (default $ZR/code_ctr). The shared $ZR/code is OLDER than the repo (no ProsodyCFM contour head, no `clause_position`, no spk_override), so make a copy once and overlay the repo's
#           jyutvoice/ scripts/ configs/ onto it (defaults of the newer code reproduce the older behaviour; the stage-A smoke build fails within a minute if something does not fit):
#             ssh genkai.hpc.kyushu-u.ac.jp 'cp -a ~/jc/projects/jyutvoice-zjg/code ~/jc/projects/jyutvoice-zjg/code_ctr'
#             rsync -a --exclude __pycache__ jyutvoice scripts configs genkai.hpc.kyushu-u.ac.jp:jc/projects/jyutvoice-zjg/code_ctr/
set -e
. $HOME/jc/projects/jyutvoice-zjg/code/scripts/genkai/zjg_env.sh
set +e
CODE=${CODE:-$ZR/code_ctr}
[ -f $CODE/jyutvoice/prosody/contour_head.py ] || { echo "== $CODE has no contour head: sync the code first (see the header)"; exit 1; }
export PYTHONPATH=$CODE:$ZR/pylibs_s2   # pyworld lives in pylibs_s2 (pip install --no-deps --target; the shared venv is left alone)
export PATH=$PATH:$HOME/jc/ffmpeg-master-latest-linux64-gpl-shared/bin JV_ROOT=$CODE
cd $CODE
RUN=${RUN:-ctr_head}; STAGES=${STAGES:-ABC}; PARTS=${PARTS:-0+1+2+3}; WORKERS=${WORKERS:-4}; TL=${TL:-30000}
EPOCHS=${EPOCHS:-20}; BATCH=${BATCH:-16}; LR=${LR:-3e-4}; CTRW=${CTRW:-1.0}; EXPRDROP=${EXPRDROP:-0.3}; GATE_ROWS=${GATE_ROWS:-300}
C=${CACHE_DIR:-$ZR/runs/caches_ctr}; OUT=$ZR/runs/$RUN
ENCODER=${ENCODER:-$ZR/ckpt/best_en/yue_en_encoder_epoch014.ckpt}; INIT=${INIT:-$ZR/runs/prosody_full/prosody_cfm_best.pt}
SPK_OVERRIDE=${SPK_OVERRIDE:-null}; PHONE_OVERRIDE=${PHONE_OVERRIDE:-null}; EXCLUDE=${EXCLUDE:-null}
STAGES=$(echo "$STAGES" | tr -d " ,+"); PARTS=$(echo "$PARTS" | tr "+," "  ")  # pjsub -x cannot carry a value with a space: STAGES=BC, PARTS=0+1
mkdir -p $C $OUT
START=$(date +%s)
echo "== $(date) host $(hostname) CODE=$CODE RUN=$RUN STAGES=$STAGES PARTS=$PARTS WORKERS=$WORKERS TL=$TL C=$C INIT=$INIT EPOCHS=$EPOCHS BATCH=$BATCH LR=$LR CTRW=$CTRW EXPRDROP=$EXPRDROP"
nvidia-smi -L | head -2
FIRST=$(echo $PARTS | cut -d' ' -f1)
has() { case "$STAGES" in *$1*) return 0;; esac; return 1; }
CFG=$C/config_p$(echo $PARTS | tr -d " ").yaml

if has A; then
  $PY scripts/genkai/render_config.py configs/yue_en_zjg_flowdp.yaml $CFG OUT=$C/unused EPOCHS=1 WORKERS=4 BATCH=16 LR=3e-4 EXCLUDE="$EXCLUDE" SPK_OVERRIDE="$SPK_OVERRIDE" PHONE_OVERRIDE="$PHONE_OVERRIDE" ENCODER="$ENCODER" DATASETS="    - $ZR/data/teacher/rows_main" || exit 1
  zpart() { $PY scripts/genkai/zjg_shards.py $ZR/data/zjg/shards --mod 4 --keep $1; }
  K=$FIRST; NEED=0; for k in $PARTS; do [ -f $C/cache_zjgc$k.pt ] || NEED=1; done
  if [ $NEED = 1 ]; then
  echo "== smoke: 32 rows of part $K with contours"
  $PY -u scripts/build_prosody_cache.py --config $CFG --ckpt $ENCODER --out $C/smoke_$K.pt --device cuda --contours --workers $WORKERS --max-rows 32 --dataset-path $(zpart $K) || { echo "== smoke build FAILED"; exit 1; }
  $PY - $C/smoke_$K.pt <<'PYEOF' || { echo "== smoke check FAILED"; exit 1; }
import sys, torch
d = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
rows = d["train"] + d["valid"]
with_c = [r for r in rows if r["ctr"] is not None]
assert rows and len(with_c) >= 0.9 * len(rows), (len(with_c), len(rows))
for r in with_c:
    assert tuple(r["ctr"].shape) == (r["h"].shape[0], 3), (r["ctr"].shape, r["h"].shape)
    assert set(r["ctr"][:, 1].float().unique().tolist()) <= {0.0, 1.0}
print("smoke ok:", len(with_c), "of", len(rows), "rows have a contour;", sum(r["ctr_sd"] == r["ctr_sd"] for r in with_c), "with a usable pitch; meta", d["meta"].get("contours"))
PYEOF
  rm -f $C/smoke_$K.pt
  fi
  for k in $PARTS; do
    if [ -f $C/cache_zjgc$k.pt ]; then echo "have zjgc$k"; continue; fi
    echo "== $(date) building zjgc$k"
    rm -f $C/cache_zjgc$k.pt.tmp
    $PY -u scripts/build_prosody_cache.py --config $CFG --ckpt $ENCODER --out $C/cache_zjgc$k.pt.tmp --device cuda --contours --workers $WORKERS --dataset-path $(zpart $k) \
      && mv $C/cache_zjgc$k.pt.tmp $C/cache_zjgc$k.pt || { echo "== build of zjgc$k FAILED"; exit 1; }
  done
  ls -la $C/*.pt
fi

if has B; then
  FILES=""; for k in $PARTS; do FILES="$FILES $C/cache_zjgc$k.pt"; done
  for f in $FILES; do [ -f $f ] || { echo "== missing $f (stage A not done)"; exit 1; }; done
  LEFT=$(( TL - ($(date +%s) - START) )); [ $LEFT -lt 600 ] && { echo "== only ${LEFT}s of TL left: submit again with STAGES=BC"; exit 3; }
  echo "== $(date) training the head, ${LEFT}s left of TL"
  $PY -u scripts/train_prosody_cfm.py --cache $FILES --contour --ctr-only --init-from $INIT --epochs $EPOCHS --batch-size $BATCH --lr $LR --ctr-weight $CTRW --ctr-expr-dropout $EXPRDROP \
    --eval-every 5 --out-dir $OUT --device cuda --resume --time-limit-s $LEFT
  RC=$?
  echo "== train_prosody_cfm exit code $RC $(date)"
  [ $RC -ne 0 ] && exit $RC
fi

if has C; then
  F=$C/cache_zjgc$FIRST.pt
  echo "== $(date) gate on valid rows of $F"
  $PY -u scripts/eval_contour_head.py --cache $F --ckpt $OUT/prosody_cfm_best.pt --split valid --rows $GATE_ROWS --seeds 3 --expr own --device cuda --json $OUT/gate.json --no-fail
  echo "-- without the expressiveness target"
  $PY -u scripts/eval_contour_head.py --cache $F --ckpt $OUT/prosody_cfm_best.pt --split valid --rows $GATE_ROWS --seeds 3 --expr none --device cuda --json $OUT/gate_noexpr.json --no-fail
fi
echo "== done $(date) elapsed $(( $(date +%s) - START )) s"
