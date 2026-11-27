#!/bin/sh
# Run one of the zjg job scripts outside PJM (winrex / winrex2): detached from the ssh session, stdout AND stderr into one log (Lightning's progress bar,
# the drop-list counts and the epoch lines go to stdout), so `tail -f` the log to follow it.
#
#   ZR=~/projects/JyutVoice/tmp/zjg_train PY=$ZR/env/bin/python CUDA_VISIBLE_DEVICES=1 VARIANT=fa_full BATCH=64 LR=6e-4 \
#     sh $ZR/code/scripts/genkai/zjg_run_local.sh $ZR/code/scripts/genkai/zjg_prosody.sh $ZR/logs/fa_prosody.out
#
# Prints the process id; stop the run with `kill <pid>` (never pkill -f a pattern that also appears in your own command line).
set -e
[ $# -eq 2 ] || { echo "usage: $0 <job script> <log file>" >&2; exit 2; }
mkdir -p "$(dirname "$2")"
# Cap torch's CPU threads (default: one per core). Two runs on one 56-core box at the default thrashed (winrex2 2026-11-25: 143 threads, 6-9 M context
# switches/s, ProsodyCFM's GPU at 0-20%). The GPU does the work; loader workers already use one thread each. Override with OMP_NUM_THREADS=...
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-${OMP_NUM_THREADS:-6}}
PYTHONUNBUFFERED=1 setsid nohup sh "$1" > "$2" 2>&1 < /dev/null &
echo "started $1 as pid $! (log $2)"
