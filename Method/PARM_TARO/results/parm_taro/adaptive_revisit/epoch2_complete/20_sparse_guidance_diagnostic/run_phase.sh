#!/usr/bin/env bash
# usage: run_phase.sh <calib|2a|2b> <nshards>   (run INSIDE gpu_watcher; one watcher slot, N shard processes, ~5.2 GB each)
set -u
cd "$(dirname "$0")"
PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10
PHASE=$1; N=${2:-4}; rc=0; pids=()
for i in $(seq 0 $((N-1))); do
  $PY step2_sparse_static_parm.py --phase "$PHASE" --resume --shard "$i/$N" > "logs/step2_${PHASE}_s${i}.out" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
if [ $rc -ne 0 ]; then echo "a shard failed (re-run with same command: --resume skips finished cases)"; exit 1; fi
if [ "$PHASE" = "calib" ]; then $PY step2_sparse_static_parm.py --phase calib --finalize --resume > logs/step2_calib_finalize.out 2>&1 || exit 1; fi
echo "phase $PHASE complete"
