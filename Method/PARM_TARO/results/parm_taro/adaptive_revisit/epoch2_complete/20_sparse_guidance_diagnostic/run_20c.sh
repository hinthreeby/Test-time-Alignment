#!/usr/bin/env bash
# usage: run_20c.sh <c1|c2> <nshards>   (inside gpu_watcher)
cd "$(dirname "$0")"; PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10; N=${2:-1}; rc=0; pids=()
for i in $(seq 0 $((N-1))); do $PY step2c_anti_gate.py --phase "$1" --resume --shard "$i/$N" > "logs/phase20c_$1_s$i.out" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc -eq 0 ] && echo "phase $1 complete" || echo "a shard failed (re-run: --resume skips finished cases)"; exit $rc
