#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10
until grep -q "phase calib complete" logs/step2_calib.out 2>/dev/null; do sleep 60; done
python3 gpu_watcher.py --min-free-mb 22000 --num-gpus 1 --stable-checks 3 --poll-seconds 30 --lock locks/gpu.lock --log logs/step2_2a.watcher.log --max-retries 5 --max-wait-hours 72 -- ./run_phase.sh 2a 4 > logs/step2_2a.out 2>&1
grep -q "phase 2a complete" logs/step2_2a.out && python3 gpu_watcher.py --min-free-mb 15000 --num-gpus 1 --stable-checks 3 --poll-seconds 30 --lock locks/gpu.lock --log logs/step2_score_2a.watcher.log --max-retries 5 --max-wait-hours 72 -- $PY step2_score.py --resume > logs/step2_score_2a.out 2>&1
