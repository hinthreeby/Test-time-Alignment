#!/usr/bin/env bash
cd "$(dirname "$0")"; PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10
W="python3 gpu_watcher.py --min-free-mb 6000 --num-gpus 1 --stable-checks 3 --poll-seconds 30 --lock locks/gpu.lock --max-retries 20 --max-wait-hours 72"
$W --log logs/phase20c_c1.watcher.log -- ./run_20c.sh c1 1 > logs/phase20c_c1.out 2>&1
grep -q "phase c1 complete" logs/phase20c_c1.out && $W --log logs/phase20c_score_c1.watcher.log -- $PY step2_score.py --subdir phase20c --resume --min-free-mib 6000 > logs/phase20c_score_c1.out 2>&1
