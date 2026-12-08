#!/usr/bin/env bash
cd "$(dirname "$0")"; PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10
W="python3 gpu_watcher.py --min-free-mb 6000 --num-gpus 1 --stable-checks 3 --poll-seconds 30 --lock locks/gpu.lock --max-retries 20 --max-wait-hours 24"
$W --log logs/task1_p19.watcher.log -- $PY task1_measure.py --sample p19 > logs/task1_p19.out 2>&1
$W --log logs/task1_p18pos.watcher.log -- $PY task1_measure.py --sample p18pos > logs/task1_p18pos.out 2>&1
