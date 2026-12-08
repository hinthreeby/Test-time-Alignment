#!/usr/bin/env bash
cd "$(dirname "$0")"; PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10
W="python3 gpu_watcher.py --min-free-mb 7000 --num-gpus 1 --stable-checks 2 --poll-seconds 60 --lock ../locks/gpu.lock --max-retries 5 --max-wait-hours 72"
$W --log ../logs/c3_smoke.watcher.log -- $PY c3_fusion_equiv.py --smoke > ../logs/c3_smoke.out 2>&1 || exit 1
$W --log ../logs/c3.watcher.log -- $PY c3_fusion_equiv.py > ../logs/c3.out 2>&1 || exit 1
$W --log ../logs/e2_smoke.watcher.log -- $PY e2_length.py --smoke > ../logs/e2_smoke.out 2>&1 || exit 1
echo smoke_e2_done > ../logs/e2_smoke.done
