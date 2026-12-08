#!/usr/bin/env bash
set -euo pipefail

CONFIRM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
METHOD_ROOT="$(cd -- "${CONFIRM_ROOT}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python}"
CONFIG="${CONFIRM_ROOT}/configs/confirmatory_grid11.json"
SEEDS=(43 44 45 46 47)

for seed in "${SEEDS[@]}"; do
  for method in parm pgc; do
    adapter="${CONFIRM_ROOT}/checkpoints/${method}_seed${seed}/final_checkpoint"
    run_dir="${CONFIRM_ROOT}/results/seed_${seed}/${method}"
    if [[ ! -f "${adapter}/adapter_model.safetensors" ]]; then
      echo "Missing checkpoint: ${adapter}" >&2
      exit 1
    fi
    if [[ -e "${run_dir}/scored_records_evaluator_B.jsonl" ]]; then
      echo "Refusing to overwrite completed run: ${run_dir}" >&2
      exit 1
    fi
    "${PYTHON_BIN}" "${METHOD_ROOT}/benchmark.py" all \
      --config "${CONFIG}" --adapter "${adapter}" --run-dir "${run_dir}" \
      --method "${method}" --device cuda --batch-size-a 2 --batch-size-b 16
  done
done
