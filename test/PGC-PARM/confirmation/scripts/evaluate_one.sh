#!/usr/bin/env bash
set -euo pipefail

CONFIRM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
METHOD_ROOT="$(cd -- "${CONFIRM_ROOT}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python}"
CUDA_IDS="${CUDA_IDS:-0}"
METHOD="${METHOD:?Set METHOD=parm or METHOD=pgc}"
PROFILE="${PROFILE:-confirmatory}"
SEEDS=(43 44 45 46 47)

case "${METHOD}" in
  parm|pgc) ;;
  *) echo "METHOD must be parm or pgc" >&2; exit 2 ;;
esac

case "${PROFILE}" in
  confirmatory)
    CONFIG="${CONFIRM_ROOT}/configs/confirmatory_grid11.json"
    RESULTS_ROOT="${CONFIRM_ROOT}/results"
    ;;
  pilot20)
    CONFIG="${CONFIRM_ROOT}/configs/pilot20_grid11.json"
    RESULTS_ROOT="${CONFIRM_ROOT}/results_pilot20"
    ;;
  *) echo "PROFILE must be confirmatory or pilot20" >&2; exit 2 ;;
esac

for seed in "${SEEDS[@]}"; do
  adapter="${CONFIRM_ROOT}/checkpoints/${METHOD}_seed${seed}/final_checkpoint"
  run_dir="${RESULTS_ROOT}/seed_${seed}/${METHOD}"

  if [[ ! -f "${adapter}/adapter_model.safetensors" ]]; then
    echo "Missing checkpoint: ${adapter}" >&2
    exit 1
  fi
  if [[ -e "${run_dir}/scored_records_evaluator_B.jsonl" ]]; then
    echo "Refusing to overwrite completed run: ${run_dir}" >&2
    exit 1
  fi

  echo "Evaluating ${METHOD}, seed ${seed}, profile ${PROFILE}, physical GPU ${CUDA_IDS}"
  CUDA_VISIBLE_DEVICES="${CUDA_IDS}" "${PYTHON_BIN}" \
    "${METHOD_ROOT}/benchmark.py" all \
    --config "${CONFIG}" --adapter "${adapter}" --run-dir "${run_dir}" \
    --method "${METHOD}" --device cuda --batch-size-a 2 --batch-size-b 16
done
