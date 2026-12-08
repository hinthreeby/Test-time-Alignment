#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10}"
CUDA_IDS="${CUDA_IDS:-0}"
SEED="${SEED:-42}"
ADAPTER="${ADAPTER:-${ROOT}/outputs/unprojected_lam025_steps250_seed${SEED}/final_checkpoint}"
RUN_DIR="${RUN_DIR:-${ROOT}/results/dev10_grid11_seed${SEED}}"
CONFIG="${CONFIG:-${ROOT}/configs/dev10_grid11.json}"
[[ -f "${ADAPTER}/adapter_model.safetensors" ]] || { echo "Missing adapter: ${ADAPTER}" >&2; exit 1; }
CUDA_VISIBLE_DEVICES="${CUDA_IDS}" "${PYTHON_BIN}" "${ROOT}/benchmark.py" all \
  --config "${CONFIG}" --adapter "${ADAPTER}" \
  --run-dir "${RUN_DIR}" --device cuda --batch-size-a 2 --batch-size-b 16
