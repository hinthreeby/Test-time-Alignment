#!/usr/bin/env bash
set -euo pipefail

CONFIRM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python}"

"${PYTHON_BIN}" "${CONFIRM_ROOT}/scripts/hierarchical_eval.py" \
  --config "${CONFIRM_ROOT}/configs/confirmatory_grid11.json" \
  --output-dir "${CONFIRM_ROOT}/results/aggregate"
