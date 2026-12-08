#!/usr/bin/env bash
set -euo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SEEDS=(43 44 45 46 47)

for seed in "${SEEDS[@]}"; do
  for method in parm pgc; do
    METHOD="${method}" SEED="${seed}" "${SCRIPT_ROOT}/train_one.sh"
  done
done
