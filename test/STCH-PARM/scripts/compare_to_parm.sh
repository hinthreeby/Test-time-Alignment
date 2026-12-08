#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd -- "${ROOT}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10}"
SEED="${SEED:-42}"
PARM_RUN="${PARM_RUN:?Set PARM_RUN to the matched PARM evaluation directory}"
CANDIDATE_RUN="${CANDIDATE_RUN:-${ROOT}/results/dev10_grid11_seed${SEED}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${CANDIDATE_RUN}/paired_vs_parm}"
for evaluator in A B; do
  "${PYTHON_BIN}" "${PROJECT_ROOT}/test/PGC-PARM/compare_paired.py" \
    --baseline "${PARM_RUN}/scored_records_evaluator_${evaluator}.jsonl" \
    --candidate "${CANDIDATE_RUN}/scored_records_evaluator_${evaluator}.jsonl" \
    --output-dir "${OUTPUT_ROOT}/evaluator_${evaluator}" --bootstrap 5000 --seed 20261004
done

