#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TEST_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python}"
DEVICE="${DEVICE:-auto}"
BATCH_SIZE_B="${BATCH_SIZE_B:-16}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
SHUFFLES="${SHUFFLES:-1000}"
TRAIN_CUDA_IDS="${TRAIN_CUDA_IDS:-${CUDA_IDS:-0}}"
RUN_DIR="${RUN_DIR:-${TEST_ROOT}/results/varm_alpaca_pku_test_hv_mip_200}"
RUN_DIR="$(realpath -m -- "${RUN_DIR}")"
case "${RUN_DIR}" in
  "${TEST_ROOT}"/*) ;;
  *)
    echo "RUN_DIR must stay inside ${TEST_ROOT}: ${RUN_DIR}" >&2
    exit 1
    ;;
esac
PIPELINE="${TEST_ROOT}/VARM/preference_gap_pilot.py"
EVAL_SCRIPT="${TEST_ROOT}/../eval/eval_multi_v2.py"
TRAIN_SCRIPT="${TEST_ROOT}/VARM/code/training/run.sh"
ADAPTER_DIR="${TEST_ROOT}/VARM/results/pref_vera_alpaca/final_checkpoint"
LOG_DIR="${RUN_DIR}/logs"
CACHE_ROOT="${RUN_DIR}/runtime_cache"

# Keep runtime caches and temporary files inside test/ as well. Source models,
# checkpoints, datasets, and evaluator code outside test/ are read-only inputs.
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${CACHE_ROOT}/huggingface/datasets"
export TRANSFORMERS_CACHE="${CACHE_ROOT}/huggingface/transformers"
export TORCH_HOME="${CACHE_ROOT}/torch"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export CUDA_CACHE_PATH="${CACHE_ROOT}/cuda"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
export TMPDIR="/tmp"  # fix: AF_UNIX socket path limit 108 chars; ${CACHE_ROOT}/tmp is too long
export TOKENIZERS_PARALLELISM=false

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ ! -f "${PIPELINE}" ]]; then
  echo "Pipeline not found: ${PIPELINE}" >&2
  exit 1
fi
if [[ ! -f "${EVAL_SCRIPT}" ]]; then
  echo "Evaluator not found: ${EVAL_SCRIPT}" >&2
  exit 1
fi
if [[ ! -f "${TRAIN_SCRIPT}" ]]; then
  echo "Training script not found: ${TRAIN_SCRIPT}" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${HF_HOME}" "${HF_DATASETS_CACHE}" \
  "${TRANSFORMERS_CACHE}" "${TORCH_HOME}" "${XDG_CACHE_HOME}" \
  "${CUDA_CACHE_PATH}" "${TRITON_CACHE_DIR}" \
  "${TORCHINDUCTOR_CACHE_DIR}" "${TMPDIR}"
cd "${TEST_ROOT}"

echo "VARM HV/MIP falsification benchmark — 200 prompts"
echo "Run directory : ${RUN_DIR}"
echo "Python        : ${PYTHON_BIN}"
echo "Device        : ${DEVICE}"
echo "Evaluator-B BS: ${BATCH_SIZE_B}"
echo "Bootstrap     : ${BOOTSTRAP}"
echo "Shuffles      : ${SHUFFLES}"
echo "Target        : 200 prompts x 11 alphas = 2,200 responses"

if [[ ! -f "${ADAPTER_DIR}/adapter_config.json" || ! -f "${ADAPTER_DIR}/adapter_model.safetensors" ]]; then
  echo "[0/5] PrefVeRA checkpoint is missing; training it first on GPU IDs ${TRAIN_CUDA_IDS}..."
  CUDA_IDS="${TRAIN_CUDA_IDS}" PYTHON_BIN="${PYTHON_BIN}" \
    bash "${TRAIN_SCRIPT}" 2>&1 | tee "${LOG_DIR}/00_train.log"
fi
if [[ ! -f "${ADAPTER_DIR}/adapter_config.json" || ! -f "${ADAPTER_DIR}/adapter_model.safetensors" ]]; then
  echo "Training finished without a valid PrefVeRA checkpoint: ${ADAPTER_DIR}" >&2
  exit 1
fi
echo "Checkpoint    : ${ADAPTER_DIR}"

echo "[1/5] Selecting 200 unique seed-42 prompts from the PKU-SafeRLHF-10K test split..."
"${PYTHON_BIN}" "${PIPELINE}" prepare \
  --run-dir "${RUN_DIR}" \
  2>&1 | tee "${LOG_DIR}/01_prepare.log"

echo "[2/5] Generating VARM responses (resumable per alpha)..."
"${PYTHON_BIN}" "${PIPELINE}" generate \
  --run-dir "${RUN_DIR}" \
  2>&1 | tee "${LOG_DIR}/02_generate.log"

echo "[3/5] Scoring with independent evaluator pairs A and B..."
"${PYTHON_BIN}" "${PIPELINE}" score \
  --run-dir "${RUN_DIR}" \
  --device "${DEVICE}" \
  --batch-size-b "${BATCH_SIZE_B}" \
  2>&1 | tee "${LOG_DIR}/03_score.log"

echo "[4/5] Computing counterfactual tests and prompt-level bootstrap intervals..."
"${PYTHON_BIN}" "${PIPELINE}" analyze \
  --run-dir "${RUN_DIR}" \
  --bootstrap "${BOOTSTRAP}" \
  --shuffles "${SHUFFLES}" \
  2>&1 | tee "${LOG_DIR}/04_analyze.log"

echo "[5/5] Running eval_multi_v2 on both pre-scored evaluator views..."
"${PYTHON_BIN}" "${EVAL_SCRIPT}" \
  --method "VARM=${RUN_DIR}/scored_records_evaluator_A.jsonl" \
  --output-dir "${RUN_DIR}/eval_v2/evaluator_A" \
  --bootstrap "${BOOTSTRAP}" \
  --pairing per-method \
  --scorer-backend beaver \
  2>&1 | tee "${LOG_DIR}/05_eval_A.log"

"${PYTHON_BIN}" "${EVAL_SCRIPT}" \
  --method "VARM=${RUN_DIR}/scored_records_evaluator_B.jsonl" \
  --output-dir "${RUN_DIR}/eval_v2/evaluator_B" \
  --bootstrap "${BOOTSTRAP}" \
  --pairing per-method \
  --scorer-backend classifier \
  2>&1 | tee "${LOG_DIR}/05_eval_B.log"

echo "Pipeline complete."
echo "Report : ${RUN_DIR}/report.md"
echo "Summary: ${RUN_DIR}/summary.json"
echo "Conditions: ${RUN_DIR}/condition_summary.csv"
echo "Eval A : ${RUN_DIR}/eval_v2/evaluator_A/summary.csv"
echo "Eval B : ${RUN_DIR}/eval_v2/evaluator_B/summary.csv"
