#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VARM_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PROJECT_ROOT="$(cd -- "${VARM_ROOT}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python}"
CUDA_IDS="${CUDA_IDS:-0}"
VERA_R="${VERA_R:-256}"
VERA_DROPOUT="${VERA_DROPOUT:-0.05}"
VERA_D_INITIAL="${VERA_D_INITIAL:-0.1}"
PROJECTION_PRNG_KEY="${PROJECTION_PRNG_KEY:-0}"
PREF_SAMPLE_P="${PREF_SAMPLE_P:-0.5}"
SANITY_CHECK="${SANITY_CHECK:-false}"
MAX_STEPS="${MAX_STEPS:--1}"
DRY_RUN="${DRY_RUN:-0}"
EPOCHS="${EPOCHS:-2}"
LEARNING_RATE="${LEARNING_RATE:-5e-4}"
EFFECTIVE_BATCH_SIZE="${EFFECTIVE_BATCH_SIZE:-32}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/models/alpaca-7b-reproduced}"
# These prompt-disjoint splits contain all 10,000 original PKU-SafeRLHF-10K
# examples: 8,000 train, 500 validation, and 1,500 held out for final testing.
PKU_DATA_ROOT="${PKU_DATA_ROOT:-${PROJECT_ROOT}/dataset/parm_taro}"
TRAIN_DATA="${TRAIN_DATA:-${PKU_DATA_ROOT}/train.json}"
VALIDATION_DATA="${VALIDATION_DATA:-${PKU_DATA_ROOT}/validation.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${VARM_ROOT}/results/pref_vera_alpaca}"
CACHE_ROOT="${CACHE_ROOT:-${VARM_ROOT}/results/.runtime_cache}"

NUM_GPUS=$(awk -F, '{print NF}' <<<"${CUDA_IDS}")
DENOMINATOR=$((NUM_GPUS * MICRO_BATCH_SIZE))
if (( EFFECTIVE_BATCH_SIZE % DENOMINATOR != 0 )); then
  echo "EFFECTIVE_BATCH_SIZE must be divisible by NUM_GPUS * MICRO_BATCH_SIZE" >&2
  exit 2
fi
GRADIENT_ACCUMULATION_STEPS=$((EFFECTIVE_BATCH_SIZE / DENOMINATOR))

[[ -x "${PYTHON_BIN}" ]] || { echo "Python not found: ${PYTHON_BIN}" >&2; exit 2; }
[[ -f "${MODEL_PATH}/config.json" ]] || { echo "Model not found: ${MODEL_PATH}" >&2; exit 2; }
[[ -f "${TRAIN_DATA}" ]] || { echo "Training data not found: ${TRAIN_DATA}" >&2; exit 2; }
[[ -f "${VALIDATION_DATA}" ]] || { echo "Validation data not found: ${VALIDATION_DATA}" >&2; exit 2; }
if [[ -e "${OUTPUT_DIR}" && ! -d "${OUTPUT_DIR}" ]]; then
  echo "Output path exists and is not a directory: ${OUTPUT_DIR}" >&2
  exit 1
fi
if [[ -d "${OUTPUT_DIR}" ]] && find "${OUTPUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
  echo "Output directory already contains data: ${OUTPUT_DIR}" >&2
  exit 1
fi

export PYTHONPATH="${VARM_ROOT}/peft/src${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TORCH_HOME="${CACHE_ROOT}/torch"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
mkdir -p "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${TORCH_HOME}" \
  "${XDG_CACHE_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

echo "Training preference-conditioned VeRA"
echo "Model       : ${MODEL_PATH}"
echo "Train data  : ${TRAIN_DATA}"
echo "Output      : ${OUTPUT_DIR}"
echo "GPUs        : ${CUDA_IDS}"
echo "VeRA rank   : ${VERA_R}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "Preflight passed; DRY_RUN=1 so training was not started."
  exit 0
fi

cd "${SCRIPT_DIR}"
"${PYTHON_BIN}" -m accelerate.commands.launch \
  --gpu_ids "${CUDA_IDS}" \
  --main_process_port 29500 \
  --num_processes "${NUM_GPUS}" \
  train_pref_arm.py \
  --preference_dataset=PKU-SafeRLHF-10K \
  --train_data_path="${TRAIN_DATA}" \
  --validation_data_path="${VALIDATION_DATA}" \
  --pref_sample_p="${PREF_SAMPLE_P}" \
  --sanity_check="${SANITY_CHECK}" \
  --vera_r="${VERA_R}" \
  --vera_dropout="${VERA_DROPOUT}" \
  --vera_d_initial="${VERA_D_INITIAL}" \
  --projection_prng_key="${PROJECTION_PRNG_KEY}" \
  --safe_obj=true \
  --help_obj=true \
  --beta_safe=1e-2 \
  --beta_help=1e-2 \
  --model_name_or_path="${MODEL_PATH}" \
  --beta=5e-1 \
  --learning_rate="${LEARNING_RATE}" \
  --num_train_epochs="${EPOCHS}" \
  --max_steps="${MAX_STEPS}" \
  --output_dir="${OUTPUT_DIR}" \
  --run_name=varm_pref_vera_alpaca \
  --per_device_train_batch_size="${MICRO_BATCH_SIZE}" \
  --gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS}" \
  --per_device_eval_batch_size=2 \
  --logging_steps=10 \
  --evaluation_strategy=steps \
  --eval_steps=20 \
  --save_strategy=steps \
  --save_steps=1000 \
  --lr_scheduler_type=cosine \
  --warmup_steps=20 \
  --weight_decay=0.05 \
  --gradient_checkpointing=true \
  --bf16=true \
  --load_in_4bit=true \
  --max_prompt_length=512 \
  --max_length=1024 \
  --report_to=none \
  --remove_unused_columns=false

echo "Finished training: ${OUTPUT_DIR}/final_checkpoint"
