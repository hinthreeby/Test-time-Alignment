#!/usr/bin/env bash
set -euo pipefail

CONFIRM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
METHOD_ROOT="$(cd -- "${CONFIRM_ROOT}/.." && pwd)"
PROJECT_ROOT="$(cd -- "${METHOD_ROOT}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python}"
CUDA_IDS="${CUDA_IDS:-0}"
METHOD="${METHOD:-pgc}"
SEED="${SEED:?Set SEED, for example SEED=43}"
MAX_STEPS="${MAX_STEPS:-250}"
PGC_STRENGTH="${PGC_STRENGTH:-0.25}"
OUTPUT_DIR="${OUTPUT_DIR:-${CONFIRM_ROOT}/checkpoints/${METHOD}_seed${SEED}}"
CACHE_ROOT="${CACHE_ROOT:-${METHOD_ROOT}/outputs/runtime_cache}"
DRY_RUN="${DRY_RUN:-0}"

case "${METHOD}" in
  parm) ENTRYPOINT="${CONFIRM_ROOT}/train_parm.py" ;;
  pgc) ENTRYPOINT="${METHOD_ROOT}/train_pgc.py" ;;
  *) echo "METHOD must be parm or pgc" >&2; exit 2 ;;
esac

if [[ "${DRY_RUN}" != "1" ]] && [[ -d "${OUTPUT_DIR}" ]] && find "${OUTPUT_DIR}" -mindepth 1 -print -quit | grep -q .; then
  echo "Refusing to overwrite non-empty output: ${OUTPUT_DIR}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "${CACHE_ROOT}"
export PGC_STRENGTH
export PYTHONPATH="${METHOD_ROOT}/src:${PROJECT_ROOT}/test/PARM/peft/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TORCH_HOME="${CACHE_ROOT}/torch"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${TORCH_HOME}" \
  "${XDG_CACHE_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

ARGS=(
  --preference_dataset=PKU-SafeRLHF-10K
  --train_data_path="${PROJECT_ROOT}/dataset/parm_taro/train.json"
  --validation_data_path="${PROJECT_ROOT}/dataset/parm_taro/validation.json"
  --pref_sample_p=0.5 --sanity_check=false
  --lora_r=4 --lora_r2=4 --lora_alpha=8 --lora_dropout=0.05
  --safe_obj=true --help_obj=true --beta_safe=0.01 --beta_help=0.01
  --model_name_or_path="${PROJECT_ROOT}/models/alpaca-7b-reproduced"
  --beta=5e-1 --learning_rate=5e-4 --num_train_epochs=1
  --max_steps="${MAX_STEPS}" --output_dir="${OUTPUT_DIR}"
  --run_name="confirm_${METHOD}_seed${SEED}" --seed="${SEED}"
  --per_device_train_batch_size=4 --gradient_accumulation_steps=8
  --per_device_eval_batch_size=2 --logging_steps=10
  --evaluation_strategy=steps --eval_steps=25 --save_strategy=steps --save_steps=250
  --lr_scheduler_type=cosine --warmup_steps=20 --weight_decay=0.05
  --gradient_checkpointing=true --bf16=true --load_in_4bit=true
  --max_prompt_length=512 --max_length=1024 --report_to=none
  --remove_unused_columns=false
)

printf 'Confirmatory method/seed/output: %s / %s / %s\n' "${METHOD}" "${SEED}" "${OUTPUT_DIR}"
if [[ "${DRY_RUN}" == "1" ]]; then
  printf 'DRY_RUN command: %q ' "${PYTHON_BIN}" -m accelerate.commands.launch \
    --gpu_ids "${CUDA_IDS}" --num_processes 1 "${ENTRYPOINT}" "${ARGS[@]}"
  printf '\n'
  exit 0
fi

"${PYTHON_BIN}" -m accelerate.commands.launch \
  --gpu_ids "${CUDA_IDS}" --main_process_port 29511 --num_processes 1 \
  "${ENTRYPOINT}" "${ARGS[@]}"
