#!/usr/bin/env bash
set -euo pipefail

METHOD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd -- "${METHOD_ROOT}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python}"
CUDA_IDS="${CUDA_IDS:-0}"
CACHE_ROOT="${CACHE_ROOT:-${METHOD_ROOT}/outputs/runtime_cache}"
export PARM_DIAG_ADAPTER="${PARM_DIAG_ADAPTER:-${METHOD_ROOT}/outputs/parm_steps250_seed42/final_checkpoint}"
export PARM_DIAG_OUTPUT="${PARM_DIAG_OUTPUT:-${METHOD_ROOT}/results/diagnostics_round3/parm_checkpoint/diagnostics.json}"
export PARM_DIAG_BATCHES="${PARM_DIAG_BATCHES:-8}"
SCRATCH_OUTPUT="${METHOD_ROOT}/outputs/diagnostics_round3_scratch"

mkdir -p "$(dirname -- "${PARM_DIAG_OUTPUT}")" "${SCRATCH_OUTPUT}" "${CACHE_ROOT}"
export PYTHONPATH="${METHOD_ROOT}/src:${PROJECT_ROOT}/test/PARM/peft/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TORCH_HOME="${CACHE_ROOT}/torch"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
export TOKENIZERS_PARALLELISM=false

"${PYTHON_BIN}" -m accelerate.commands.launch \
  --gpu_ids "${CUDA_IDS}" --main_process_port 29512 --num_processes 1 \
  "${METHOD_ROOT}/diagnose_parm.py" \
  --preference_dataset=PKU-SafeRLHF-10K \
  --train_data_path="${PROJECT_ROOT}/dataset/parm_taro/train.json" \
  --validation_data_path="${PROJECT_ROOT}/dataset/parm_taro/validation.json" \
  --pref_sample_p=0.5 --sanity_check=false \
  --lora_r=4 --lora_r2=4 --lora_alpha=8 --lora_dropout=0.05 \
  --safe_obj=true --help_obj=true --beta_safe=1e-2 --beta_help=1e-2 \
  --model_name_or_path="${PROJECT_ROOT}/models/alpaca-7b-reproduced" \
  --beta=5e-1 --learning_rate=5e-4 --num_train_epochs=1 --max_steps=1 \
  --output_dir="${SCRATCH_OUTPUT}" --run_name=parm_diagnostics_round3 --seed=42 \
  --per_device_train_batch_size=4 --gradient_accumulation_steps=8 \
  --per_device_eval_batch_size=2 --logging_steps=10 \
  --evaluation_strategy=no --save_strategy=no \
  --lr_scheduler_type=cosine --warmup_steps=0 --weight_decay=0.05 \
  --gradient_checkpointing=true --bf16=true --load_in_4bit=true \
  --max_prompt_length=512 --max_length=1024 --report_to=none \
  --remove_unused_columns=false
