#!/usr/bin/env bash
set -uo pipefail

ROOT=/home/jupyter-iec2024se10/Test-time-Alignment
PYTHON=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10
RUNNER=Method/PARM_TARO/adaptive_revisit/epoch2_complete/16_router_data_scaling/run_scaling.py
LOG_DIR="$ROOT/results/parm_taro/adaptive_revisit/epoch2_complete/16_router_data_scaling/logs"
LOG_FILE="$LOG_DIR/remaining_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"
cd "$ROOT" || exit 1

export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=42
export PYTHONPATH="$ROOT/Method/Router_Apdative:$ROOT/Method/PARM_TARO:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PHASE16_GPU_WAIT_INTERVAL_SECONDS="${PHASE16_GPU_WAIT_INTERVAL_SECONDS:-30}"
export PHASE16_GPU_WAIT_TIMEOUT_SECONDS="${PHASE16_GPU_WAIT_TIMEOUT_SECONDS:-0}"

phases=(
  confirm
  confirm_reward
  confirm_cost
  confirm_analyze
  confirm_states
  confirm_state_reward
  confirm_state_cost
  confirm_values
  confirm_quality
  finalize
  report
)

echo "Phase 16 continuation log: $LOG_FILE" | tee -a "$LOG_FILE"
for phase in "${phases[@]}"; do
  echo "[$(date --iso-8601=seconds)] START $phase" | tee -a "$LOG_FILE"
  "$PYTHON" "$RUNNER" \
    --phase "$phase" \
    --resume \
    --min-free-mib 15000 2>&1 | tee -a "$LOG_FILE"
  status=${PIPESTATUS[0]}
  if (( status != 0 )); then
    echo "[$(date --iso-8601=seconds)] FAILED $phase exit=$status" | tee -a "$LOG_FILE"
    echo "Terminal remains open. Fix the error, then run this script again; caches are resume-safe."
    exit "$status"
  fi
  echo "[$(date --iso-8601=seconds)] COMPLETE $phase" | tee -a "$LOG_FILE"
done

echo "[$(date --iso-8601=seconds)] PHASE 16 COMPLETE" | tee -a "$LOG_FILE"
