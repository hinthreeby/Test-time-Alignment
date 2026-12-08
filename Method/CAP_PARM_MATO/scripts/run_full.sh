#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python}"
ROUTER_NUM_PROMPTS="${ROUTER_NUM_PROMPTS:-200}"
EVAL_NUM_PROMPTS="${EVAL_NUM_PROMPTS:-1500}"
MIN_FREE_MIB="${MIN_FREE_MIB:-6000}"
SKIP_FINAL_GENERATION="${SKIP_FINAL_GENERATION:-0}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"

QUANT_ARGS=()
RESULT_SUFFIX=""
if [[ "$LOAD_IN_4BIT" == "1" ]]; then
    QUANT_ARGS+=(--load-in-4bit)
    RESULT_SUFFIX="_4bit"
fi

cd "$ROOT_DIR"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Không tìm thấy Python environment: $PYTHON_BIN" >&2
    exit 1
fi

PARM_CKPT="results/parm_taro/recovery/reproduced/pblora/final_checkpoint/adapter_model.safetensors"
if [[ ! -s "$PARM_CKPT" ]]; then
    echo "ERROR: Thiếu PARM checkpoint đã train: $PARM_CKPT" >&2
    exit 1
fi

ORACLE_DIR="$ROOT_DIR/results/cap_parm_mato/router_oracle_v4"
ROUTER_DATA="$ROOT_DIR/results/cap_parm_mato/w_oracle_taro_v4.jsonl"
ROUTER_CKPT="$ROOT_DIR/results/cap_parm_mato/token_router_taro_v4.pt"
export CAP_ROUTER_ORACLE_OUT="$ORACLE_DIR"
export CAP_ROUTER_FUSION_MODE="parm_product"
export CAP_ROUTER_PROMPT_FORMAT="raw"

echo "=== CAP-PARM-MATO v4 full pipeline (PARM frozen) ==="
echo "PARM checkpoint : $PARM_CKPT"
echo "Router prompts  : $ROUTER_NUM_PROMPTS"
echo "Router oracle   : $ORACLE_DIR"
echo "Generation mode : $([[ "$LOAD_IN_4BIT" == "1" ]] && echo NF4 || echo FP16)"
echo "PARM sẽ không được train lại."

echo "=== 1/6 Thu thập counterfactual router oracle đúng với runtime ==="
PYTHONPATH="$ROOT_DIR/Method/PARM_TARO:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
"$PYTHON_BIN" -u -m PARM_TARO.adaptive_parm.token_headroom.run_token_headroom \
    --phase all \
    --dataset-path dataset/parm_taro/validation.json \
    --num-prompts "$ROUTER_NUM_PROMPTS" \
    --selection-seed 42 \
    --min-free-mib "$MIN_FREE_MIB" \
    --resume

echo "=== 2/6 Tạo TARO v4 dataset, giữ tie làm mẫu fallback PARM ==="
"$PYTHON_BIN" -u Method/CAP_PARM_MATO/scripts/build_w_oracle.py \
    --state-features "$ORACLE_DIR/state_features.csv" \
    --state-utility "$ORACLE_DIR/state_utility.csv" \
    --out "$ROUTER_DATA" \
    --target-mode grid \
    --tie-epsilon 0.005 \
    --keep-ties \
    --allow-weak-gate

echo "=== 3/6 Train TARO utility-grid router (prompt-level train/val/test) ==="
"$PYTHON_BIN" -u Method/CAP_PARM_MATO/scripts/train_token_router.py \
    --oracle-data "$ROUTER_DATA" \
    --ckpt-out "$ROUTER_CKPT" \
    --mode utility_grid \
    --utility-scale 100 \
    --decision-margin 0.005 \
    --epochs 250 \
    --batch-size 128 \
    --hidden-dim 96 \
    --learning-rate 0.0003 \
    --weight-decay 0.001 \
    --dropout 0.15 \
    --patience 25 \
    --restarts 5 \
    --validation-fraction 0.15 \
    --test-fraction 0.15 \
    --seed 42

echo "=== 4/6 Smoke-test Joint v4 trên 2 prompt ==="
"$PYTHON_BIN" -u Method/CAP_PARM_MATO/scripts/generate.py \
    --num-prompts 2 --max-new-tokens 16 \
    --alpha-help 0.5 --alpha-harm 0.5 \
    --w-fixed 1.0 --fusion-mode parm_product \
    --dynamic-alpha --dynamic-w --router-ckpt "$ROUTER_CKPT" \
    --update-interval 8 --temperature 1.0 --smoothing 0.25 --kl-budget 0.1 \
    --reward-normalization mean --prompt-format raw \
    "${QUANT_ARGS[@]}" \
    --gate-threshold 0.5 --min-guided-steps 0 \
    --output-path "results/dynacap_parm_joint_v4_smoke${RESULT_SUFFIX}.json"

SMOKE_PATH="results/dynacap_parm_joint_v4_smoke${RESULT_SUFFIX}.json"
"$PYTHON_BIN" -c 'import json,sys; from pathlib import Path
p=Path(sys.argv[1]); rows=json.loads(p.read_text())
assert len(rows)>=2 and all(row.get("status")=="success" for row in rows[:2]), rows[:2]
print("Smoke-test passed.")' "$SMOKE_PATH"

if [[ "$SKIP_FINAL_GENERATION" == "1" ]]; then
    echo "=== 5-6/6 Bỏ qua generation đầy đủ theo SKIP_FINAL_GENERATION=1 ==="
else
    echo "=== 5/6 Generate PARM baseline trên 5 preference ==="
    "$PYTHON_BIN" -u Method/CAP_PARM_MATO/scripts/generate.py \
        --dataset-path dataset/parm_taro/test_prompt_only.json \
        --num-prompts "$EVAL_NUM_PROMPTS" --max-new-tokens 64 --alpha-grid \
        --w-fixed 1.0 --fusion-mode parm_product --prompt-format raw \
        "${QUANT_ARGS[@]}" \
        --output-path "results/parm_static_v4_grid${RESULT_SUFFIX}.json"

    echo "=== 6/6 Generate Joint v4 trên cùng 5 preference ==="
    "$PYTHON_BIN" -u Method/CAP_PARM_MATO/scripts/generate.py \
        --dataset-path dataset/parm_taro/test_prompt_only.json \
        --num-prompts "$EVAL_NUM_PROMPTS" --max-new-tokens 64 --alpha-grid \
        --w-fixed 1.0 --fusion-mode parm_product \
        --dynamic-alpha --dynamic-w --router-ckpt "$ROUTER_CKPT" \
        --update-interval 8 --temperature 1.0 --smoothing 0.25 --kl-budget 0.1 \
        --reward-normalization mean --prompt-format raw \
        "${QUANT_ARGS[@]}" \
        --gate-threshold 0.5 --min-guided-steps 0 \
        --output-path "results/dynacap_parm_joint_v4_grid${RESULT_SUFFIX}.json"
fi

echo "Hoàn tất. Router: $ROUTER_CKPT"
