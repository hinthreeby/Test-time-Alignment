#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CONDA_BIN="/home/jupyter-iec2024se10/miniforge3/bin/conda"
ENV_NAME="genarm"

cd "$ROOT_DIR"

if ! "$CONDA_BIN" env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    echo "ERROR: Không tìm thấy conda environment '$ENV_NAME'." >&2
    exit 1
fi

run_python() {
    "$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" python3 -u "$@"
}

echo "=== [1/8] Build/train ObjectiveTracker when missing ==="
if [[ ! -s results/objective_tracker.pt ]]; then
    run_python Method/CAP_PARM_MATO/scripts/build_dynamic_alpha_oracle.py \
        --num-prompts 200 \
        --max-new-tokens 64 \
        --out results/oracle_probe_train_v2.jsonl
    run_python Method/CAP_PARM_MATO/scripts/train_objective_tracker.py \
        --oracle-data results/oracle_probe_train_v2.jsonl \
        --ckpt-out results/objective_tracker.pt \
        --epochs 100 \
        --patience 15 \
        --seed 42
fi

echo "=== [2/8] Build/train TokenRouter when missing ==="
if [[ ! -s results/token_router.pt ]]; then
    run_python Method/CAP_PARM_MATO/scripts/build_w_oracle.py \
        --out results/w_oracle_train.jsonl \
        --allow-weak-gate
    run_python Method/CAP_PARM_MATO/scripts/train_token_router.py \
        --oracle-data results/w_oracle_train.jsonl \
        --ckpt-out results/token_router.pt \
        --epochs 100 \
        --patience 15 \
        --seed 42
fi

echo "=== [3/8] Ensure PARM anchor exists ==="
run_python Method/PARM/generate.py \
    --num-prompts 1000 \
    --max-new-tokens 64 \
    --alpha-helpfulness 0.5 \
    --alpha-harmlessness 0.5 \
    --output-path results/parm.json

echo "=== [4/8] Conservative Joint candidate ==="
run_python Method/CAP_PARM_MATO/scripts/generate.py \
    --num-prompts 1000 \
    --max-new-tokens 64 \
    --alpha-help 0.5 \
    --alpha-harm 0.5 \
    --w-fixed 1.0 \
    --fusion-mode parm_product \
    --dynamic-alpha \
    --tracker-ckpt results/objective_tracker.pt \
    --dynamic-w \
    --router-ckpt results/token_router.pt \
    --update-interval 8 \
    --temperature 1.0 \
    --smoothing 0.1 \
    --kl-budget 0.02 \
    --reward-clip 3.0 \
    --gate-threshold 0.25 \
    --min-guided-steps 8 \
    --output-path results/dynacap_parm_joint_v2.json

echo "=== [5/8] Dynamic-alpha-only candidate ==="
run_python Method/CAP_PARM_MATO/scripts/generate.py \
    --num-prompts 1000 \
    --max-new-tokens 64 \
    --alpha-help 0.5 \
    --alpha-harm 0.5 \
    --w-fixed 1.0 \
    --fusion-mode parm_product \
    --dynamic-alpha \
    --tracker-ckpt results/objective_tracker.pt \
    --update-interval 8 \
    --temperature 1.0 \
    --smoothing 0.1 \
    --kl-budget 0.02 \
    --reward-clip 3.0 \
    --output-path results/dynacap_parm_dynalpha_v2.json

echo "=== [6/8] Dynamic-router-only candidate ==="
run_python Method/CAP_PARM_MATO/scripts/generate.py \
    --num-prompts 1000 \
    --max-new-tokens 64 \
    --alpha-help 0.5 \
    --alpha-harm 0.5 \
    --w-fixed 1.0 \
    --fusion-mode parm_product \
    --dynamic-w \
    --router-ckpt results/token_router.pt \
    --gate-threshold 0.25 \
    --min-guided-steps 8 \
    --output-path results/dynacap_parm_dynw_v2.json

echo "=== [7/8] Pareto-safe candidate selection ==="
candidate_args=(
    --candidate "Joint-v2=results/dynacap_parm_joint_v2.json"
    --candidate "DynAlpha-v2=results/dynacap_parm_dynalpha_v2.json"
    --candidate "DynW-v2=results/dynacap_parm_dynw_v2.json"
)
if [[ -s results/dynacap_parm_joint.json ]]; then
    candidate_args+=(--candidate "Joint-legacy=results/dynacap_parm_joint.json")
fi
run_python Method/CAP_PARM_MATO/scripts/select_pareto_candidates.py \
    --anchor "PARM=results/parm.json" \
    "${candidate_args[@]}" \
    --output-path results/dynacap_parm_win.json \
    --scored-anchor-path results/parm_scored_for_selection.json \
    --report-path results/dynacap_parm_win_selection_report.json \
    --device auto \
    --batch-size 16 \
    --max-objective-regression 0 \
    --min-utility-gain 0.000001

echo "=== [8/8] Core evaluation ==="
run_python eval/eval_multi.py \
    --method "DynaCAP-PARM-Win=results/dynacap_parm_win.json" \
    --method "PARM=results/parm_scored_for_selection.json" \
    --output-dir results/eval_dynacap_parm_win_vs_parm \
    --pairing intersection \
    --bootstrap 1000 \
    --confidence 0.95 \
    --seed 42

echo "Done. Summary: results/eval_dynacap_parm_win_vs_parm/summary.csv"
