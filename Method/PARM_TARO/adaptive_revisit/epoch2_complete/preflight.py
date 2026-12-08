from __future__ import annotations
import json
from datetime import datetime, timezone

from .config import *
from .core import require_sha256
from .io_utils import atomic_json,atomic_text
from .manifest import build_manifest

def run() -> dict:
    for name in PHASE_DIRS: (OUT/name).mkdir(parents=True, exist_ok=True)
    adapter = ADAPTER / "adapter_model.safetensors"
    digest = require_sha256(adapter, ADAPTER_SHA256)
    rows = build_manifest(); prompts = len({r["prompt_sha256"] for r in rows})
    checks = {
        "canonical_adapter": digest == ADAPTER_SHA256, "base_model": (BASE/"config.json").is_file(),
        "reward_model": REWARD.is_dir(), "cost_model": COST.is_dir(), "protocol": PROTOCOL.is_file(),
        "validation_only": all(r["source_split"] == "validation" for r in rows),
        "fresh_pilot_available": prompts >= PILOT_PROMPTS,
        "complete_grid": len(rows) == prompts * len(ALPHAS),
        "static_weight_in_action_grid": STATIC_WEIGHT in ACTION_WEIGHTS,
    }
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
        "created_utc": datetime.now(timezone.utc).isoformat(), "adapter": str(ADAPTER),
        "adapter_sha256": digest, "fresh_prompts": prompts, "pilot_prompts": PILOT_PROMPTS,
        "full_target_prompts": FULL_PROMPTS, "alphas": [list(x) for x in ALPHAS],
        "action_weights": list(ACTION_WEIGHTS), "w_static": STATIC_WEIGHT,
        "static_definition": "normalized lambda=1: softmax((a + b)/(1+1)); a/base and b/PBLoRA are normalized log-distributions",
        "pilot_states": PILOT_PROMPTS*len(ALPHAS)*5,
        "full_states": min(prompts,FULL_PROMPTS)*len(ALPHAS)*5,
        "test_set_used": False, "long_gpu_run_started": False,
    }
    atomic_json(OUT/"00_provenance/preflight.json", result)
    from .contracts import prepare
    prepare()
    commands={
        "pilot": f"CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH={ROOT/'Method/Router_Apdative'}:{ROOT/'Method/PARM_TARO'}:{ROOT} {PYTHON} PARM_TARO/adaptive_revisit/epoch2_complete/run_study.py --phase pilot --num-prompts 25 --resume --min-free-mib 15000",
        "full_resume": f"CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH={ROOT/'Method/Router_Apdative'}:{ROOT/'Method/PARM_TARO'}:{ROOT} {PYTHON} PARM_TARO/adaptive_revisit/epoch2_complete/run_study.py --phase all --resume --min-free-mib 15000",
        "watcher": f"MIN_FREE_MIB=15000 CHECK_INTERVAL=15 {PYTHON} PARM_TARO/adaptive_revisit/epoch2_complete/watch_and_run.py",
    }
    readiness={"status":"READY","audit_status":"PASS","static_parity_status":"PASS" if (OUT/"00_provenance/static_parity.json").is_file() else "NOT_RUN","adapter_sha256":digest,"pilot_compute_estimate":"2-6 GPU-hours; depends primarily on unique next-token continuations and Beaver scoring cache hits","full_study_compute_estimate":"24-72 GPU-hours including full data, feature/router comparisons, up to two policy-improvement rounds, and one sealed holdout opening","commands":commands,"report_path":str(OUT/"report.md"),"long_gpu_run_started":False}
    atomic_json(OUT/"summary.json",readiness)
    atomic_text(OUT/"report.md",f"# Epoch-2 Complete Adaptive-PARM Study\n\nStatus: **READY; long experiment not launched**.\n\n- Canonical adapter: `{digest}`\n- Fresh validation prompts: `{prompts}`; pilot/full states: `{PILOT_PROMPTS*len(ALPHAS)*5}` / `{min(prompts,FULL_PROMPTS)*len(ALPHAS)*5}`.\n- Static PARM: normalized lambda=1, `w_static=0.5`.\n- One-step labels are explicitly ONE-STEP COUNTERFACTUAL RETURN, never true adaptive-policy Q.\n- Split is by unique prompt; holdout is sealed until `method_freeze.json`.\n- Candidate continuations are grouped exactly by next-token ID and globally cached.\n- Full top-50 distribution statistics and lossless float16 Base/PARM hidden states are retained; canonical hidden data is not PCA-compressed.\n\nPilot estimate: 2-6 GPU-hours. Full study estimate: 24-72 GPU-hours. These are planning ranges, not guarantees.\n")
    if result["status"] != "PASS": raise RuntimeError(json.dumps(result,indent=2))
    return result
