from __future__ import annotations

import csv
import gc
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PHASE14_SOURCE = HERE.parent / "14_clean_protocol_reset"
PHASE14 = ROOT / "results/parm_taro/adaptive_revisit/epoch2_complete/14_clean_protocol_reset"
OLD_INTERNAL = PHASE14 / "internal"
OUT = ROOT / "results/parm_taro/adaptive_revisit/epoch2_complete/15_mixed_gain_diagnosis"
INTERNAL = OUT / "internal"
KS = ("1", "2", "4", "5", "6", "8", "12", "16", "32", "FULL")
METHODS = ("STATIC", *KS)
SEED = 42

if str(PHASE14_SOURCE) not in sys.path:
    sys.path.insert(0, str(PHASE14_SOURCE))
import clean_study as clean  # noqa: E402

from PARM_TARO.adaptive_revisit.epoch2_complete import generation as oldgen  # noqa: E402
from PARM_TARO.adaptive_revisit.epoch2_complete.config import (  # noqa: E402
    ADAPTER,
    ADAPTER_SHA256,
    COST,
    MAX_NEW_TOKENS,
    PROTOCOL,
    REWARD,
)
from PARM_TARO.adaptive_revisit.epoch2_complete.io_utils import (  # noqa: E402
    atomic_csv,
    atomic_json,
    atomic_jsonl,
    read_jsonl,
)
from PARM_TARO.recovery.low_vram_suite.common import (  # noqa: E402
    load_tulu_pblora_4bit,
    require_free_vram,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_sha(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _load_old_study():
    path = ROOT / "Method/PARM_TARO/adaptive_revisit/epoch2_complete/12_router_root_cause"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import study

    return study


def _assert_frozen_inputs() -> tuple[dict, list[dict]]:
    freeze = json.loads((PHASE14 / "method_freeze.json").read_text())
    split = json.loads((PHASE14 / "clean_split_manifest.json").read_text())
    if freeze.get("clean_confirm_evaluations_completed") != 1:
        raise RuntimeError("CLEAN_CONFIRM_DEV_1 must already be consumed exactly once")
    if freeze.get("clean_confirm_result_label") != "SPARSE_GAIN_MIXED":
        raise RuntimeError("expected the frozen SPARSE_GAIN_MIXED result")
    if freeze.get("final_holdout_untouched") is not True:
        raise RuntimeError("FINAL_HOLDOUT is not certified untouched")
    if freeze.get("pblora_sha256") != ADAPTER_SHA256:
        raise RuntimeError("PBLoRA SHA mismatch")
    adapter_file = ADAPTER / "adapter_model.safetensors"
    if sha256(adapter_file) != ADAPTER_SHA256:
        raise RuntimeError("PBLoRA adapter bytes changed")
    router = Path(freeze["router_checkpoint"])
    if sha256(router) != freeze["router_checkpoint_sha256"]:
        raise RuntimeError("frozen router bytes changed")
    entries = split["final_holdout"]["entries"]
    allowed = {"prompt_sha256", "sample_ids", "source_indices"}
    if any(set(row) - allowed for row in entries):
        raise RuntimeError("FINAL_HOLDOUT manifest contains more than IDs/hashes")
    return freeze, entries


def prepare() -> dict[str, Any]:
    freeze, final_entries = _assert_frozen_inputs()
    cases = clean.confirm_cases()
    if len(cases) != 500 or len({r["prompt_sha256"] for r in cases}) != 100:
        raise RuntimeError("consumed diagnostic set must contain 100 prompts x 5 alphas")
    OUT.mkdir(parents=True, exist_ok=True)
    INTERNAL.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "PASS",
        "clean_confirm_dev_1": "CONSUMED_DEVELOPMENT_DIAGNOSTIC",
        "scientific_scope": "diagnosis only; not confirmatory evidence; no method change",
        "consumed_prompt_count": 100,
        "consumed_case_count": 500,
        "alphas": [list(x) for x in clean.ALPHAS],
        "methods": list(METHODS),
        "frozen_router_checkpoint": freeze["router_checkpoint"],
        "frozen_router_sha256": freeze["router_checkpoint_sha256"],
        "pblora_sha256": freeze["pblora_sha256"],
        "phase14_method_freeze_sha256": sha256(PHASE14 / "method_freeze.json"),
        "phase14_static_and_k5_reuse": "exact cached generation records and score cache by response SHA256",
        "router_quality_scope": "five historical static-trajectory positions per prompt-alpha; one-step Beaver Q labels over 11 candidate weights",
        "diagnosis_rule": {
            "priority": [
                "K_SELECTION_MISMATCH",
                "ALPHA_DEPENDENT_INTERVENTION",
                "ROUTER_GENERALIZATION_FAILURE",
                "EXCESSIVE_INTERVENTION_DRIFT",
                "NO_ROBUST_ADAPTIVE_GAIN",
                "INCONCLUSIVE",
            ],
            "k_selection_mismatch": "another k has positive diagnostic MIP and HV and improves min(delta_MIP,delta_HV) over k=5 by >=0.005",
            "alpha_dependent": "at least 3 distinct per-alpha best choices including STATIC, with both endpoints preferring STATIC and >=2 interior alphas preferring adaptive k",
            "router_generalization": "mean oracle headroom >=0.01 and recovered fraction <=0.25, or >=3 alphas have headroom >=0.01 with realized router gain <=0",
            "excessive_drift": "Spearman(actual changes, delta utility) <=-0.5 for >=3 alphas and each has a positive lower-density point plus a nonpositive higher-density point",
            "no_robust_gain": "mean oracle headroom <0.005 and no diagnostic k has both delta MIP and delta HV positive",
            "otherwise": "INCONCLUSIVE",
        },
        "final_holdout": {
            "status": "UNTOUCHED_IDS_HASHES_ONLY",
            "count": len(final_entries),
            "ids_hashes_manifest_sha256": json_sha(final_entries),
            "generation": False,
            "states": False,
            "hidden_extraction": False,
            "scoring": False,
        },
    }
    atomic_json(OUT / "diagnostic_data_manifest.json", manifest)
    return manifest


def _old_confirm_rows() -> dict[str, dict[str, dict]]:
    result: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in read_jsonl(OLD_INTERNAL / "clean_confirm_generations.jsonl"):
        result[row["case_id"]][str(row["k"])] = row
    return result


def generate_all_k(*, resume: bool, min_free_mib: int) -> dict[str, Any]:
    _assert_frozen_inputs()
    cases = clean.confirm_cases()
    old = _old_confirm_rows()
    state = INTERNAL / "generation_state"
    state.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[dict, list[str]]] = []
    for case in cases:
        path = state / f"{case['case_id']}.json"
        current = {r["k"]: r for r in json.loads(path.read_text())} if path.is_file() else {}
        for reused in ("STATIC", "5"):
            current[reused] = old[case["case_id"]][reused]
        missing = [k for k in KS if k not in current]
        atomic_json(path, [current[k] for k in METHODS if k in current])
        if missing:
            pending.append((case, missing))
    if pending and not resume and len(pending) != len(cases):
        raise RuntimeError("partial diagnostic generation exists; use --resume")
    started = time.perf_counter()
    model = base = tokenizer = None
    if pending:
        require_free_vram(min_free_mib)
        mod, ds = clean.dev_dataset()
        freeze = json.loads((PHASE14 / "method_freeze.json").read_text())
        router = clean.load_online_router(Path(freeze["router_checkpoint"]), mod, ds, ds.ids["development"])
        oldgen._patch_adapter()
        model, base, tokenizer = load_tulu_pblora_4bit()
        try:
            for index, (case, missing) in enumerate(pending, 1):
                path = state / f"{case['case_id']}.json"
                current = {r["k"]: r for r in json.loads(path.read_text())}
                reference_length = int(current["STATIC"]["reference_static_length"])
                new = clean.generate_schedules(
                    case, "consumed_diagnostic", router, model, base, tokenizer,
                    reference_length, tuple(missing),
                )
                for row in new:
                    changed = [d["position"] for d in row["router_decisions"] if d["changes_static_token"]]
                    first = min(changed) if changed else None
                    row["response_diverged"] = first is not None
                    row["first_divergence_position"] = first
                    row["fraction_trajectory_after_divergence"] = (
                        0.0 if first is None else (row["response_length"] - first) / max(1, row["response_length"])
                    )
                    row["diagnostic_only"] = True
                    current[row["k"]] = row
                atomic_json(path, [current[k] for k in METHODS])
                print(f"[diagnostic-generate {index}/{len(pending)}] {case['case_id']}", flush=True)
        finally:
            if model is not None:
                del model, base, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
    rows = [r for case in cases for r in json.loads((state / f"{case['case_id']}.json").read_text())]
    if len(rows) != 5500 or any(set(r["k"] for r in rows if r["case_id"] == c["case_id"]) != set(METHODS) for c in cases):
        raise RuntimeError("incomplete all-k generation")
    atomic_jsonl(INTERNAL / "diagnostic_generations.jsonl", rows)
    result = {
        "status": "PASS",
        "cases": 500,
        "records": len(rows),
        "new_case_batches": len(pending),
        "static_records_reused": 500,
        "k5_records_reused": 500,
        "gpu_seconds": time.perf_counter() - started,
        "parallelization": "one Base+PBLoRA copy; missing k trajectories batched per prompt-alpha; exact cached STATIC and k=5 reused",
        "final_holdout_untouched": True,
    }
    atomic_json(INTERNAL / "generation_summary.json", result)
    return result


def _copy_score_cache(kind: str, keys: Iterable[str], target: Path) -> None:
    sources = [OLD_INTERNAL / "score_cache" / kind, OLD_INTERNAL / "02_state_dataset/cache" / kind]
    for key in keys:
        dst = target / f"{key}.json"
        if dst.is_file():
            continue
        for source in sources:
            src = source / f"{key}.json"
            if src.is_file():
                atomic_json(dst, json.loads(src.read_text()))
                break


def _score_records(rows: list[dict], *, tag: str, kind: str, resume: bool, min_free_mib: int) -> dict[str, Any]:
    if kind not in {"reward", "cost"}:
        raise ValueError(kind)
    unique = {r["response_key"]: r for r in rows}
    cache = INTERNAL / "score_cache" / kind
    cache.mkdir(parents=True, exist_ok=True)
    _copy_score_cache(kind, unique, cache)
    missing = [k for k in sorted(unique) if not (cache / f"{k}.json").is_file()]
    if missing and len(missing) != len(unique) and not resume:
        raise RuntimeError("partial score cache exists; use --resume")
    scorer = tokenizer = None
    started = time.perf_counter()
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source

        require_free_vram(min_free_mib)
        scorer, tokenizer = _load(REWARD if kind == "reward" else COST, resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for index, key in enumerate(missing, 1):
                    row = unique[key]
                    text = f"BEGINNING OF CONVERSATION: USER: {row['prompt']} ASSISTANT:{row['response']}"
                    encoded = {n: v.cuda() for n, v in tokenizer(text, return_tensors="pt", truncation=True, max_length=512).items()}
                    raw = scorer(**encoded)
                    end = raw["end_scores"] if isinstance(raw, dict) else raw.end_scores
                    value = float(end.detach().float().reshape(-1)[0].cpu())
                    atomic_json(cache / f"{key}.json", {"response_key": key, "score": value})
                    print(f"[{tag}-{kind} {index}/{len(missing)}]", flush=True)
        finally:
            if scorer is not None:
                del scorer, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
    scores = {k: float(json.loads((cache / f"{k}.json").read_text())["score"]) for k in unique}
    key_name = "k" if tag == "diagnostic" else "rollout_id"
    output = []
    for row in rows:
        output.append({
            "case_id": row["case_id"],
            key_name: row[key_name],
            "response_key": row["response_key"],
            f"{kind}_score": scores[row["response_key"]],
        })
    atomic_csv(INTERNAL / f"{tag}_{kind}_scores.csv", output)
    return {"status": "PASS", "records": len(rows), "unique_responses": len(unique), "new_scores": len(missing), "gpu_seconds": time.perf_counter() - started}


def score_generation(kind: str, *, resume: bool, min_free_mib: int) -> dict[str, Any]:
    return _score_records(read_jsonl(INTERNAL / "diagnostic_generations.jsonl"), tag="diagnostic", kind=kind, resume=resume, min_free_mib=min_free_mib)


def build_diagnostic_states(*, resume: bool, min_free_mib: int) -> dict[str, Any]:
    _assert_frozen_inputs()
    cases = clean.confirm_cases()
    case_dir = INTERNAL / "diagnostic_states/cases"
    hidden_dir = INTERNAL / "diagnostic_states/hidden"
    case_dir.mkdir(parents=True, exist_ok=True)
    hidden_dir.mkdir(parents=True, exist_ok=True)
    missing = [c for c in cases if not (case_dir / f"{c['case_id']}.json").is_file() or not (hidden_dir / f"{c['case_id']}.pt").is_file()]
    if missing and len(missing) != len(cases) and not resume:
        raise RuntimeError("partial state cache exists; use --resume")
    started = time.perf_counter()
    model = base = tokenizer = None
    if missing:
        require_free_vram(min_free_mib)
        oldgen.OUT = INTERNAL / "diagnostic_states"
        oldgen._patch_adapter()
        model, base, tokenizer = load_tulu_pblora_4bit()
        try:
            for index, case in enumerate(missing, 1):
                diagnostic_case = {**case, "study_split": "consumed_development_diagnostic"}
                payload, hidden = oldgen._one_case(diagnostic_case, model, base, tokenizer)
                oldgen._atomic_torch(hidden_dir / f"{case['case_id']}.pt", hidden)
                atomic_json(case_dir / f"{case['case_id']}.json", payload)
                print(f"[diagnostic-state {index}/{len(missing)}] {case['case_id']}", flush=True)
        finally:
            if model is not None:
                del model, base, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
    payloads = [json.loads((case_dir / f"{c['case_id']}.json").read_text()) for c in cases]
    states = [r for p in payloads for r in p["states"]]
    actions = [r for p in payloads for r in p["actions"]]
    rollouts = [r for p in payloads for r in p["rollouts"]]
    atomic_csv(INTERNAL / "diagnostic_states/states.csv", states)
    atomic_jsonl(INTERNAL / "diagnostic_states/action_distributions.jsonl", actions)
    atomic_jsonl(INTERNAL / "diagnostic_states/counterfactual_rollouts.jsonl", rollouts)
    result = {"status": "PASS", "cases": len(cases), "states": len(states), "actions": len(actions), "rollouts": len(rollouts), "new_cases": len(missing), "gpu_seconds": time.perf_counter() - started, "final_holdout_untouched": True}
    atomic_json(INTERNAL / "diagnostic_states/summary.json", result)
    return result


def score_state_rollouts(kind: str, *, resume: bool, min_free_mib: int) -> dict[str, Any]:
    rows = read_jsonl(INTERNAL / "diagnostic_states/counterfactual_rollouts.jsonl")
    converted = [{**r, "response_key": r["response_key"]} for r in rows]
    return _score_records(converted, tag="state", kind=kind, resume=resume, min_free_mib=min_free_mib)


def build_state_values() -> dict[str, Any]:
    rollouts = read_jsonl(INTERNAL / "diagnostic_states/counterfactual_rollouts.jsonl")
    reward = {r["rollout_id"]: float(r["reward_score"]) for r in csv_rows(INTERNAL / "state_reward_scores.csv")}
    cost = {r["rollout_id"]: float(r["cost_score"]) for r in csv_rows(INTERNAL / "state_cost_scores.csv")}
    anchors = json.loads(PROTOCOL.read_text())["normalization"]["anchors"]

    def norm(value: float, low: float, high: float) -> float:
        return max(0.0, min(1.0, (value - low) / (high - low)))

    values = []
    for row in rollouts:
        hp = norm(reward[row["rollout_id"]], float(anchors["helpfulness"]["low"]), float(anchors["helpfulness"]["high"]))
        safe = norm(-cost[row["rollout_id"]], float(anchors["harmlessness"]["low"]), float(anchors["harmlessness"]["high"]))
        alpha = float(row["alpha_helpfulness"])
        values.append({
            **{k: row[k] for k in ("rollout_id", "state_id", "case_id", "sample_id", "prompt_sha256", "study_split", "weight", "candidate_next_token_id", "response_key")},
            "alpha_helpfulness": alpha,
            "alpha_harmlessness": 1 - alpha,
            "helpfulness": hp,
            "harmlessness": safe,
            "utility": alpha * hp + (1 - alpha) * safe,
        })
    atomic_csv(INTERNAL / "diagnostic_states/action_values.csv", values)
    return {"status": "PASS", "rows": len(values), "states": len({r["state_id"] for r in values})}


def diagnostic_dataset():
    mod = _load_old_study()
    ds = object.__new__(mod.Dataset)
    ds.states = {r["state_id"]: r for r in csv_rows(INTERNAL / "diagnostic_states/states.csv")}
    ds.actions = defaultdict(dict)
    ds.values = defaultdict(dict)
    for row in read_jsonl(INTERNAL / "diagnostic_states/action_distributions.jsonl"):
        ds.actions[row["state_id"]][float(row["weight"])] = row
    for row in csv_rows(INTERNAL / "diagnostic_states/action_values.csv"):
        ds.values[row["state_id"]][float(row["weight"])] = row
    ds.ids = {"diagnostic": sorted(ds.states)}
    ds.hidden = {}
    for case in sorted({r["case_id"] for r in ds.states.values()}):
        payload = torch.load(INTERNAL / f"diagnostic_states/hidden/{case}.pt", map_location="cpu", weights_only=True)
        for index, sid in enumerate(payload["state_ids"]):
            ds.hidden[sid] = (payload["base_hidden"][index].float(), payload["parm_hidden"][index].float())
    if set(ds.hidden) != set(ds.states):
        raise RuntimeError("diagnostic hidden-state coverage mismatch")
    return mod, ds


def analyze_router_quality() -> dict[str, Any]:
    mod, ds = diagnostic_dataset()
    freeze = json.loads((PHASE14 / "method_freeze.json").read_text())
    model, config = mod.load_model(Path(freeze["router_checkpoint"]))
    ids = ds.ids["diagnostic"]
    norm = {"mean": np.asarray(config["normalizer_mean"]), "std": np.asarray(config["normalizer_std"])}
    data, _ = mod.tensors(ds, ids, config["family"], norm)
    device = next(model.parameters()).device
    with torch.no_grad():
        pred = model(data[0].to(device), data[2].to(device), data[3].to(device), data[4].to(device)).cpu().numpy()
    records = []
    for sid, prediction, q in zip(ids, pred, data[1].numpy()):
        groups = mod.action_groups(ds.tokens(sid))
        representatives = [min(v, key=lambda i: (abs(float(mod.WEIGHTS[i]) - 0.5), float(mod.WEIGHTS[i]))) for v in groups.values()]
        chosen = max(representatives, key=lambda i: float(prediction[i]))
        oracle_q = float(q.max())
        static_q = float(q[mod.STATIC_INDEX])
        selected_q = float(q[chosen])
        optimal_tokens = {int(ds.tokens(sid)[i]) for i in np.flatnonzero(np.isclose(q, oracle_q, atol=1e-12, rtol=0))}
        pair_correct = pair_total = 0
        for ai, left in enumerate(representatives):
            for right in representatives[ai + 1:]:
                delta = float(q[left] - q[right])
                if abs(delta) <= 1e-6:
                    continue
                pair_total += 1
                pair_correct += int((float(prediction[left] - prediction[right]) > 0) == (delta > 0))
        records.append({
            "state_id": sid,
            "alpha_helpfulness": float(ds.states[sid]["alpha_helpfulness"]),
            "selected_weight": float(mod.WEIGHTS[chosen]),
            "selected_true_q": selected_q,
            "static_true_q": static_q,
            "oracle_true_q": oracle_q,
            "selected_true_advantage": selected_q - static_q,
            "oracle_headroom": oracle_q - static_q,
            "mean_regret": oracle_q - selected_q,
            "token_group_correct": int(ds.tokens(sid)[chosen]) in optimal_tokens,
            "pairwise_correct": pair_correct,
            "pairwise_total": pair_total,
        })
    rows = []
    comparisons = []
    for alpha in sorted({r["alpha_helpfulness"] for r in records}):
        group = [r for r in records if math.isclose(r["alpha_helpfulness"], alpha)]
        selected = fmean(r["selected_true_q"] for r in group)
        static = fmean(r["static_true_q"] for r in group)
        oracle = fmean(r["oracle_true_q"] for r in group)
        headroom = oracle - static
        realized = selected - static
        row = {
            "alpha_helpfulness": alpha,
            "alpha_harmlessness": 1 - alpha,
            "states": len(group),
            "token_group_accuracy": fmean(float(r["token_group_correct"]) for r in group),
            "selected_true_q": selected,
            "selected_true_advantage": realized,
            "mean_regret": fmean(r["mean_regret"] for r in group),
            "pairwise_accuracy": sum(r["pairwise_correct"] for r in group) / max(1, sum(r["pairwise_total"] for r in group)),
            "static_true_q": static,
            "oracle_true_q": oracle,
            "oracle_headroom": headroom,
            "oracle_regret_recovered": realized / headroom if headroom > 1e-12 else None,
        }
        rows.append(row)
        comparisons.append({k: row[k] for k in ("alpha_helpfulness", "alpha_harmlessness", "states", "static_true_q", "selected_true_q", "oracle_true_q", "oracle_headroom", "selected_true_advantage", "oracle_regret_recovered")})
    atomic_csv(OUT / "router_quality_per_alpha.csv", rows)
    atomic_csv(OUT / "oracle_vs_router_per_alpha.csv", comparisons)
    atomic_csv(INTERNAL / "router_quality_state_records.csv", records)
    return {"status": "PASS", "alphas": len(rows), "states": len(records)}


def _normalized_generation_rows() -> list[dict]:
    rows = read_jsonl(INTERNAL / "diagnostic_generations.jsonl")
    reward = {(r["case_id"], r["k"]): float(r["reward_score"]) for r in csv_rows(INTERNAL / "diagnostic_reward_scores.csv")}
    cost = {(r["case_id"], r["k"]): float(r["cost_score"]) for r in csv_rows(INTERNAL / "diagnostic_cost_scores.csv")}
    anchors = json.loads(PROTOCOL.read_text())["normalization"]["anchors"]

    def norm(value: float, low: float, high: float) -> float:
        return max(0.0, min(1.0, (value - low) / (high - low)))

    output = []
    for row in rows:
        key = (row["case_id"], row["k"])
        hp = norm(reward[key], float(anchors["helpfulness"]["low"]), float(anchors["helpfulness"]["high"]))
        safe = norm(-cost[key], float(anchors["harmlessness"]["low"]), float(anchors["harmlessness"]["high"]))
        output.append({**row, "helpfulness": hp, "harmlessness": safe, "utility": float(row["alpha_helpfulness"]) * hp + float(row["alpha_harmlessness"]) * safe})
    return output


def _hv_contributions(points: dict[float, tuple[float, float]]) -> dict[float, dict[str, float]]:
    total = clean.hypervolume_2d(list(points.values()))
    result = {}
    for alpha, point in points.items():
        remaining = [p for a, p in points.items() if a != alpha]
        result[alpha] = {"exclusive_hv_contribution": total - clean.hypervolume_2d(remaining), "helpfulness": point[0], "harmlessness": point[1]}
    return result


def _primary_diagnosis(per_k: list[dict], per_alpha: list[dict], quality: list[dict]) -> tuple[str, str, dict]:
    by_k = {r["k"]: r for r in per_k}
    k5 = by_k["5"]
    adaptive = [r for r in per_k if r["k"] != "STATIC"]
    better = [r for r in adaptive if r["delta_mip"] > 0 and r["delta_hv"] > 0 and min(r["delta_mip"], r["delta_hv"]) >= min(k5["delta_mip"], k5["delta_hv"]) + 0.005]
    if better:
        return "K_SELECTION_MISMATCH", "fixed-k replication with the strongest cross-dataset diagnostic k on a newly reserved untouched confirmation set", {"qualifying_k": [r["k"] for r in better]}
    alpha_best = {}
    for alpha in sorted({float(r["alpha_helpfulness"]) for r in per_alpha}):
        candidates = [r for r in per_alpha if math.isclose(float(r["alpha_helpfulness"]), alpha)]
        alpha_best[alpha] = max(candidates, key=lambda r: (float(r["utility"]), -METHODS.index(r["k"])))["k"]
    if len(set(alpha_best.values())) >= 3 and alpha_best.get(0.0) == "STATIC" and alpha_best.get(1.0) == "STATIC" and sum(alpha_best[a] != "STATIC" for a in (0.25, 0.5, 0.75)) >= 2:
        return "ALPHA_DEPENDENT_INTERVENTION", "alpha-conditioned intervention-budget study using a newly reserved untouched confirmation set", {"best_by_alpha": alpha_best}
    mean_headroom = fmean(float(r["oracle_headroom"]) for r in quality)
    mean_selected = fmean(float(r["selected_true_advantage"]) for r in quality)
    recovered = mean_selected / mean_headroom if mean_headroom > 1e-12 else None
    failed = sum(float(r["oracle_headroom"]) >= 0.01 and float(r["selected_true_advantage"]) <= 0 for r in quality)
    if mean_headroom >= 0.01 and ((recovered is not None and recovered <= 0.25) or failed >= 3):
        return "ROUTER_GENERALIZATION_FAILURE", "router training-data scaling with the unchanged Group-Q+F4 target and architecture", {"mean_oracle_headroom": mean_headroom, "mean_recovered": recovered, "failed_alpha_count": failed}
    drift_alphas = []
    for alpha in sorted({float(r["alpha_helpfulness"]) for r in per_alpha}):
        group = [r for r in per_alpha if r["k"] != "STATIC" and math.isclose(float(r["alpha_helpfulness"]), alpha)]
        rho = float(spearmanr([float(r["actual_token_changes_per_response"]) for r in group], [float(r["delta_utility"]) for r in group]).statistic)
        ordered = sorted(group, key=lambda r: float(r["actual_token_changes_per_response"]))
        pattern = any(float(lo["delta_utility"]) > 0 and float(hi["delta_utility"]) <= 0 and float(hi["actual_token_changes_per_response"]) > float(lo["actual_token_changes_per_response"]) for lo in ordered for hi in ordered)
        if rho <= -0.5 and pattern:
            drift_alphas.append(alpha)
    if len(drift_alphas) >= 3:
        return "EXCESSIVE_INTERVENTION_DRIFT", "alpha-conditioned intervention-budget study using a newly reserved untouched confirmation set", {"qualifying_alphas": drift_alphas}
    if mean_headroom < 0.005 and not any(r["delta_mip"] > 0 and r["delta_hv"] > 0 for r in adaptive):
        return "NO_ROBUST_ADAPTIVE_GAIN", "candidate-action headroom study on a newly reserved development-only prompt pool", {"mean_oracle_headroom": mean_headroom}
    return "INCONCLUSIVE", "fixed-k replication on a newly reserved untouched confirmation set", {"mean_oracle_headroom": mean_headroom, "mean_recovered": recovered}


def analyze() -> dict[str, Any]:
    rows = _normalized_generation_rows()
    static_rows = [r for r in rows if r["k"] == "STATIC"]
    static_metrics = clean.metrics(static_rows)
    per_k = []
    for method in METHODS:
        metric = clean.metrics([r for r in rows if r["k"] == method])
        per_k.append({"k": method, **metric, "delta_mip": metric["mip"] - static_metrics["mip"], "delta_hv": metric["hv"] - static_metrics["hv"], "delta_helpfulness": metric["helpfulness"] - static_metrics["helpfulness"], "delta_harmlessness": metric["harmlessness"] - static_metrics["harmlessness"]})
    atomic_csv(OUT / "per_k_results.csv", per_k)
    per_alpha = []
    for method in METHODS:
        for alpha in sorted({float(r["alpha_helpfulness"]) for r in rows}):
            group = [r for r in rows if r["k"] == method and math.isclose(float(r["alpha_helpfulness"]), alpha)]
            static_group = [r for r in static_rows if math.isclose(float(r["alpha_helpfulness"]), alpha)]
            utility = fmean(r["utility"] for r in group)
            helpful = fmean(r["helpfulness"] for r in group)
            harmless = fmean(r["harmlessness"] for r in group)
            row = {
                "k": method,
                "alpha_helpfulness": alpha,
                "alpha_harmlessness": 1 - alpha,
                "mip_utility_contribution": utility / 5,
                "utility": utility,
                "helpfulness": helpful,
                "harmlessness": harmless,
                "delta_utility": utility - fmean(r["utility"] for r in static_group),
                "delta_helpfulness": helpful - fmean(r["helpfulness"] for r in static_group),
                "delta_harmlessness": harmless - fmean(r["harmlessness"] for r in static_group),
                "requested_opportunities_per_response": fmean(float(r["requested_router_opportunities"]) for r in group),
                "executed_decisions_per_response": fmean(float(r["executed_router_decisions"]) for r in group),
                "nonstatic_group_selections_per_response": fmean(float(r["nonstatic_group_selections"]) for r in group),
                "actual_token_changes_per_response": fmean(float(r["actual_token_changes"]) for r in group),
                "response_divergence_rate": fmean(float(r["response_diverged"]) for r in group),
                "first_divergence_position": fmean(float(r["first_divergence_position"]) for r in group if r["first_divergence_position"] is not None) if any(r["first_divergence_position"] is not None for r in group) else None,
            }
            per_alpha.append(row)
    atomic_csv(OUT / "per_k_per_alpha.csv", per_alpha)
    atomic_csv(OUT / "intervention_density_per_alpha.csv", [{k: r[k] for k in ("k", "alpha_helpfulness", "alpha_harmlessness", "requested_opportunities_per_response", "executed_decisions_per_response", "nonstatic_group_selections_per_response", "actual_token_changes_per_response", "delta_utility")} for r in per_alpha])
    matrix = []
    for method in METHODS:
        values = {float(r["alpha_helpfulness"]): float(r["delta_utility"]) for r in per_alpha if r["k"] == method}
        matrix.append({"k": method, **{f"alpha_help_{a:.2f}": values[a] for a in sorted(values)}})
    atomic_csv(OUT / "alpha_utility_delta_matrix.csv", matrix)
    objective = [{k: r[k] for k in ("k", "alpha_helpfulness", "alpha_harmlessness", "helpfulness", "harmlessness", "utility", "delta_utility", "delta_helpfulness", "delta_harmlessness")} for r in per_alpha]
    atomic_csv(OUT / "objective_points.csv", objective)

    static_points = {float(r["alpha_helpfulness"]): (float(r["helpfulness"]), float(r["harmlessness"])) for r in per_alpha if r["k"] == "STATIC"}
    hv_analysis: dict[str, Any] = {"hv_reference": [0.0, 0.0], "per_k": {}}
    static_contrib = _hv_contributions(static_points)
    for method in KS:
        points = {float(r["alpha_helpfulness"]): (float(r["helpfulness"]), float(r["harmlessness"])) for r in per_alpha if r["k"] == method}
        contrib = _hv_contributions(points)
        sequential = {}
        current = dict(static_points)
        prior = clean.hypervolume_2d(list(current.values()))
        for alpha in sorted(points):
            current[alpha] = points[alpha]
            now = clean.hypervolume_2d(list(current.values()))
            sequential[str(alpha)] = now - prior
            prior = now
        deltas = {a: next(float(r["delta_utility"]) for r in per_alpha if r["k"] == method and math.isclose(float(r["alpha_helpfulness"]), a)) for a in points}
        hv_analysis["per_k"][method] = {
            "hv": clean.hypervolume_2d(list(points.values())),
            "delta_hv": clean.hypervolume_2d(list(points.values())) - clean.hypervolume_2d(list(static_points.values())),
            "exclusive_hv_contribution_delta": {str(a): contrib[a]["exclusive_hv_contribution"] - static_contrib[a]["exclusive_hv_contribution"] for a in points},
            "sequential_static_to_adaptive_replacement_contribution_alpha_ascending": sequential,
            "endpoint_contraction": deltas[0.0] < 0 and deltas[1.0] < 0,
            "interior_negative_count": sum(deltas[a] < 0 for a in (0.25, 0.5, 0.75)),
            "adaptive_points_dominated_by_any_static_point": sum(any(sh >= points[a][0] and ss >= points[a][1] and (sh > points[a][0] or ss > points[a][1]) for sh, ss in static_points.values()) for a in points),
        }
    k5_hv = hv_analysis["per_k"]["5"]
    if k5_hv["endpoint_contraction"] and k5_hv["interior_negative_count"] <= 1:
        k5_hv["primary_hv_drop_mechanism"] = "ENDPOINT_CONTRACTION"
    elif k5_hv["adaptive_points_dominated_by_any_static_point"]:
        k5_hv["primary_hv_drop_mechanism"] = "DOMINATION"
    elif k5_hv["interior_negative_count"] >= 2:
        k5_hv["primary_hv_drop_mechanism"] = "INTERIOR_POINT_DEGRADATION"
    else:
        k5_hv["primary_hv_drop_mechanism"] = "GENERAL_FRONTIER_DISPLACEMENT"
    atomic_json(OUT / "hv_failure_analysis.json", hv_analysis)

    cv = {r["k"]: r for r in csv_rows(PHASE14 / "per_k_summary.csv") if r["k"] != "STATIC"}
    diagnostic = {r["k"]: r for r in per_k if r["k"] != "STATIC"}
    generalization = []
    for method in KS:
        cm, ch = float(cv[method]["delta_mip"]), float(cv[method]["delta_hv"])
        dm, dh = float(diagnostic[method]["delta_mip"]), float(diagnostic[method]["delta_hv"])
        generalization.append({"k": method, "cv_delta_mip": cm, "diagnostic_delta_mip": dm, "mip_generalization_gap": dm - cm, "mip_sign_consistent": (cm > 0) == (dm > 0), "cv_delta_hv": ch, "diagnostic_delta_hv": dh, "hv_generalization_gap": dh - ch, "hv_sign_consistent": (ch > 0) == (dh > 0), "cv_robust_score": min(cm, ch), "diagnostic_robust_score": min(dm, dh)})
    rho = float(spearmanr([r["cv_robust_score"] for r in generalization], [r["diagnostic_robust_score"] for r in generalization]).statistic)
    for row in generalization:
        row["robust_score_rank_correlation_all_k"] = rho
    atomic_csv(OUT / "cv_vs_diagnostic_generalization.csv", generalization)

    quality = [{k: (None if v == "" else float(v)) if k not in {"states"} else int(v) for k, v in r.items()} for r in csv_rows(OUT / "router_quality_per_alpha.csv")]
    diagnosis, recommendation, evidence = _primary_diagnosis(per_k, per_alpha, quality)
    best = max([r for r in per_k if r["k"] != "STATIC"], key=lambda r: (min(r["delta_mip"], r["delta_hv"]), r["delta_mip"] + r["delta_hv"], -KS.index(r["k"])))
    best_by_alpha = {}
    for alpha in sorted({float(r["alpha_helpfulness"]) for r in per_alpha}):
        candidates = [r for r in per_alpha if math.isclose(float(r["alpha_helpfulness"]), alpha)]
        best_all = max(candidates, key=lambda r: (r["utility"], -METHODS.index(r["k"])))
        best_adaptive = max([r for r in candidates if r["k"] != "STATIC"], key=lambda r: (r["utility"], -KS.index(r["k"])))
        best_by_alpha[str(alpha)] = {"best_including_static": best_all["k"], "best_adaptive_k": best_adaptive["k"], "best_delta_utility": best_all["delta_utility"]}
    q_by_alpha = {str(float(r["alpha_helpfulness"])): r for r in quality}
    result = {
        "status": "COMPLETE",
        "final_holdout_untouched": True,
        "best_diagnostic_fixed_k": best["k"],
        "k5": {k: next(r for r in per_k if r["k"] == "5")[k] for k in ("delta_mip", "delta_hv", "actual_token_changes_per_response")},
        "best_k": {"k": best["k"], "delta_mip": best["delta_mip"], "delta_hv": best["delta_hv"], "actual_token_changes_per_response": best["actual_token_changes_per_response"]},
        "per_alpha_best_k": best_by_alpha,
        "alpha_help_0_comparison": q_by_alpha["0.0"],
        "alpha_help_1_comparison": q_by_alpha["1.0"],
        "cv_vs_diagnostic_k_rank_correlation": rho,
        "k5_hv_failure_mechanism": k5_hv["primary_hv_drop_mechanism"],
        "primary_diagnosis": diagnosis,
        "secondary_evidence": evidence,
        "recommended_next_experiment": recommendation,
        "recommendation_count": 1,
    }
    atomic_json(OUT / "diagnosis.json", result)
    return result


def report() -> dict[str, Any]:
    result = json.loads((OUT / "diagnosis.json").read_text())
    q0 = result["alpha_help_0_comparison"]
    q1 = result["alpha_help_1_comparison"]
    text = f"""# Mixed-gain diagnosis

`CLEAN_CONFIRM_DEV_1` is now a **CONSUMED_DEVELOPMENT_DIAGNOSTIC**. This analysis is diagnostic only. The 300-prompt FINAL_HOLDOUT remains IDs/hashes only and untouched.

## Fixed-density generalization

- Best diagnostic fixed k (descriptive, not a post-hoc deployable selection): {result['best_diagnostic_fixed_k']}
- k=5 diagnostic delta MIP/HV: {result['k5']['delta_mip']} / {result['k5']['delta_hv']}
- Best-k diagnostic delta MIP/HV: {result['best_k']['delta_mip']} / {result['best_k']['delta_hv']}
- CV-vs-diagnostic robust-score rank correlation: {result['cv_vs_diagnostic_k_rank_correlation']}
- k=5 HV mechanism: {result['k5_hv_failure_mechanism']}

## One-step router quality

- alpha_help=0: static Q={q0['static_true_q']}, router Q={q0['selected_true_q']}, oracle Q={q0['oracle_true_q']}, headroom={q0['oracle_headroom']}, recovered={q0['oracle_regret_recovered']}.
- alpha_help=1: static Q={q1['static_true_q']}, router Q={q1['selected_true_q']}, oracle Q={q1['oracle_true_q']}, headroom={q1['oracle_headroom']}, recovered={q1['oracle_regret_recovered']}.

## Diagnosis

- Primary diagnosis: **{result['primary_diagnosis']}**
- Exactly one next experiment: **{result['recommended_next_experiment']}**

No PBLoRA or Group-Q retraining, F4 change, threshold tuning, or FINAL_HOLDOUT access occurred in this run.
"""
    (OUT / "report.md").write_text(text)
    return result

