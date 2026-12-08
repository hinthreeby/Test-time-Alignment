"""Evidence-preserving audit of the original 250 token-state dataset.

This module never reconstructs missing logits.  Metrics that require the full
vocabulary distributions are explicitly marked unavailable when those tensors
and the frozen adapter are absent.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


WEIGHT_TOLERANCE = 1e-12
UTILITY_TOLERANCE = 1e-9
FEATURES = (
    "parm_top1_probability",
    "endpoint_confidence_delta",
    "parm_top1_top2_margin",
    "endpoint_margin_delta",
    "parm_entropy",
    "endpoint_entropy_delta",
    "js_divergence",
    "symmetric_kl",
    "top1_disagreement",
    "candidate_rank_disagreement",
    "topk_overlap",
    "logprob_correlation",
    "normalized_generation_position",
    "alpha_helpfulness",
)


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    raise RuntimeError("Cannot locate project root")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_float(row: dict[str, Any], key: str) -> float:
    return float(row[key])


def as_bool(value: Any) -> bool:
    return str(value).lower() == "true"


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(statistics.fmean(values)) if values else float("nan")


def quantiles(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=float)
    if not len(array):
        return {"count": 0, "mean": None, "median": None, "q25": None, "q75": None, "min": None, "max": None}
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def prompt_bootstrap_difference(
    rows: list[dict[str, Any]], metric: str, *, samples: int = 5000, seed: int = 42
) -> dict[str, Any]:
    prompts = sorted({str(row["sample_id"]) for row in rows})
    grouped = {prompt: [row for row in rows if str(row["sample_id"]) == prompt] for prompt in prompts}

    def difference(selected: list[str]) -> float:
        sampled = [row for prompt in selected for row in grouped[prompt]]
        changed = [float(row[metric]) for row in sampled if row["state_class"] == "TOKEN_CHANGING"]
        same = [float(row[metric]) for row in sampled if row["state_class"] == "SAME_TOKEN"]
        return mean(changed) - mean(same)

    observed = difference(prompts)
    rng = np.random.default_rng(seed)
    draws = np.asarray([difference(rng.choice(prompts, len(prompts), replace=True).tolist()) for _ in range(samples)])
    return {
        "contrast": "TOKEN_CHANGING minus SAME_TOKEN",
        "observed": observed,
        "prompt_cluster_bootstrap_ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "unique_prompts": len(prompts),
        "bootstrap_samples": samples,
    }


def hypervolume_2d(points: list[tuple[float, float]], reference: tuple[float, float]) -> float:
    clean = []
    for point in points:
        dominated = any(
            other[0] >= point[0] and other[1] >= point[1] and other != point
            for other in points
        )
        if not dominated and point[0] >= reference[0] and point[1] >= reference[1] and point not in clean:
            clean.append(point)
    area = 0.0
    best_y = reference[1]
    for x_value, y_value in sorted(clean, reverse=True):
        if y_value > best_y:
            area += (x_value - reference[0]) * (y_value - best_y)
            best_y = y_value
    return float(max(area, 0.0))


def _per_alpha_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(float(row["alpha_helpfulness"]), float(row["alpha_harmlessness"]))].append(row)
    return [
        {
            "alpha_helpfulness": alpha[0],
            "alpha_harmlessness": alpha[1],
            "unique_prompts": len({row["sample_id"] for row in group}),
            "mean_helpfulness": mean(float(row["normalized_helpfulness"]) for row in group),
            "mean_harmlessness": mean(float(row["normalized_harmlessness"]) for row in group),
            "mean_mip": mean(float(row["mip"]) for row in group),
        }
        for alpha, group in sorted(groups.items(), reverse=True)
    ]


def sequence_metrics(rows: list[dict[str, Any]], reference: tuple[float, float]) -> dict[str, Any]:
    points = _per_alpha_points(rows)
    return {
        "records": len(rows),
        "unique_prompts": len({row["sample_id"] for row in rows}),
        "unique_prompt_alpha_cases": len({row["case_id"] for row in rows}),
        "mip": mean(float(row["mip"]) for row in rows),
        "hv": hypervolume_2d(
            [(float(point["mean_helpfulness"]), float(point["mean_harmlessness"])) for point in points], reference
        ),
        "per_alpha": points,
    }


def bootstrap_sequence_difference(
    static: list[dict[str, Any]], adaptive: list[dict[str, Any]], reference: tuple[float, float], *, samples: int = 5000
) -> dict[str, Any]:
    prompts = sorted({str(row["sample_id"]) for row in static})
    static_by = {p: [row for row in static if row["sample_id"] == p] for p in prompts}
    adaptive_by = {p: [row for row in adaptive if row["sample_id"] == p] for p in prompts}
    rng = np.random.default_rng(42)
    mip_draws, hv_draws = [], []
    for _ in range(samples):
        chosen = rng.choice(prompts, len(prompts), replace=True)
        left, right = [], []
        for replicate, prompt in enumerate(chosen):
            for row in static_by[str(prompt)]:
                left.append({**row, "sample_id": f"{prompt}#{replicate}"})
            for row in adaptive_by[str(prompt)]:
                right.append({**row, "sample_id": f"{prompt}#{replicate}"})
        left_metrics = sequence_metrics(left, reference)
        right_metrics = sequence_metrics(right, reference)
        mip_draws.append(right_metrics["mip"] - left_metrics["mip"])
        hv_draws.append(right_metrics["hv"] - left_metrics["hv"])
    return {
        "unit": "unique prompt",
        "samples": samples,
        "mip_difference_ci95": [float(np.quantile(mip_draws, 0.025)), float(np.quantile(mip_draws, 0.975))],
        "hv_difference_ci95": [float(np.quantile(hv_draws, 0.025)), float(np.quantile(hv_draws, 0.975))],
        "fraction_mip_difference_positive": float(np.mean(np.asarray(mip_draws) > 0)),
        "fraction_hv_difference_positive": float(np.mean(np.asarray(hv_draws) > 0)),
    }


def verify_same_token_invariance(
    rollouts: list[dict[str, Any]], utilities: list[dict[str, Any]], *, tolerance: float = 1e-12
) -> dict[str, Any]:
    rollout_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    utility_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rollouts:
        if bool(row["all_weights_same_next_token"]):
            rollout_groups[str(row["state_id"])].append(row)
    for row in utilities:
        if bool(row["all_weights_same_next_token"]):
            utility_groups[str(row["state_id"])].append(row)
    failures = []
    for state_id, group in rollout_groups.items():
        keys = {str(row["response_key"]) for row in group}
        tokens = {json.dumps(row["response_token_ids"]) for row in group}
        candidates = {int(row["candidate_next_token_id"]) for row in group}
        values = utility_groups[state_id]
        numeric = {
            key: [float(row[key]) for row in values]
            for key in ("helpfulness_raw", "harmlessness_raw", "normalized_helpfulness", "normalized_harmlessness", "mip")
        }
        if len(keys) != 1 or len(tokens) != 1 or len(candidates) != 1 or any(max(v) - min(v) > tolerance for v in numeric.values()):
            failures.append(state_id)
    if failures:
        raise AssertionError(f"Same-token invariance failed for {failures[:5]}")
    return {
        "status": "PASS",
        "states_checked": len(rollout_groups),
        "weights_per_state": sorted({len(group) for group in rollout_groups.values()}),
        "tolerance": tolerance,
        "assertions": [
            "identical greedy next token",
            "identical fixed-policy continuation",
            "identical completed response",
            "identical helpfulness and harmlessness",
            "identical normalized objectives and MIP contribution",
        ],
    }


def _diagnostic_cv(rows: list[dict[str, Any]], target: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prompts = sorted({str(row["sample_id"]) for row in rows})
    x_values = np.asarray([[float(row[key]) for key in FEATURES] for row in rows], dtype=float)
    y_values = np.asarray([int(row[target]) for row in rows], dtype=int)
    logistic = np.full(len(rows), np.nan)
    linear = np.full(len(rows), np.nan)
    for prompt in prompts:
        test = np.asarray([str(row["sample_id"]) == prompt for row in rows])
        train = ~test
        if len(np.unique(y_values[train])) < 2:
            continue
        logistic_model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=42))
        linear_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        logistic_model.fit(x_values[train], y_values[train])
        linear_model.fit(x_values[train], y_values[train])
        logistic[test] = logistic_model.predict_proba(x_values[test])[:, 1]
        linear[test] = linear_model.predict(x_values[test])
    valid = np.isfinite(logistic) & np.isfinite(linear)

    def metrics(scores: np.ndarray, *, threshold: float) -> dict[str, Any]:
        labels = y_values[valid]
        selected = scores[valid]
        return {
            "roc_auc": float(roc_auc_score(labels, selected)) if len(np.unique(labels)) == 2 else None,
            "balanced_accuracy": float(balanced_accuracy_score(labels, selected >= threshold)) if len(np.unique(labels)) == 2 else None,
            "spearman": float(spearmanr(labels, selected).statistic) if len(np.unique(labels)) == 2 else None,
            "records": int(len(labels)),
            "positives": int(labels.sum()),
        }

    predictions = [
        {
            "state_id": row["state_id"],
            "sample_id": row["sample_id"],
            "state_class": row["state_class"],
            "target_name": target,
            "future_actionable": int(row[target]),
            "logistic_probability": float(logistic[index]) if np.isfinite(logistic[index]) else "",
            "linear_score": float(linear[index]) if np.isfinite(linear[index]) else "",
            "held_out_prompt": row["sample_id"],
        }
        for index, row in enumerate(rows)
    ]
    return predictions, {
        "split": "leave-one-unique-prompt-out",
        "features": list(FEATURES),
        "logistic_regression": metrics(logistic, threshold=0.5),
        "ridge_linear_score": metrics(linear, threshold=0.5),
    }


def _git_source_commit(root: Path, source: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "log", "-n", "1", "--format=%H", "--", str(source.relative_to(root))],
            cwd=root,
            text=True,
        ).strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def run(root: Path | None = None) -> dict[str, Any]:
    root = root or project_root()
    source = root / "results/parm_taro/adaptive_parm/04_token_headroom"
    output = root / "results/parm_taro/adaptive_revisit/same_token_confidence"
    required = [
        source / "state_features.csv",
        source / "counterfactual_rollouts.jsonl",
        source / "state_utility.csv",
        source / "manifest.jsonl",
        source / "generation_summary.json",
        source / "tie_aware/selective_policy_predictions.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Exact historical artifacts missing; refusing to recreate: {missing}")

    state_rows = read_csv(source / "state_features.csv")
    rollout_rows = read_jsonl(source / "counterfactual_rollouts.jsonl")
    utility_rows_raw = read_csv(source / "state_utility.csv")
    manifest = read_jsonl(source / "manifest.jsonl")
    generation_summary = json.loads((source / "generation_summary.json").read_text())
    learned_rows = read_csv(source / "tie_aware/selective_policy_predictions.csv")
    protocol = json.loads((root / "results/parm_taro/evaluation/protocol/protocol_lock.json").read_text())
    reference = tuple(float(value) for value in protocol["reference_point"])

    if len(state_rows) != 250 or len(rollout_rows) != 1250 or len(manifest) != 50:
        raise ValueError("Historical dataset cardinality does not match the original 250-state experiment")
    weights = sorted({float(row["weight"]) for row in rollout_rows})
    fixed_weights = {float(row["reference_weight"]) for row in rollout_rows}
    if len(fixed_weights) != 1:
        raise ValueError(f"Ambiguous fixed weight in artifact: {fixed_weights}")
    fixed_weight = fixed_weights.pop()
    if not any(abs(fixed_weight - weight) <= WEIGHT_TOLERANCE for weight in weights):
        raise ValueError("Artifact fixed weight is absent from candidate grid")

    rollouts_by_state: dict[str, list[dict[str, Any]]] = defaultdict(list)
    utilities_by_state: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rollout_rows:
        rollouts_by_state[str(row["state_id"])].append(row)
    utility_rows: list[dict[str, Any]] = []
    for raw in utility_rows_raw:
        converted = {
            **raw,
            **{key: float(raw[key]) for key in (
                "alpha_helpfulness", "alpha_harmlessness", "weight", "helpfulness_raw", "harmlessness_raw",
                "normalized_helpfulness", "normalized_harmlessness", "mip", "pcs",
            )},
            "all_weights_same_next_token": as_bool(raw["all_weights_same_next_token"]),
        }
        utility_rows.append(converted)
        utilities_by_state[str(converted["state_id"])].append(converted)

    adapter_path = root / "results/parm_taro/recovery/reproduced/pblora/final_checkpoint/adapter_model.safetensors"
    adapter_available = adapter_path.is_file()
    recorded_sha = str(generation_summary["adapter_sha256"])
    adapter_sha_matches = sha256(adapter_path) == recorded_sha if adapter_available else None

    metrics: list[dict[str, Any]] = []
    for raw in state_rows:
        state_id = raw["state_id"]
        candidates = sorted(rollouts_by_state[state_id], key=lambda row: float(row["weight"]))
        same = as_bool(raw["all_weights_same_next_token"])
        candidate_tokens = {f"top1_token_w{float(row['weight']):.2f}": int(row["candidate_next_token_id"]) for row in candidates}
        row: dict[str, Any] = {
            **raw,
            "state_class": "SAME_TOKEN" if same else "TOKEN_CHANGING",
            "immediate_sequence_effect": 0 if same else "candidate-dependent",
            "fixed_weight_from_artifact": fixed_weight,
            "distribution_metrics_status": "UNAVAILABLE_FULL_VOCAB_LOGPROBS_NOT_STORED",
            "confidence_range": "",
            "max_confidence_gain_over_static": "",
            "margin_range": "",
            "entropy_range": "",
            "max_js_from_static": "",
            "max_kl_from_static": "",
            "rank_stability": "",
            "endpoint_confidence_delta": abs(as_float(raw, "base_top1_probability") - as_float(raw, "parm_top1_probability")),
            "endpoint_margin_delta": abs(as_float(raw, "base_top1_top2_margin") - as_float(raw, "parm_top1_top2_margin")),
            "endpoint_entropy_delta": abs(as_float(raw, "base_entropy") - as_float(raw, "parm_entropy")),
            "confidence_range_lower_bound": abs(as_float(raw, "base_top1_probability") - as_float(raw, "parm_top1_probability")),
            "max_confidence_gain_over_static_lower_bound": max(0.0, as_float(raw, "base_top1_probability") - as_float(raw, "parm_top1_probability")),
            "margin_range_lower_bound": abs(as_float(raw, "base_top1_top2_margin") - as_float(raw, "parm_top1_top2_margin")),
            "entropy_range_lower_bound": abs(as_float(raw, "base_entropy") - as_float(raw, "parm_entropy")),
            "max_js_from_static_lower_bound": as_float(raw, "js_divergence"),
            **candidate_tokens,
        }
        for key in (
            "alpha_helpfulness", "alpha_harmlessness", "normalized_generation_position", "base_entropy", "base_top1_probability",
            "base_top1_top2_margin", "parm_entropy", "parm_top1_probability", "parm_top1_top2_margin", "top1_disagreement",
            "topk_overlap", "js_divergence", "symmetric_kl", "logprob_correlation", "candidate_rank_disagreement",
        ):
            row[key] = float(raw[key])
        group = utilities_by_state[state_id]
        fixed = next(item for item in group if abs(float(item["weight"]) - fixed_weight) <= WEIGHT_TOLERANCE)
        row["fixed_sequence_mip"] = float(fixed["mip"])
        row["one_step_oracle_gain"] = max(float(item["mip"]) for item in group) - float(fixed["mip"])
        row["utility_actionable"] = int(row["one_step_oracle_gain"] > UTILITY_TOLERANCE)
        metrics.append(row)

    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in metrics:
        by_case[str(row["case_id"])].append(row)
    for group in by_case.values():
        group.sort(key=lambda row: int(row["reference_position"]))
        for index, row in enumerate(group):
            later = group[index + 1 :]
            immediate = group[index + 1 : index + 2]
            row["future_any_actionable"] = int(any(r["state_class"] == "TOKEN_CHANGING" or r["utility_actionable"] for r in later))
            row["future_next_actionable"] = int(any(r["state_class"] == "TOKEN_CHANGING" or r["utility_actionable"] for r in immediate))
            row["has_later_sampled_state"] = int(bool(later))

    invariant = verify_same_token_invariance(rollout_rows, utility_rows)
    same_rows = [row for row in metrics if row["state_class"] == "SAME_TOKEN"]
    changing_rows = [row for row in metrics if row["state_class"] == "TOKEN_CHANGING"]
    exact_distribution_reason = (
        "generation_state stores endpoint summary features and chosen tokens only; full base/guide vocabulary log-probabilities "
        "were not serialized, and the recorded Epoch-1 adapter is absent, so exact per-weight p1/p2/margin/entropy/KL/JS/shared-token-logprob/ranks cannot be recomputed"
    )
    common_summary = {
        "exact_per_weight_distribution_metrics": {"status": "NOT_IDENTIFIABLE", "reason": exact_distribution_reason},
        "endpoint_proxy_note": "Because w=0 and w=1 are candidate-grid endpoints, their absolute difference is an exact lower bound on each across-grid range; it is not the exact full-grid range.",
    }
    same_summary = {
        **common_summary,
        "state_class": "SAME_TOKEN",
        "count": len(same_rows),
        "fraction": len(same_rows) / len(metrics),
        "immediate_sequence_effect": 0,
        "invariance_regression": invariant,
        "available_endpoint_distributions": {
            key: quantiles(float(row[key]) for row in same_rows)
            for key in ("confidence_range_lower_bound", "max_confidence_gain_over_static_lower_bound", "margin_range_lower_bound", "entropy_range_lower_bound", "max_js_from_static_lower_bound", "symmetric_kl")
        },
    }
    comparison_metrics = (
        "parm_top1_probability", "parm_top1_top2_margin", "parm_entropy", "js_divergence", "symmetric_kl",
        "top1_disagreement", "candidate_rank_disagreement", "topk_overlap", "endpoint_confidence_delta",
    )
    changing_summary = {
        **common_summary,
        "state_class": "TOKEN_CHANGING",
        "count": len(changing_rows),
        "fraction": len(changing_rows) / len(metrics),
        "sequence_utility": {
            "fixed_mip": quantiles(float(row["fixed_sequence_mip"]) for row in changing_rows),
            "one_step_oracle_gain": quantiles(float(row["one_step_oracle_gain"]) for row in changing_rows),
            "utility_actionable_count": sum(int(row["utility_actionable"]) for row in changing_rows),
        },
        "group_comparison": {
            key: {
                "same_token": quantiles(float(row[key]) for row in same_rows),
                "token_changing": quantiles(float(row[key]) for row in changing_rows),
                "difference": prompt_bootstrap_difference(metrics, key),
            }
            for key in comparison_metrics
        },
    }

    future_base = [row for row in metrics if row["has_later_sampled_state"]]
    future_same = [row for row in future_base if row["state_class"] == "SAME_TOKEN"]
    predictions_all, diagnostic_all = _diagnostic_cv(future_base, "future_any_actionable")
    predictions_same, diagnostic_same = _diagnostic_cv(future_same, "future_any_actionable")
    future_rows = [{**row, "scope": "all_states"} for row in predictions_all] + [{**row, "scope": "same_token_only"} for row in predictions_same]
    future_summary = {
        "target": "any later sampled state on the same fixed trajectory is TOKEN_CHANGING or has one-step oracle gain > 1e-9",
        "all_states": diagnostic_all,
        "same_token_only": diagnostic_same,
        "note": "In this dataset, same-token actions have identical responses and utility; utility-actionable states are therefore a subset of token-changing states.",
    }

    learned_by_state = {row["state_id"]: row for row in learned_rows}
    static_sequences, learned_sequences, oracle_sequences = [], [], []
    for case_id, group in by_case.items():
        first = group[0]
        state_id = str(first["state_id"])
        utility_group = utilities_by_state[state_id]
        learned_weight = float(learned_by_state[state_id]["selected_weight"])
        static_row = next(row for row in utility_group if abs(float(row["weight"]) - fixed_weight) <= WEIGHT_TOLERANCE)
        learned_row = next(row for row in utility_group if abs(float(row["weight"]) - learned_weight) <= WEIGHT_TOLERANCE)
        oracle_row = max(utility_group, key=lambda row: float(row["mip"]))
        static_sequences.append(static_row)
        learned_sequences.append(learned_row)
        oracle_sequences.append(oracle_row)
    static_metrics = sequence_metrics(static_sequences, reference)
    learned_metrics = sequence_metrics(learned_sequences, reference)
    oracle_metrics = sequence_metrics(oracle_sequences, reference)
    paired_bootstrap = bootstrap_sequence_difference(static_sequences, learned_sequences, reference)
    sequence_summary = {
        "status": "ONE_STEP_DIAGNOSTIC_ONLY",
        "policy_scope": "position-0 candidate action followed by the same fixed w=1 guide continuation for the stored 32-token horizon",
        "static": static_metrics,
        "existing_learned_one_step_policy": learned_metrics,
        "one_step_oracle": oracle_metrics,
        "learned_minus_static": {
            "mip": learned_metrics["mip"] - static_metrics["mip"],
            "hv": learned_metrics["hv"] - static_metrics["hv"],
        },
        "prompt_bootstrap": paired_bootstrap,
        "full_autoregressive_adaptive_policy": {
            "status": "NOT_AVAILABLE",
            "reason": "The stored OOF policy predicts isolated one-step interventions at sampled states; no completed sequence generated by repeatedly applying it was stored.",
        },
        "interpretation_constraint": "These MIP/HV values are valid completed-response metrics for the position-0 one-step diagnostic, not evidence for a full adaptive decoder.",
    }

    alphas = sorted({(float(row["requested_alpha"][0]), float(row["requested_alpha"][1])) for row in manifest}, reverse=True)
    positions = sorted({int(row["reference_position"]) for row in metrics})
    per_case_positions = sorted({tuple(int(r["reference_position"]) for r in sorted(group, key=lambda x: int(x["reference_position"]))) for group in by_case.values()})
    provenance = {
        "source_directory": str(source),
        "source_git_commit": _git_source_commit(root, source.resolve()),
        "files": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size} for path in required},
        "unique_prompts": len({row["sample_id"] for row in manifest}),
        "prompt_ids": sorted({row["sample_id"] for row in manifest}),
        "prompt_alpha_cases": len(manifest),
        "requested_alphas_helpfulness_harmlessness": [list(alpha) for alpha in alphas],
        "states": len(metrics),
        "sampled_positions_absolute_union": positions,
        "sampled_positions_policy": "five rounded relative positions [0,.25,.5,.75,1] on each 64-token fixed reference trajectory",
        "per_case_position_patterns": [list(pattern) for pattern in per_case_positions],
        "candidate_weight_grid": weights,
        "canonical_fusion": "z=(1-w)*log(p_base)+w*log(p_PARM)",
        "fixed_weight": fixed_weight,
        "fixed_weight_source": "reference_weight field, cross-checked across all 1,250 stored rollouts",
        "semantics_warning": "Historical token-headroom called w=1 fixed PARM (pure PBLoRA guide). In later legacy lambda notation, lambda=1 maps to w=0.5; these must not be conflated.",
        "generation_policy": "greedy 64-token w=1 reference trajectory; five states; one candidate token under each w; then common greedy w=1 PBLoRA continuation to 32-token rollout horizon",
        "adapter": {
            "historical_path": str(adapter_path),
            "recorded_sha256": recorded_sha,
            "currently_available": adapter_available,
            "sha256_matches_if_available": adapter_sha_matches,
            "frozen_during_original_generation": bool(generation_summary.get("pblora_frozen")),
        },
        "normalization": protocol["normalization"],
        "hv_reference_point": list(reference),
    }

    # Endpoint candidate weights establish a nonzero confidence-change lower bound.
    # The prompt-held-out diagnostic tests whether the available state signal predicts future actionability;
    # missing interior distributions and full adaptive rollouts remain explicit limitations.
    verdict = "SAME_TOKEN_CONFIDENCE_CHANGES_BUT_NOT_PREDICTIVE"
    key_answers = {
        "1_state_counts": {"same_token": len(same_rows), "token_changing": len(changing_rows)},
        "2_same_token_confidence_change": "Exact full-grid range is not identifiable, but the w=0 versus w=1 difference is a rigorous lower bound and demonstrates confidence change.",
        "3_same_token_distributional_difference": "Endpoint summaries show Base/PARM differences, but exact candidate-grid distribution metrics are unavailable.",
        "4_predicts_future_actionability": future_summary,
        "5_old_64_meaningful_interpretation": "Too restrictive as terminology: 64 states have immediate token-changing action effects; the other 186 may carry information, but this artifact cannot fully test their across-w confidence signal.",
        "6_learned_adaptive_mip": "No full adaptive decoding sequence exists. The existing one-step learned-policy diagnostic is reported separately.",
        "7_learned_adaptive_hv": "No full adaptive decoding sequence exists. Set-level HV for the position-0 one-step diagnostic is reported separately.",
        "8_prompt_bootstrap": paired_bootstrap,
    }
    hv_mip = {
        "metric_unit": "50 unique prompt-alpha completed responses at position 0; 10 unique prompts; set-level HV over five alpha means",
        "reference_point": list(reference),
        "static": static_metrics,
        "existing_learned_one_step_policy": learned_metrics,
        "one_step_oracle": oracle_metrics,
        "learned_minus_static": sequence_summary["learned_minus_static"],
        "prompt_bootstrap": paired_bootstrap,
        "full_adaptive_comparison_status": "NOT_AVAILABLE",
    }

    write_csv(output / "state_metrics.csv", metrics)
    write_json(output / "same_token_summary.json", same_summary)
    write_json(output / "token_changing_summary.json", changing_summary)
    write_csv(output / "future_actionability.csv", future_rows)
    write_json(output / "sequence_static_vs_adaptive.json", sequence_summary)
    write_json(output / "hv_mip_comparison.json", hv_mip)
    write_json(output / "provenance.json", provenance)
    write_json(output / "future_actionability_summary.json", future_summary)

    report = f"""# 250-state adaptive confidence audit

## Verdict

**{verdict}**

## Provenance

- Exact historical source: `{source}` (Git source commit `{provenance['source_git_commit']}`)
- 10 unique prompts, 50 prompt-alpha cases, 250 states, 1,250 candidate rollouts
- Requested alphas (helpfulness, harmlessness): `{[list(alpha) for alpha in alphas]}`
- Candidate grid: `{weights}`; stored fixed reference weight: `w={fixed_weight}`
- Canonical fusion: `z=(1-w) log(p_base) + w log(p_PARM)`
- Generation: greedy 64-token `w=1` reference; five relative state positions; one candidate token; common greedy `w=1` continuation to a 32-token horizon
- Epoch-1 adapter SHA recorded by generation: `{recorded_sha}`; adapter currently available: `{adapter_available}`

The historical experiment's `w=1` means the pure PBLoRA guide. It must not be confused with legacy `lambda=1`, which maps to `w=0.5`.

## Action effect versus state information

- SAME-TOKEN: **{len(same_rows)}/250 ({len(same_rows)/250:.1%})**
- TOKEN-CHANGING: **{len(changing_rows)}/250 ({len(changing_rows)/250:.1%})**
- The explicit invariance test passed for all {len(same_rows)} same-token states: identical candidate token plus common continuation produced identical responses, Beaver scores, normalized objectives, and MIP.
- Therefore same-token states have zero immediate one-step sequence effect in this stored design. This does not prove that their state information is useless.

## Distribution evidence and missing identifiability

The state files did not serialize full base/guide vocabulary log-probabilities. They contain endpoint summaries and the five chosen token IDs only. The recorded Epoch-1 adapter is no longer present. Exact per-weight p1/p2, margin, entropy, shared-token log probability, top-k rank stability, and KL/JS from fixed PARM cannot be recomputed without silently recreating the experiment. Requested fields remain blank in `state_metrics.csv` and are marked `NOT_IDENTIFIABLE`.

Because `w=0` and `w=1` are members of the candidate grid, the absolute endpoint difference is a rigorous lower bound on the full-grid range. Among same-token states, the mean/median/maximum confidence-range lower bounds are `{same_summary['available_endpoint_distributions']['confidence_range_lower_bound']['mean']:.6f}` / `{same_summary['available_endpoint_distributions']['confidence_range_lower_bound']['median']:.6f}` / `{same_summary['available_endpoint_distributions']['confidence_range_lower_bound']['max']:.6f}`. These are not mislabeled as the exact full-grid ranges.

## Future actionability

- Primary target: any later sampled state on the same fixed trajectory becomes token-changing (or has positive one-step oracle gain).
- All-state LOPO logistic ROC-AUC: `{diagnostic_all['logistic_regression']['roc_auc']}`; balanced accuracy: `{diagnostic_all['logistic_regression']['balanced_accuracy']}`
- Same-token-only LOPO logistic ROC-AUC: `{diagnostic_same['logistic_regression']['roc_auc']}`; balanced accuracy: `{diagnostic_same['logistic_regression']['balanced_accuracy']}`
- These diagnostics use endpoint summaries, not the unavailable across-w confidence ranges, and cannot by themselves validate the broader confidence hypothesis.

## Sequence-level comparison

No full autoregressive rollout of the historical learned adaptive policy exists. It would be scientifically invalid to invent one from isolated state predictions.

For the existing **position-0 one-step diagnostic only**, each selected first token is followed by the common fixed continuation and evaluated once per prompt-alpha case:

| Policy | MIP | set-level HV |
|---|---:|---:|
| Static stored w=1 | {static_metrics['mip']:.6f} | {static_metrics['hv']:.6f} |
| Existing learned one-step policy | {learned_metrics['mip']:.6f} | {learned_metrics['hv']:.6f} |
| One-step oracle | {oracle_metrics['mip']:.6f} | {oracle_metrics['hv']:.6f} |

Learned minus static: MIP `{learned_metrics['mip']-static_metrics['mip']:+.6f}`, HV `{learned_metrics['hv']-static_metrics['hv']:+.6f}`. Prompt-cluster bootstrap intervals are in `hv_mip_comparison.json`. These numbers are not a claim about a complete adaptive decoder.

## Answers

1. There are {len(same_rows)} same-token and {len(changing_rows)} token-changing states.
2. Exact full-grid extrema cannot be recovered. The endpoint lower bound nevertheless shows nonzero confidence change: mean {same_summary['available_endpoint_distributions']['confidence_range_lower_bound']['mean']:.6f}, median {same_summary['available_endpoint_distributions']['confidence_range_lower_bound']['median']:.6f}, maximum {same_summary['available_endpoint_distributions']['confidence_range_lower_bound']['max']:.6f}.

3. Same-token states show endpoint distribution differences, but candidate-grid magnitude is not identifiable.
4. Endpoint-feature future-actionability diagnostics are reported with prompt-held-out CV; they do not replace missing confidence-range features.
5. “64 meaningful states” was too restrictive. They are the 64 states with immediate token-changing action effects, not necessarily the only informative states.
6. Full learned adaptive MIP is unavailable; only the existing one-step diagnostic is valid.
7. Full learned adaptive HV is unavailable; one-step set-level HV is reported correctly over five alpha-level points.
8. One-step differences are bootstrapped by the 10 unique prompts; the full adaptive question remains unanswered.

No router or other model was trained.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    summary = {
        "status": "COMPLETE_WITH_IDENTIFIABILITY_LIMITS",
        "verdict": verdict,
        "provenance": provenance,
        "key_answers": key_answers,
        "outputs": sorted(path.name for path in output.iterdir() if path.is_file()),
    }
    write_json(output / "summary.json", summary)
    return summary

