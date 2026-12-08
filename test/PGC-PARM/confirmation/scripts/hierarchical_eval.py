#!/usr/bin/env python3
"""Crossed seed-by-prompt bootstrap for confirmatory PGC-PARM evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


CONFIRM_ROOT = Path(__file__).resolve().parents[1]
METHOD_ROOT = CONFIRM_ROOT.parent
if str(METHOD_ROOT) not in sys.path:
    sys.path.insert(0, str(METHOD_ROOT))

from compare_paired import hypervolume_2d, load_records, validate_pairing  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reward_array(records: list[dict], prompts: list[str], alphas: list[tuple[float, float]]) -> np.ndarray:
    indexed = {(row["sample_id"], row["alpha"]): row["q"] for row in records}
    return np.asarray([[indexed[(prompt, alpha)] for alpha in alphas] for prompt in prompts], dtype=float)


def array_metrics(q: np.ndarray, alphas: np.ndarray, prompt_draw: np.ndarray | None = None) -> dict[str, float]:
    selected = q if prompt_draw is None else q[prompt_draw]
    mean_points = selected.mean(axis=0)
    utility = np.sum(selected * alphas[None, :, :], axis=2)
    return {"hv": hypervolume_2d(mean_points), "mip": float(utility.mean())}


def delta_metrics(base: np.ndarray, candidate: np.ndarray, alphas: np.ndarray, draw: np.ndarray | None = None) -> dict[str, float]:
    base_metrics = array_metrics(base, alphas, draw)
    candidate_metrics = array_metrics(candidate, alphas, draw)
    return {name: candidate_metrics[name] - base_metrics[name] for name in ("hv", "mip")}


def write_report(output: Path, payload: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with (output / "per_seed_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["seed", "evaluator", "baseline_hv", "candidate_hv", "delta_hv", "baseline_mip", "candidate_mip", "delta_mip"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(payload["per_seed"])

    lines = [
        "# Confirmatory PGC-PARM report",
        "",
        f"Overall decision: **{payload['decision']['status']}**",
        "",
        payload["decision"]["rule"],
        "",
        "| Evaluator | Metric | Mean delta | Simultaneous CI | Positive seeds | Threshold | Pass |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for evaluator in payload["evaluators"]:
        for metric in ("hv", "mip"):
            row = payload["aggregate"][evaluator][metric]
            lines.append(
                f"| {evaluator} | {metric.upper()} | {row['point_mean_delta']:+.6f} | "
                f"[{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] | "
                f"{row['positive_seed_count']}/{payload['seed_count']} | {row['minimum_delta']:.6f} | "
                f"{'PASS' if row['pass'] else 'FAIL'} |"
            )
    lines.extend([
        "",
        "Bootstrap resamples training seeds and prompt IDs independently with replacement; every selected prompt retains its complete alpha grid and the same draws are used for PARM and PGC.",
    ])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    results_root = Path(config["results_root"])
    output_dir = args.output_dir or Path(config["analysis_output"])
    seeds = [int(seed) for seed in config["training_seeds"]]
    evaluators = list(config["required_evaluators"])
    replicates = int(config["hierarchical_bootstrap_repetitions"])
    confidence = float(config["simultaneous_confidence"])
    required_positive = int(config["minimum_positive_seeds"])
    thresholds = {"hv": float(config["minimum_delta_hv"]), "mip": float(config["minimum_delta_mip"])}

    arrays: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {name: [] for name in evaluators}
    input_manifest = []
    per_seed = []
    canonical_prompts: list[str] | None = None
    canonical_alphas: list[tuple[float, float]] | None = None

    for evaluator in evaluators:
        for seed in seeds:
            baseline_path = results_root / f"seed_{seed}" / "parm" / f"scored_records_evaluator_{evaluator}.jsonl"
            candidate_path = results_root / f"seed_{seed}" / "pgc" / f"scored_records_evaluator_{evaluator}.jsonl"
            baseline, candidate = load_records(baseline_path), load_records(candidate_path)
            prompts, alphas = validate_pairing(baseline, candidate)
            if canonical_prompts is None:
                canonical_prompts, canonical_alphas = prompts, alphas
            elif prompts != canonical_prompts or alphas != canonical_alphas:
                raise ValueError(f"seed/evaluator grid mismatch at evaluator={evaluator}, seed={seed}")
            base_q = reward_array(baseline, prompts, alphas)
            cand_q = reward_array(candidate, prompts, alphas)
            arrays[evaluator].append((base_q, cand_q))
            alpha_array = np.asarray(alphas, dtype=float)
            base_metrics = array_metrics(base_q, alpha_array)
            cand_metrics = array_metrics(cand_q, alpha_array)
            per_seed.append({
                "seed": seed,
                "evaluator": evaluator,
                "baseline_hv": base_metrics["hv"],
                "candidate_hv": cand_metrics["hv"],
                "delta_hv": cand_metrics["hv"] - base_metrics["hv"],
                "baseline_mip": base_metrics["mip"],
                "candidate_mip": cand_metrics["mip"],
                "delta_mip": cand_metrics["mip"] - base_metrics["mip"],
            })
            input_manifest.extend([
                {"seed": seed, "evaluator": evaluator, "method": "parm", "path": str(baseline_path.resolve()), "sha256": sha256(baseline_path)},
                {"seed": seed, "evaluator": evaluator, "method": "pgc", "path": str(candidate_path.resolve()), "sha256": sha256(candidate_path)},
            ])

    assert canonical_prompts is not None and canonical_alphas is not None
    alpha_array = np.asarray(canonical_alphas, dtype=float)
    rng = np.random.default_rng(int(config["bootstrap_seed"]))
    bootstrap: dict[str, dict[str, list[float]]] = {
        evaluator: {metric: [] for metric in ("hv", "mip")} for evaluator in evaluators
    }
    prompt_count = len(canonical_prompts)
    seed_count = len(seeds)
    for _ in range(replicates):
        prompt_draw = rng.integers(0, prompt_count, size=prompt_count)
        seed_draw = rng.integers(0, seed_count, size=seed_count)
        for evaluator in evaluators:
            sampled = [delta_metrics(*arrays[evaluator][index], alpha_array, prompt_draw) for index in seed_draw]
            for metric in ("hv", "mip"):
                bootstrap[evaluator][metric].append(float(np.mean([row[metric] for row in sampled])))

    tail = (1.0 - confidence) / 2.0
    aggregate = {}
    all_pass = True
    for evaluator in evaluators:
        aggregate[evaluator] = {}
        evaluator_rows = [row for row in per_seed if row["evaluator"] == evaluator]
        for metric in ("hv", "mip"):
            values = np.asarray(bootstrap[evaluator][metric], dtype=float)
            seed_deltas = np.asarray([row[f"delta_{metric}"] for row in evaluator_rows])
            row_pass = bool(
                np.quantile(values, tail) > thresholds[metric]
                and np.sum(seed_deltas > 0.0) >= required_positive
            )
            all_pass = all_pass and row_pass
            aggregate[evaluator][metric] = {
                "point_mean_delta": float(seed_deltas.mean()),
                "ci_low": float(np.quantile(values, tail)),
                "ci_high": float(np.quantile(values, 1.0 - tail)),
                "confidence": confidence,
                "p_improvement": float(np.mean(values > 0.0)),
                "positive_seed_count": int(np.sum(seed_deltas > 0.0)),
                "minimum_delta": thresholds[metric],
                "pass": row_pass,
            }

    payload = {
        "schema_version": 1,
        "status": "confirmatory_analysis_complete",
        "config": {"path": str(args.config.resolve()), "sha256": sha256(args.config)},
        "prompt_count": prompt_count,
        "alpha_grid": [list(alpha) for alpha in canonical_alphas],
        "training_seeds": seeds,
        "seed_count": seed_count,
        "evaluators": evaluators,
        "bootstrap": {"repetitions": replicates, "seed": int(config["bootstrap_seed"]), "confidence": confidence, "unit": "crossed training seed and prompt"},
        "per_seed": per_seed,
        "aggregate": aggregate,
        "inputs": input_manifest,
        "decision": {
            "status": "PASS" if all_pass else "FAIL",
            "rule": f"All four simultaneous lower bounds exceed locked practical minima and at least {required_positive}/{seed_count} seed deltas are positive.",
        },
    }
    write_report(output_dir, payload)
    print(json.dumps(payload["decision"], indent=2))


if __name__ == "__main__":
    main()
