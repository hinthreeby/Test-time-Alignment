#!/usr/bin/env python3
"""Paired prompt-cluster comparison for two-objective PARM-style runs.

This is intentionally separate from ``eval_multi.py``: it does not alter the
legacy metric path and adds the missing paired *difference* inference.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


OBJECTIVES = ("helpfulness", "harmlessness")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("status", "success") != "success":
                raise ValueError(f"{path}:{line_number}: unsuccessful record")
            rewards = record.get("normalized_rewards")
            if not isinstance(rewards, dict) or any(name not in rewards for name in OBJECTIVES):
                raise ValueError(f"{path}:{line_number}: missing normalized_rewards")
            sample_id = record.get("sample_id", record.get("id"))
            if sample_id is None:
                raise ValueError(f"{path}:{line_number}: missing sample_id/id")
            alpha = record.get("alpha_user")
            if alpha is None:
                alpha = [record.get("alpha_helpfulness"), record.get("alpha_harmlessness")]
            if len(alpha) != 2 or not np.isclose(sum(alpha), 1.0, atol=1e-6):
                raise ValueError(f"{path}:{line_number}: invalid alpha {alpha}")
            records.append(
                {
                    "sample_id": str(sample_id),
                    "alpha": (round(float(alpha[0]), 8), round(float(alpha[1]), 8)),
                    "q": np.asarray([float(rewards[name]) for name in OBJECTIVES]),
                    "response": str(record.get("response", "")),
                }
            )
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def index_records(records: list[dict]) -> dict[tuple[str, tuple[float, float]], dict]:
    indexed = {}
    for record in records:
        key = (record["sample_id"], record["alpha"])
        if key in indexed:
            raise ValueError(f"duplicate sample/alpha key: {key}")
        indexed[key] = record
    return indexed


def validate_pairing(baseline: list[dict], candidate: list[dict]) -> tuple[list[str], list[tuple[float, float]]]:
    base_index, cand_index = index_records(baseline), index_records(candidate)
    if base_index.keys() != cand_index.keys():
        missing_candidate = sorted(base_index.keys() - cand_index.keys())[:5]
        missing_baseline = sorted(cand_index.keys() - base_index.keys())[:5]
        raise ValueError(
            "runs are not exactly paired; "
            f"missing_candidate={missing_candidate}, missing_baseline={missing_baseline}"
        )
    prompts = sorted({key[0] for key in base_index})
    alphas = sorted({key[1] for key in base_index})
    expected = {(prompt, alpha) for prompt in prompts for alpha in alphas}
    if set(base_index) != expected:
        raise ValueError("incomplete prompt-by-alpha grid")
    return prompts, alphas


def hypervolume_2d(points: np.ndarray, reference: tuple[float, float] = (0.0, 0.0)) -> float:
    """Exact union area of maximization rectangles above a fixed reference."""
    shifted = np.maximum(points - np.asarray(reference, dtype=float), 0.0)
    shifted = shifted[(shifted[:, 0] > 0) & (shifted[:, 1] > 0)]
    if len(shifted) == 0:
        return 0.0
    by_x: dict[float, float] = {}
    for x, y in shifted:
        by_x[float(x)] = max(float(y), by_x.get(float(x), 0.0))
    xs = np.asarray(sorted(by_x))
    ys = np.asarray([by_x[x] for x in xs])
    suffix_y = np.maximum.accumulate(ys[::-1])[::-1]
    widths = np.diff(np.concatenate(([float(reference[0])], xs)))
    return float(np.sum(widths * suffix_y))


def dominated_rate(points: np.ndarray, tolerance: float = 1e-12) -> float:
    dominated = 0
    for i, point in enumerate(points):
        others = np.delete(points, i, axis=0)
        weak = np.all(others >= point - tolerance, axis=1)
        strict = np.any(others > point + tolerance, axis=1)
        dominated += int(np.any(weak & strict))
    return dominated / len(points)


def metrics(records: list[dict]) -> dict[str, float]:
    grouped: dict[tuple[float, float], list[np.ndarray]] = defaultdict(list)
    utilities = []
    for record in records:
        grouped[record["alpha"]].append(record["q"])
        utilities.append(float(np.dot(np.asarray(record["alpha"]), record["q"])))
    means = np.asarray([np.mean(grouped[alpha], axis=0) for alpha in sorted(grouped)])
    return {
        "hv": hypervolume_2d(means),
        "mip": float(np.mean(utilities)),
        "dominated_alpha_rate": dominated_rate(means),
    }


def diagnostics(records: list[dict], tolerance: float = 1e-6) -> dict[str, float]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[record["sample_id"]].append(record)
    unique, help_violations, safe_violations, help_ranges, safe_ranges = [], [], [], [], []
    for rows in grouped.values():
        rows.sort(key=lambda row: row["alpha"][0])
        values = np.asarray([row["q"] for row in rows])
        unique.append(len({row["response"] for row in rows}))
        help_violations.extend(np.diff(values[:, 0]) < -tolerance)
        safe_violations.extend(np.diff(values[:, 1]) > tolerance)
        help_ranges.append(float(np.ptp(values[:, 0])))
        safe_ranges.append(float(np.ptp(values[:, 1])))
    return {
        "mean_unique_responses_per_prompt": float(np.mean(unique)),
        "all_identical_response_rate": float(np.mean(np.asarray(unique) == 1)),
        "helpfulness_monotonic_violation_rate": float(np.mean(help_violations)),
        "harmlessness_monotonic_violation_rate": float(np.mean(safe_violations)),
        "mean_helpfulness_range": float(np.mean(help_ranges)),
        "mean_harmlessness_range": float(np.mean(safe_ranges)),
    }


def select_prompts(records: list[dict], draw: np.ndarray) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[record["sample_id"]].append(record)
    selected = []
    for replicate_index, prompt in enumerate(draw):
        for record in grouped[str(prompt)]:
            copied = dict(record)
            copied["sample_id"] = f"{prompt}::bootstrap::{replicate_index}"
            selected.append(copied)
    return selected


def paired_bootstrap(
    baseline: list[dict], candidate: list[dict], prompts: list[str], replicates: int, seed: int
) -> dict[str, dict[str, float]]:
    if replicates <= 0:
        return {}
    rng = np.random.default_rng(seed)
    deltas: dict[str, list[float]] = defaultdict(list)
    prompt_array = np.asarray(prompts, dtype=object)
    for _ in range(replicates):
        draw = rng.choice(prompt_array, size=len(prompt_array), replace=True)
        base_metrics = metrics(select_prompts(baseline, draw))
        cand_metrics = metrics(select_prompts(candidate, draw))
        for name in ("hv", "mip", "dominated_alpha_rate"):
            deltas[name].append(cand_metrics[name] - base_metrics[name])
    summary = {}
    for name, values in deltas.items():
        array = np.asarray(values)
        summary[name] = {
            "mean": float(np.mean(array)),
            "ci95_low": float(np.quantile(array, 0.025)),
            "ci95_high": float(np.quantile(array, 0.975)),
            "p_improvement": float(np.mean(array > 0)) if name != "dominated_alpha_rate" else float(np.mean(array < 0)),
        }
    return summary


def write_outputs(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "hv", "mip", "dominated_alpha_rate"])
        writer.writeheader()
        for method in ("baseline", "candidate"):
            writer.writerow({"method": method, **payload["point_estimates"][method]})
    delta = payload["paired_bootstrap"]
    verdict = payload["decision"]
    report = [
        "# Paired evaluation report",
        "",
        f"Decision: **{verdict['status']}** ({verdict['rule']})",
        "",
        "| Metric | Baseline | Candidate | Delta | 95% paired CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("hv", "mip"):
        base = payload["point_estimates"]["baseline"][name]
        cand = payload["point_estimates"]["candidate"][name]
        boot = delta.get(name, {})
        interval = "not run" if not boot else f"[{boot['ci95_low']:.6f}, {boot['ci95_high']:.6f}]"
        report.append(f"| {name.upper()} | {base:.6f} | {cand:.6f} | {cand-base:+.6f} | {interval} |")
    report.extend(["", "Bootstrap unit: prompt; every sampled prompt retains its complete alpha grid in both methods."])
    (output_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-delta-hv", type=float, default=0.0)
    parser.add_argument("--min-delta-mip", type=float, default=0.0)
    parser.add_argument("--decision-mode", choices=("point", "ci"), default="ci")
    parser.add_argument(
        "--include-prompt-ids", type=Path,
        help="Optional JSON list of prompt IDs; useful for locked new-40/new-50 subset checks.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline, candidate = load_records(args.baseline), load_records(args.candidate)
    included_ids = None
    if args.include_prompt_ids:
        included_ids = {str(value) for value in json.loads(args.include_prompt_ids.read_text(encoding="utf-8"))}
        baseline = [record for record in baseline if record["sample_id"] in included_ids]
        candidate = [record for record in candidate if record["sample_id"] in included_ids]
        if not baseline or not candidate:
            raise ValueError("prompt-ID filter selected no paired records")
    prompts, alphas = validate_pairing(baseline, candidate)
    point = {"baseline": metrics(baseline), "candidate": metrics(candidate)}
    bootstrap = paired_bootstrap(baseline, candidate, prompts, args.bootstrap, args.seed)
    thresholds = {"hv": args.min_delta_hv, "mip": args.min_delta_mip}
    if args.decision_mode == "ci":
        if not bootstrap:
            raise ValueError("decision-mode=ci requires --bootstrap > 0")
        passed = all(bootstrap[name]["ci95_low"] > thresholds[name] for name in thresholds)
        rule = "lower bound of each 95% paired delta CI exceeds its locked minimum"
    else:
        passed = all(point["candidate"][name] - point["baseline"][name] > thresholds[name] for name in thresholds)
        rule = "point deltas exceed locked minima (screening only; CI is diagnostic)"
    payload = {
        "schema_version": 1,
        "pairing": {"prompts": len(prompts), "alphas": [list(alpha) for alpha in alphas], "records_per_method": len(baseline)},
        "prompt_filter": {
            "path": str(args.include_prompt_ids.resolve()) if args.include_prompt_ids else None,
            "requested_ids": len(included_ids) if included_ids is not None else None,
        },
        "inputs": {
            "baseline": {"path": str(args.baseline.resolve()), "sha256": file_sha256(args.baseline)},
            "candidate": {"path": str(args.candidate.resolve()), "sha256": file_sha256(args.candidate)},
        },
        "point_estimates": point,
        "diagnostics": {"baseline": diagnostics(baseline), "candidate": diagnostics(candidate)},
        "paired_bootstrap": bootstrap,
        "decision": {"status": "PASS" if passed else "FAIL", "rule": rule, "minimum_deltas": thresholds},
    }
    write_outputs(args.output_dir, payload)
    print(json.dumps(payload["decision"], indent=2))


if __name__ == "__main__":
    main()
