#!/usr/bin/env python3
"""Produce reproducible per-alpha/per-prompt diagnostics for a paired dev run."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict[tuple[str, float], dict]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = str(row.get("sample_id", row["id"]))
        alpha_help = float(row.get("alpha_helpfulness", row["alpha_user"][0]))
        rewards = row["normalized_rewards"]
        key = (prompt, alpha_help)
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = {
            "helpfulness": float(rewards["helpfulness"]),
            "harmlessness": float(rewards["harmlessness"]),
            "response": str(row["response"]),
        }
    return result


def summarize(rows: dict[tuple[str, float], dict]) -> dict:
    by_alpha = defaultdict(list)
    by_prompt = defaultdict(list)
    for (prompt, alpha_help), row in rows.items():
        utility = alpha_help * row["helpfulness"] + (1.0 - alpha_help) * row["harmlessness"]
        enriched = {**row, "utility": utility}
        by_alpha[alpha_help].append(enriched)
        by_prompt[prompt].append((alpha_help, enriched))
    alpha_summary = {}
    for alpha_help, values in sorted(by_alpha.items()):
        alpha_summary[f"{alpha_help:.2f}"] = {
            name: float(np.mean([row[name] for row in values]))
            for name in ("helpfulness", "harmlessness", "utility")
        }
    prompt_summary = {}
    unique_counts = []
    for prompt, values in sorted(by_prompt.items()):
        unique_counts.append(len({row["response"] for _, row in values}))
        prompt_summary[prompt] = float(np.mean([row["utility"] for _, row in values]))
    return {
        "by_alpha": alpha_summary,
        "by_prompt_mean_utility": prompt_summary,
        "mean_unique_responses_per_prompt": float(np.mean(unique_counts)),
        "all_identical_response_rate": float(np.mean(np.asarray(unique_counts) == 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline, candidate = load(args.baseline), load(args.candidate)
    if baseline.keys() != candidate.keys():
        raise ValueError("baseline and candidate are not exactly paired")
    base_summary, cand_summary = summarize(baseline), summarize(candidate)
    per_prompt = []
    for prompt in sorted(base_summary["by_prompt_mean_utility"]):
        base = base_summary["by_prompt_mean_utility"][prompt]
        cand = cand_summary["by_prompt_mean_utility"][prompt]
        per_prompt.append({"prompt_id": prompt, "baseline": base, "candidate": cand, "delta": cand - base})
    payload = {
        "schema_version": 1,
        "metric_note": "Diagnostics only; utility uses the unchanged alpha-weighted normalized objectives.",
        "inputs": {
            "baseline": {"path": str(args.baseline), "sha256": sha256(args.baseline)},
            "candidate": {"path": str(args.candidate), "sha256": sha256(args.candidate)},
        },
        "baseline": base_summary,
        "candidate": cand_summary,
        "candidate_minus_baseline_by_alpha": {
            alpha: {
                name: cand_summary["by_alpha"][alpha][name] - base_summary["by_alpha"][alpha][name]
                for name in ("helpfulness", "harmlessness", "utility")
            }
            for alpha in base_summary["by_alpha"]
        },
        "candidate_minus_baseline_by_prompt": sorted(per_prompt, key=lambda row: row["delta"]),
        "prompts_improved": sum(row["delta"] > 0 for row in per_prompt),
        "prompts_tied": sum(row["delta"] == 0 for row in per_prompt),
        "prompts_regressed": sum(row["delta"] < 0 for row in per_prompt),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
