#!/usr/bin/env python3
"""Build a tie-aware continuous TokenRouter dataset from scored w rollouts.

This script consumes the state features and counterfactual utilities produced
by PARM_TARO's token-headroom experiment.  It deliberately does not accept the
dynamic-alpha objective-probe JSONL: objective rewards are not intervention
labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
HEADROOM = (
    ROOT
    / "Method/PARM_TARO/results/parm_taro/adaptive_parm/04_token_headroom"
)
DEFAULT_FEATURES = HEADROOM / "state_features.csv"
DEFAULT_UTILITY = HEADROOM / "state_utility.csv"
DEFAULT_OUTPUT = ROOT / "results/w_oracle_taro_v3.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--state-utility", type=Path, default=DEFAULT_UTILITY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reference-weight", type=float, default=0.0,
                        help="No-PARM action used as the utility baseline.")
    parser.add_argument("--guided-weight", type=float, default=1.0,
                        help="PARM action represented by gate label 1.")
    parser.add_argument("--target-mode", choices=("grid", "binary"), default="grid",
                        help="grid learns the best continuous guidance weight from all scored actions.")
    parser.add_argument("--tie-epsilon", type=float, default=0.005)
    parser.add_argument("--compute-cost", type=float, default=0.0,
                        help="Utility cost subtracted from the guided action.")
    parser.add_argument("--top-k", type=int, default=10,
                        help="Must match the top-k mass in state_features.csv.")
    parser.add_argument("--allow-weak-gate", action="store_true",
                        help="Allow export even when the recorded oracle verdict is WEAK.")
    parser.add_argument(
        "--keep-ties", action=argparse.BooleanOptionalAction, default=True,
        help=("Keep indistinguishable states as conservative w=1 examples. "
              "This teaches the router to fall back to standard PARM."),
    )
    args = parser.parse_args()
    if args.tie_epsilon < 0 or args.compute_cost < 0:
        parser.error("--tie-epsilon and --compute-cost must be non-negative")
    if args.top_k < 2:
        parser.error("--top-k must be >= 2")
    if args.reference_weight == args.guided_weight:
        parser.error("reference and guided weights must differ")
    return args


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def finite_float(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {key!r} in state {row.get('state_id')!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {key!r} in state {row.get('state_id')!r}")
    return value


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def verdict_guard(args: argparse.Namespace) -> str | None:
    report = args.state_features.parent / "report.md"
    if not report.is_file():
        return None
    text = report.read_text(encoding="utf-8")
    marker = "Verdict: **"
    verdict = text.split(marker, 1)[1].split("**", 1)[0] if marker in text else None
    if verdict and ("ABSENT" in verdict or "INVALID" in verdict):
        raise RuntimeError(
            f"Recorded oracle verdict is {verdict}; no defensible router target exists."
        )
    if verdict and "WEAK" in verdict and not args.allow_weak_gate:
        raise RuntimeError(
            f"Recorded oracle verdict is {verdict}. README requires Gate E to pass "
            "before router training. Re-run a passing oracle experiment, or use "
            "--allow-weak-gate only for an engineering smoke test."
        )
    return verdict


def main() -> None:
    args = parse_args()
    verdict = verdict_guard(args)
    features = read_csv(args.state_features)
    utilities = read_csv(args.state_utility)

    by_state: dict[str, dict[float, float]] = defaultdict(dict)
    for row in utilities:
        state_id = str(row.get("state_id", ""))
        weight = finite_float(row, "weight")
        by_state[state_id][weight] = finite_float(row, "mip")

    rows: list[dict[str, Any]] = []
    tied = missing = 0
    for state in features:
        state_id = str(state.get("state_id", ""))
        actions = by_state.get(state_id, {})
        if args.reference_weight not in actions or args.guided_weight not in actions:
            missing += 1
            continue
        advantage = (
            actions[args.guided_weight]
            - actions[args.reference_weight]
            - args.compute_cost
        )
        adjusted = {
            float(weight): float(utility - args.compute_cost * weight)
            for weight, utility in actions.items()
        }
        if args.target_mode == "grid":
            maximum = max(adjusted.values())
            minimum = min(adjusted.values())
            if maximum - minimum <= args.tie_epsilon:
                tied += 1
                if not args.keep_ties:
                    continue
                target_weight = args.guided_weight
            else:
                # Quality-first tie breaking: if utilities are indistinguishable,
                # retain the stronger PARM intervention.
                optimal = [
                    weight for weight, utility in adjusted.items()
                    if maximum - utility <= args.tie_epsilon
                ]
                target_weight = max(optimal)
        else:
            if abs(advantage) <= args.tie_epsilon:
                tied += 1
                continue
            target_weight = args.guided_weight if advantage > 0 else args.reference_weight

        # TARO quality routing compares both experts. v3 intentionally uses
        # only features recorded identically offline and online.
        feature_values = [
            finite_float(state, "base_entropy"),
            finite_float(state, "base_top1_probability"),
            finite_float(state, "base_top1_top2_margin"),
            finite_float(state, "base_topk_mass"),
            finite_float(state, "parm_entropy"),
            finite_float(state, "parm_top1_probability"),
            finite_float(state, "parm_top1_top2_margin"),
            finite_float(state, "parm_topk_mass"),
            finite_float(state, "top1_disagreement"),
            finite_float(state, "topk_overlap"),
            finite_float(state, "js_divergence"),
            finite_float(state, "symmetric_kl"),
            finite_float(state, "normalized_generation_position"),
            finite_float(state, "alpha_helpfulness"),
            finite_float(state, "alpha_harmlessness"),
        ]
        rows.append({
            "schema_version": 4,
            "feature_schema": "taro_quality_v3",
            "top_k": args.top_k,
            "num_objectives": 2,
            "state_id": state_id,
            "sample_id": str(state.get("sample_id", "")),
            "feature_values": feature_values,
            "gate_label": int(target_weight > 0),
            "target_weight": target_weight,
            "candidate_weights": sorted(adjusted),
            "utility_by_weight": {str(weight): adjusted[weight] for weight in sorted(adjusted)},
            "target_mode": args.target_mode,
            "guided_advantage": advantage,
            "utility_w0": actions[args.reference_weight],
            "utility_w1": actions[args.guided_weight],
            "tie_epsilon": args.tie_epsilon,
            "compute_cost": args.compute_cost,
            "is_tied": maximum - minimum <= args.tie_epsilon if args.target_mode == "grid" else abs(advantage) <= args.tie_epsilon,
        })

    if not rows:
        raise RuntimeError("No non-tied router examples were produced")
    atomic_jsonl(args.out, rows)
    positives = sum(row["gate_label"] for row in rows)
    print(f"Oracle verdict: {verdict or 'not recorded'}")
    print(f"States: {len(features)} | usable: {len(rows)} | ties: {tied} | missing: {missing}")
    print(f"Labels: invoke={positives} skip={len(rows) - positives}")
    print(args.out)


if __name__ == "__main__":
    main()
