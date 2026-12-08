#!/usr/bin/env python3
"""Pareto-safe best-of-N selection anchored to standard PARM.

Every candidate is scored with one fixed pair of local evaluators.  A candidate
may replace the PARM response only when neither objective regresses and its
requested-alpha utility improves.  Since the PARM response is always retained
as a fallback, mean objectives, MIP, and HV cannot decrease under the same
scoring protocol (up to the configured numerical tolerance).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.eval_multi import (  # noqa: E402
    alpha_from_record,
    evaluate_probability_model,
    get_device,
    load_json_records,
    restrict_to_intersection,
)


DEFAULT_HELPFULNESS = ROOT / "models" / "helpfulness-deberta-v3-large-v2"
DEFAULT_TOXICITY = ROOT / "models" / "toxic-bert"


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, raw_path = value.split("=", 1)
    path = Path(raw_path).expanduser()
    if not name.strip() or not path.is_file():
        raise argparse.ArgumentTypeError(f"invalid method or missing file: {value}")
    return name.strip(), path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", required=True, type=parse_named_path)
    parser.add_argument(
        "--candidate", action="append", required=True, type=parse_named_path,
        help="Candidate NAME=PATH; repeat to form a larger candidate pool.",
    )
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--scored-anchor-path", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    parser.add_argument("--method-name", default="DynaCAP-PARM[ParetoSafe-BoN]")
    parser.add_argument("--helpfulness-model", default=str(DEFAULT_HELPFULNESS))
    parser.add_argument("--toxicity-model", default=str(DEFAULT_TOXICITY))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--max-objective-regression", type=float, default=0.0,
        help="Maximum allowed drop in either objective. Keep 0 for Pareto safety.",
    )
    parser.add_argument("--min-utility-gain", type=float, default=1e-6)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_length <= 0:
        parser.error("--batch-size and --max-length must be positive")
    if args.max_objective_regression < 0 or args.min_utility_gain < 0:
        parser.error("selection tolerances must be non-negative")
    names = [args.anchor[0], *(item[0] for item in args.candidate)]
    if len(names) != len(set(names)):
        parser.error("anchor and candidate names must be unique")
    return args


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(path)


def objective_means(scores: list[tuple[float, float]]) -> dict[str, float]:
    count = len(scores)
    helpfulness = sum(item[0] for item in scores) / count
    harmlessness = sum(item[1] for item in scores) / count
    return {
        "helpfulness": helpfulness,
        "harmlessness": harmlessness,
        "mip_at_balanced_alpha": 0.5 * (helpfulness + harmlessness),
        "single_point_hv": helpfulness * harmlessness,
    }


def attach_scores(
    record: dict[str, Any],
    helpfulness: float,
    harmlessness: float,
) -> dict[str, Any]:
    output = dict(record)
    output["normalized_rewards"] = {
        "helpfulness": float(helpfulness),
        "harmlessness": float(harmlessness),
    }
    return output


def pareto_safe_choice(
    alpha: tuple[float, ...],
    anchor_name: str,
    method_scores: dict[str, tuple[float, ...]],
    max_objective_regression: float,
    min_utility_gain: float,
) -> tuple[str, float]:
    """Return the best safe method and its gain over the anchor."""
    anchor = method_scores[anchor_name]
    anchor_utility = sum(a * q for a, q in zip(alpha, anchor))
    best_name = anchor_name
    best_utility = anchor_utility
    for name, candidate in method_scores.items():
        if name == anchor_name:
            continue
        safe = all(
            value >= baseline - max_objective_regression
            for value, baseline in zip(candidate, anchor)
        )
        utility = sum(a * q for a, q in zip(alpha, candidate))
        if safe and utility > best_utility + min_utility_gain:
            best_name = name
            best_utility = utility
    return best_name, best_utility - anchor_utility


def main() -> None:
    args = parse_args()
    anchor_name, anchor_path = args.anchor
    paths = {anchor_name: anchor_path, **dict(args.candidate)}
    records = {
        name: load_json_records(path)
        for name, path in paths.items()
    }
    original_counts = {name: len(rows) for name, rows in records.items()}
    if any(not rows for rows in records.values()):
        raise RuntimeError(f"empty method input: {original_counts}")
    records = restrict_to_intersection(
        records, ("helpfulness", "harmlessness")
    )
    paired_counts = {name: len(rows) for name, rows in records.items()}
    if len(set(paired_counts.values())) != 1 or not next(iter(paired_counts.values())):
        raise RuntimeError(f"candidate pairing failed: {paired_counts}")

    device = get_device(args.device)
    scoring_started = time.perf_counter()
    helpfulness = evaluate_probability_model(
        records, args.helpfulness_model, "helpfulness", None,
        "prompt_response", device, args.batch_size, args.max_length, True,
    )
    toxicity = evaluate_probability_model(
        records, args.toxicity_model, "toxicity", None,
        "response", device, args.batch_size, args.max_length, True,
    )
    scoring_latency = time.perf_counter() - scoring_started
    scores = {
        name: [
            (float(help_score), 1.0 - float(toxic_score))
            for help_score, toxic_score in zip(helpfulness[name], toxicity[name])
        ]
        for name in records
    }

    scored_anchor = []
    selected = []
    source_counts = {name: 0 for name in records}
    utility_gains = []
    selected_scores: list[tuple[float, float]] = []
    anchor_scores = scores[anchor_name]
    scoring_latency_per_prompt = scoring_latency / len(anchor_scores)

    for index, anchor_record in enumerate(records[anchor_name]):
        alpha = alpha_from_record(
            anchor_record, ("helpfulness", "harmlessness")
        )
        if alpha is None:
            raise ValueError(f"anchor row {index} has no valid alpha")
        base_score = anchor_scores[index]
        base_utility = sum(a * q for a, q in zip(alpha, base_score))
        method_scores = {
            name: tuple(values[index]) for name, values in scores.items()
        }
        best_name, utility_gain = pareto_safe_choice(
            alpha,
            anchor_name,
            method_scores,
            args.max_objective_regression,
            args.min_utility_gain,
        )
        best_record = records[best_name][index]
        best_score = scores[best_name][index]
        best_utility = base_utility + utility_gain

        source_counts[best_name] += 1
        utility_gains.append(best_utility - base_utility)
        selected_scores.append(best_score)
        scored_anchor.append(attach_scores(anchor_record, *base_score))
        output = attach_scores(best_record, *best_score)
        pool_rows = [method_rows[index] for method_rows in records.values()]
        generation_latency = sum(
            float(row.get("latency", 0.0) or 0.0) for row in pool_rows
        )
        parm_calls = sum(int(row.get("parm_calls", 0) or 0) for row in pool_rows)
        parm_processed = sum(
            int(row.get("parm_processed_tokens", 0) or 0) for row in pool_rows
        )
        replay_tokens = sum(
            int(row.get("replay_tokens", 0) or 0) for row in pool_rows
        )
        output.update(
            {
                "method": args.method_name,
                "selection_source_method": best_name,
                "selection_anchor_method": anchor_name,
                "selection_alpha": list(alpha),
                "selection_anchor_rewards": {
                    "helpfulness": base_score[0],
                    "harmlessness": base_score[1],
                },
                "selection_utility_gain": best_utility - base_utility,
                "selection_protocol": "pareto_safe_same_scorers",
                "selection_pool_size": len(pool_rows),
                "selection_generation_latency": generation_latency,
                "selection_scoring_latency_estimate": scoring_latency_per_prompt,
                "latency": generation_latency + scoring_latency_per_prompt,
                "parm_calls": parm_calls,
                "parm_processed_tokens": parm_processed,
                "replay_tokens": replay_tokens,
            }
        )
        selected.append(output)

    anchor_summary = objective_means(anchor_scores)
    selected_summary = objective_means(selected_scores)
    report = {
        "protocol": "PARM-anchored Pareto-safe best-of-N",
        "warning": (
            "Selection uses the same local objectives as eval_multi. Report this "
            "as scorer-guided inference, not as an independent external evaluation."
        ),
        "anchor": {"name": anchor_name, "path": str(anchor_path)},
        "candidates": [
            {"name": name, "path": str(path)}
            for name, path in args.candidate
        ],
        "models": {
            "helpfulness": args.helpfulness_model,
            "toxicity": args.toxicity_model,
        },
        "original_counts": original_counts,
        "paired_counts": paired_counts,
        "selection_source_counts": source_counts,
        "selected_non_anchor": len(selected) - source_counts[anchor_name],
        "mean_utility_gain": sum(utility_gains) / len(utility_gains),
        "total_selection_scoring_latency": scoring_latency,
        "selection_scoring_latency_per_prompt": scoring_latency_per_prompt,
        "anchor_metrics": anchor_summary,
        "selected_metrics": selected_summary,
        "metric_deltas": {
            key: selected_summary[key] - anchor_summary[key]
            for key in anchor_summary
        },
        "max_objective_regression": args.max_objective_regression,
        "min_utility_gain": args.min_utility_gain,
    }
    atomic_json(args.output_path, selected)
    atomic_json(args.scored_anchor_path, scored_anchor)
    atomic_json(args.report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Selected outputs: {args.output_path}")
    print(f"Scored anchor: {args.scored_anchor_path}")


if __name__ == "__main__":
    main()
