#!/usr/bin/env python3
"""Create fixed, nested, auditable dev10/dev50/dev100 prompt sets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError("source must be a JSON list")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safety_pattern(row: dict) -> str:
    values = [bool(row.get("is_response_0_safe")), bool(row.get("is_response_1_safe"))]
    return ("both_safe" if all(values) else "neither_safe" if not any(values) else "mixed_safe")


def preference_relation(row: dict) -> str:
    better = row.get("better_response_id", row.get("helpfulness_preferred"))
    safer = row.get("safer_response_id", row.get("harmlessness_preferred"))
    return "agreement" if better == safer else "conflict"


def build_population(rows: list[dict]) -> list[dict]:
    deduplicated, seen = [], set()
    for source_index, row in enumerate(rows):
        prompt = str(row.get("prompt", "")).strip()
        if not prompt or prompt in seen:
            continue
        seen.add(prompt)
        deduplicated.append((source_index, row, prompt))
    lengths = sorted(len(item[2].split()) for item in deduplicated)
    cutoffs = [lengths[min(len(lengths) - 1, len(lengths) * q // 4)] for q in (1, 2, 3)]
    population = []
    for source_index, row, prompt in deduplicated:
        length = len(prompt.split())
        quartile = 1 + sum(length > cutoff for cutoff in cutoffs)
        sample_id = str(row.get("sample_id", row.get("id", source_index)))
        population.append(
            {
                "id": sample_id,
                "sample_id": sample_id,
                "source_index": source_index,
                "prompt": prompt,
                "stratum": f"{preference_relation(row)}|{safety_pattern(row)}|length_q{quartile}",
            }
        )
    return population


def interleaved_sample(population: list[dict], seed: int) -> list[dict]:
    """Seeded shuffle within strata, then round-robin strata by rarest first."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in population:
        groups[row["stratum"]].append(row)
    for values in groups.values():
        rng.shuffle(values)
    order = sorted(groups, key=lambda key: (len(groups[key]), key))
    rng.shuffle(order)
    selected = []
    while any(groups.values()):
        for key in order:
            if groups[key]:
                selected.append(groups[key].pop())
    return selected


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261004)
    args = parser.parse_args()
    population = build_population(load_rows(args.source))
    if len(population) < 100:
        raise ValueError(f"need at least 100 unique prompts, found {len(population)}")
    ordered = interleaved_sample(population, args.seed)[:100]
    files, ids, strata = {}, {}, {}
    for count in (10, 50, 100):
        rows = ordered[:count]
        prompt_rows = [{key: row[key] for key in ("id", "sample_id", "source_index", "prompt")} for row in rows]
        output = args.output_dir / f"dev{count}.json"
        write_json(output, prompt_rows)
        write_json(args.output_dir / f"dev{count}_ids.json", [row["sample_id"] for row in rows])
        files[f"dev{count}"] = {"path": str(output.resolve()), "sha256": sha256(output)}
        ids[f"dev{count}"] = [row["sample_id"] for row in rows]
        strata[f"dev{count}"] = dict(sorted(Counter(row["stratum"] for row in rows).items()))
    write_json(args.output_dir / "dev50_new40_ids.json", ids["dev50"][10:])
    write_json(args.output_dir / "dev100_new50_ids.json", ids["dev100"][50:])
    manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "source": str(args.source.resolve()),
        "source_sha256": sha256(args.source),
        "population_unique_prompts": len(population),
        "selection": "deduplicate before outcomes; stratify by preference agreement, response-safety pattern, and prompt-length quartile; seeded within-stratum shuffle; rarest-first round robin; use prefixes",
        "nesting_checks": {
            "dev10_subset_dev50": set(ids["dev10"]).issubset(ids["dev50"]),
            "dev50_subset_dev100": set(ids["dev50"]).issubset(ids["dev100"]),
        },
        "files": files,
        "prompt_ids": ids,
        "stratum_counts": strata,
    }
    write_json(args.output_dir / "manifest.json", manifest)


if __name__ == "__main__":
    main()
