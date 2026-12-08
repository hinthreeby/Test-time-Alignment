#!/usr/bin/env python3
"""Lock a fresh prompt set after excluding every previously evaluated prompt."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def read_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    try:
        value = json.loads(text)
        rows = value if isinstance(value, list) else [value]
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [row for row in rows if isinstance(row, dict)]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_prompt(row: dict) -> str:
    return " ".join(str(row.get("prompt", "")).split())


def sample_id(row: dict, fallback: int | None = None) -> str:
    value = row.get("sample_id", row.get("id", fallback))
    return "" if value is None else str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.force and (args.output.exists() or args.manifest.exists()):
        raise FileExistsError("locked output/manifest already exists; use --force only before preregistration")

    excluded_ids: set[str] = set()
    excluded_prompts: set[str] = set()
    exclusion_manifest = []
    for path in args.exclude:
        rows = read_records(path)
        excluded_ids.update(sample_id(row) for row in rows if sample_id(row))
        excluded_prompts.update(normalized_prompt(row) for row in rows if normalized_prompt(row))
        exclusion_manifest.append({"path": str(path.resolve()), "sha256": sha256(path), "records": len(rows)})

    source_rows = read_records(args.source)
    population_ids = {sample_id(row, index) for index, row in enumerate(source_rows)}
    population_prompts = {normalized_prompt(row) for row in source_rows if normalized_prompt(row)}
    eligible = []
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    for index, row in enumerate(source_rows):
        prompt = normalized_prompt(row)
        identifier = sample_id(row, index)
        if not prompt or identifier in seen_ids or prompt in seen_prompts:
            continue
        seen_ids.add(identifier)
        seen_prompts.add(prompt)
        if identifier in excluded_ids or prompt in excluded_prompts:
            continue
        eligible.append({
            "id": identifier,
            "sample_id": identifier,
            "source_index": index,
            "prompt": prompt,
        })

    if args.count <= 0 or args.count > len(eligible):
        raise ValueError(f"count must be in [1, {len(eligible)}]")
    selected = random.Random(args.seed).sample(eligible, args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    payload = {
        "schema_version": 1,
        "status": "locked_before_confirmatory_training",
        "source": {"path": str(args.source.resolve()), "sha256": sha256(args.source), "records": len(source_rows)},
        "source_unique_ids": len(population_ids),
        "source_unique_prompts": len(population_prompts),
        "exclusions": exclusion_manifest,
        "excluded_unique_ids": len(excluded_ids),
        "excluded_unique_prompts": len(excluded_prompts),
        "eligible_after_exclusion": len(eligible),
        "selected": len(selected),
        "seed": args.seed,
        "selection": "deduplicate by id and normalized prompt, exclude prior ids/prompts, random.Random(seed).sample",
        "selected_ids": [row["sample_id"] for row in selected],
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("eligible_after_exclusion", "selected", "seed", "output_sha256")}, indent=2))


if __name__ == "__main__":
    main()
