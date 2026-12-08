#!/usr/bin/env python3
"""Create an auditable, prompt-only subset from a JSON/JSONL split."""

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
    return [row for row in rows if isinstance(row, dict) and str(row.get("prompt", "")).strip()]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = read_records(args.source)
    unique = []
    seen = set()
    for source_index, row in enumerate(rows):
        prompt = str(row["prompt"]).strip()
        if prompt in seen:
            continue
        seen.add(prompt)
        unique.append({
            "id": str(row.get("sample_id", row.get("id", source_index))),
            "sample_id": str(row.get("sample_id", row.get("id", source_index))),
            "source_index": source_index,
            "prompt": prompt,
        })
    if args.count <= 0 or args.count > len(unique):
        raise ValueError(f"count must be in [1, {len(unique)}]")
    chosen = random.Random(args.seed).sample(unique, args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(chosen, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "source": str(args.source.resolve()),
        "source_sha256": digest(args.source),
        "population_records": len(rows),
        "population_unique_prompts": len(unique),
        "selected": len(chosen),
        "seed": args.seed,
        "selection": "deduplicate in source order, then random.Random(seed).sample",
        "output": str(args.output.resolve()),
        "output_sha256": digest(args.output),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
