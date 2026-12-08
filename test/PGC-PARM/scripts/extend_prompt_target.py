#!/usr/bin/env python3
"""Extend an existing locked prompt list without replacing completed prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict) -> str:
    return str(row.get("sample_id", row.get("id", "")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--existing", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = json.loads(args.source.read_text(encoding="utf-8"))
    existing = json.loads(args.existing.read_text(encoding="utf-8"))
    if args.target < len(existing):
        raise ValueError(f"target {args.target} is smaller than existing {len(existing)}")

    used_ids = {key(row) for row in existing}
    used_prompts = {str(row.get("prompt", "")).strip() for row in existing}
    remaining = []
    seen_prompts = set(used_prompts)
    for index, row in enumerate(source):
        prompt = str(row.get("prompt", "")).strip()
        sample_id = str(row.get("sample_id", row.get("id", index)))
        if not prompt or prompt in seen_prompts or sample_id in used_ids:
            continue
        seen_prompts.add(prompt)
        remaining.append({
            "id": sample_id,
            "sample_id": sample_id,
            "source_index": index,
            "prompt": prompt,
        })

    needed = args.target - len(existing)
    if needed > len(remaining):
        raise ValueError(f"need {needed} new prompts but only {len(remaining)} are available")
    extended = existing + random.Random(args.seed).sample(remaining, needed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(extended, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.manifest.write_text(json.dumps({
        "schema_version": 1,
        "selection": "preserve existing locked prompts, then sample unseen unique prompts",
        "source": str(args.source.resolve()),
        "source_sha256": sha256(args.source),
        "existing": str(args.existing.resolve()),
        "existing_count": len(existing),
        "added_count": needed,
        "target_count": len(extended),
        "extension_seed": args.seed,
        "output_sha256": sha256(args.output),
        "sample_ids": [key(row) for row in extended],
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
