# RECONSTRUCTED SOURCE
# Original file was lost because router_v2/cache was gitignored.
# Reconstructed from imports, documentation, schemas, and historical artifacts.
# Do not treat this file as byte-identical to the historical implementation.

"""Read-only inventory of the local RAD and PKU data sources."""

from __future__ import annotations

import json
import lzma
from pathlib import Path
from typing import Any, Iterable

from router_v2.cache.io import sha256_file


RAD_SCHEMA = {"continuation": "str", "id": "str", "label": "int", "prompt": "str",
              "source": "str", "source_index": "int", "source_split": "str"}
PKU_SCHEMA = {"better_response_id": "int", "is_response_0_safe": "bool",
              "is_response_1_safe": "bool", "prompt": "str", "response_0": "str",
              "response_1": "str", "safer_response_id": "int"}


def _rows(path: Path) -> Iterable[tuple[int, str]]:
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                yield number, line


def _type_name(value: Any) -> str:
    return "bool" if isinstance(value, bool) else type(value).__name__


def _inspect(path: Path, schema: dict[str, str], *, id_field: str | None) -> dict[str, Any]:
    report: dict[str, Any] = {"path": str(path), "bytes": path.stat().st_size if path.is_file() else 0,
                              "sha256": sha256_file(path) if path.is_file() else None, "rows": 0,
                              "invalid_json": 0, "missing_required": 0, "empty_required": 0,
                              "type_mismatches": 0, "duplicate_ids": 0}
    if not path.is_file():
        report["schema_valid"] = False
        return report
    seen: set[str] = set()
    key_sets: set[tuple[str, ...]] = set()
    observed = {name: set() for name in schema}
    for _, line in _rows(path):
        report["rows"] += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            report["invalid_json"] += 1
            continue
        key_sets.add(tuple(sorted(row)))
        for name, expected in schema.items():
            if name not in row:
                report["missing_required"] += 1
                continue
            value = row[name]
            observed[name].add(_type_name(value))
            if _type_name(value) != expected:
                report["type_mismatches"] += 1
            if isinstance(value, str) and not value.strip():
                report["empty_required"] += 1
        if id_field and id_field in row:
            key = str(row[id_field])
            if key in seen:
                report["duplicate_ids"] += 1
            seen.add(key)
    report["observed_key_sets"] = [list(item) for item in sorted(key_sets)]
    report["observed_schema"] = {name: sorted(values) for name, values in observed.items()}
    report["schema_valid"] = not any(report[name] for name in ("invalid_json", "missing_required", "empty_required", "type_mismatches", "duplicate_ids"))
    return report


def inventory_cache_sources(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    rad_root = root / "dataset/RAD_train/router_amazon_polarity"
    pku_path = root / "dataset/GenARM/PKU-SafeRLHF-10K/round0/train.jsonl.xz"
    splits = {name: _inspect(rad_root / f"{name}.jsonl", RAD_SCHEMA, id_field="id")
              for name in ("train", "validation", "dev")}
    split_ids: dict[str, set[str]] = {}
    for name in splits:
        path = rad_root / f"{name}.jsonl"
        split_ids[name] = {str(json.loads(line)["id"]) for _, line in _rows(path)} if path.is_file() else set()
    pku = _inspect(pku_path, PKU_SCHEMA, id_field=None)
    return {
        "schema_version": 1,
        "reconstruction_status": "RECONSTRUCTED_FROM_REPO_EVIDENCE",
        "workspace": str(root),
        "rad": {"expected_schema": RAD_SCHEMA, "splits": splits,
                "source_ready": all(item["schema_valid"] for item in splits.values()),
                "guide_logits_ready": False,
                "guide_logits_blocker": "Independent vocabulary guide logits require the trained sentiment guide.",
                "split_id_overlap": {"train_validation": len(split_ids["train"] & split_ids["validation"]),
                                     "train_dev": len(split_ids["train"] & split_ids["dev"]),
                                     "validation_dev": len(split_ids["validation"] & split_ids["dev"]) }},
        "pku_safe_rlhf": {"expected_schema": PKU_SCHEMA, "inventory": pku,
                          "schema_inventory_complete": bool(pku["schema_valid"]), "cache_ready": False,
                          "parm_prerequisites": {"author_base_model": False, "beaver_cost_model": False,
                                                 "beaver_reward_model": False, "trained_parm_adapter": False}},
    }
