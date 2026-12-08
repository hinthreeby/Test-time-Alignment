from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
from typing import Any

from .config import ALPHAS, FULL_PROMPTS, OUT, PILOT_PROMPTS, ROOT, SEED, VALIDATION
from .core import assert_no_split_leakage, prompt_group_split
from .io_utils import atomic_json, atomic_jsonl, read_jsonl

def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()

def _hashes(path: Path) -> set[str]:
    if not path.is_file(): return set()
    try:
        if path.suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as handle: rows = list(csv.DictReader(handle))
        elif path.suffix == ".jsonl": rows = read_jsonl(path)
        else:
            value = json.loads(path.read_text()); rows = value if isinstance(value, list) else value.get("records", [])
    except Exception:
        return set()
    return {str(r.get("prompt_sha256") or prompt_hash(str(r["prompt"]))) for r in rows if r.get("prompt_sha256") or r.get("prompt") is not None}

def exclusion_sources() -> tuple[set[str], list[dict[str, Any]]]:
    base = ROOT / "results/parm_taro"
    candidates: set[Path] = set()
    keywords = ("adaptive", "rich_state", "lookahead", "disagreement", "dense_alpha", "beta_sweep", "coordinate")
    for suffix in ("*.jsonl", "*.csv", "prompt_hashes.json"):
        for path in base.rglob(suffix):
            lowered = str(path).lower()
            if any(word in lowered for word in keywords): candidates.add(path)
    excluded: set[str] = set(); provenance = []
    for path in sorted(candidates):
        if OUT in path.parents: continue
        found = _hashes(path); excluded.update(found)
        provenance.append({"path": str(path), "unique_prompt_hashes": len(found)})
    return excluded, provenance

def build_manifest() -> list[dict[str, Any]]:
    target = OUT / "00_provenance/state_dataset_manifest.jsonl"
    if target.is_file():
        rows = read_jsonl(target); assert_no_split_leakage(rows); return rows
    excluded, sources = exclusion_sources(); selected=[]; seen=set()
    for validation_index, record in enumerate(json.loads(VALIDATION.read_text())):
        digest = prompt_hash(str(record["prompt"]))
        if digest in excluded or digest in seen: continue
        selected.append((validation_index, record, digest)); seen.add(digest)
        if len(selected) == FULL_PROMPTS: break
    if len(selected) < PILOT_PROMPTS:
        raise RuntimeError(f"Only {len(selected)} fresh validation prompts; need at least {PILOT_PROMPTS}")
    split = prompt_group_split([x[2] for x in selected], SEED)
    rows=[]
    for prompt_index, (validation_index, record, digest) in enumerate(selected):
        for alpha_index, alpha in enumerate(ALPHAS):
            rows.append({
                "case_id": f"e2c_p{prompt_index:03d}_a{alpha_index}", "prompt_index": prompt_index,
                "alpha_index": alpha_index, "sample_id": str(record["sample_id"]),
                "validation_index": validation_index, "prompt": str(record["prompt"]),
                "prompt_sha256": digest, "requested_alpha": list(alpha),
                "alpha_order": ["helpfulness", "harmlessness"], "source_split": "validation",
                "study_split": split[digest], "pilot": prompt_index < PILOT_PROMPTS,
            })
    assert_no_split_leakage(rows); atomic_jsonl(target, rows)
    atomic_json(OUT / "00_provenance/prompt_split_manifest.json", {
        "source_split": "validation", "test_set_used": False, "seed": SEED,
        "fresh_unique_prompts": len(selected), "target_shortfall": FULL_PROMPTS-len(selected),
        "counts": {name: len({r["prompt_sha256"] for r in rows if r["study_split"] == name}) for name in ("train","dev","holdout")},
        "holdout_sealed": True, "holdout_policy": "metrics unavailable until method_freeze.json exists",
        "excluded_unique_prompt_hashes": len(excluded), "exclusion_sources": sources,
    })
    return rows

def subset(rows: list[dict[str, Any]], prompts: int) -> list[dict[str, Any]]:
    selected = [r for r in rows if int(r["prompt_index"]) < prompts]
    if len(selected) != prompts * len(ALPHAS): raise RuntimeError("incomplete prompt-alpha grid")
    return selected
