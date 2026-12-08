#!/usr/bin/env python3
"""Evaluate STCH-PARM with the validated PGC-PARM benchmark implementation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM_PATH = ROOT.parent / "PGC-PARM" / "benchmark.py"
SPEC = importlib.util.spec_from_file_location("pgc_benchmark", UPSTREAM_PATH)
assert SPEC is not None and SPEC.loader is not None
upstream = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(upstream)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def relabel(run_dir: Path) -> None:
    for path in (run_dir / "generation_by_alpha").glob("*.json"):
        rows = json.loads(path.read_text())
        path.write_text(json.dumps([{**row, "method": "STCH-PARM"} for row in rows], indent=2, ensure_ascii=False) + "\n")
    records = upstream.read_jsonl(run_dir / "generation_records.jsonl") if hasattr(upstream, "read_jsonl") else [json.loads(line) for line in (run_dir / "generation_records.jsonl").read_text().splitlines() if line]
    upstream.write_jsonl(run_dir / "generation_records.jsonl", [{**row, "method": "STCH-PARM"} for row in records])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "generate", "score", "all"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size-a", type=int, default=2)
    parser.add_argument("--batch-size-b", type=int, default=16)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    stages = ("prepare", "generate", "score") if args.stage == "all" else (args.stage,)
    if "prepare" in stages:
        upstream.prepare(config, args.run_dir, args.config, args.adapter, 1.0, "parm")
        protocol_path = args.run_dir / "protocol.json"
        protocol = json.loads(protocol_path.read_text())
        protocol.update({"method": "STCH_ONLY", "method_source": str((ROOT / "src/stch_trainer.py").resolve()), "method_source_sha256": sha256(ROOT / "src/stch_trainer.py")})
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    if "generate" in stages:
        upstream.generate(config, args.run_dir, args.adapter, 1.0, "parm")
        relabel(args.run_dir)
    if "score" in stages:
        upstream.score(args.run_dir, args.device, args.batch_size_a, args.batch_size_b)
    print(args.run_dir.resolve())


if __name__ == "__main__":
    main()

