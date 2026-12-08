#!/usr/bin/env python3
"""Create or verify the immutable confirmatory preregistration manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


CONFIRM_ROOT = Path(__file__).resolve().parents[1]
METHOD_ROOT = CONFIRM_ROOT.parent
PROJECT_ROOT = METHOD_ROOT.parents[1]
OUTPUT = CONFIRM_ROOT / "preregistration.json"
TRACKED = [
    METHOD_ROOT / "src" / "pgc_trainer.py",
    METHOD_ROOT / "train_pgc.py",
    METHOD_ROOT / "benchmark.py",
    METHOD_ROOT / "compare_paired.py",
    CONFIRM_ROOT / "PROTOCOL.md",
    CONFIRM_ROOT / "configs" / "confirmatory_grid11.json",
    CONFIRM_ROOT / "data" / "fresh500.json",
    CONFIRM_ROOT / "data" / "fresh500_manifest.json",
    CONFIRM_ROOT / "train_parm.py",
    CONFIRM_ROOT / "scripts" / "train_one.sh",
    CONFIRM_ROOT / "scripts" / "train_all.sh",
    CONFIRM_ROOT / "scripts" / "evaluate_all.sh",
    CONFIRM_ROOT / "scripts" / "hierarchical_eval.py",
    CONFIRM_ROOT / "scripts" / "analyze.sh",
    CONFIRM_ROOT / "scripts" / "prepare_fresh_prompts.py",
    CONFIRM_ROOT / "scripts" / "status.py",
    CONFIRM_ROOT / "scripts" / "freeze_protocol.py",
    CONFIRM_ROOT / "tests" / "test_confirmation.py",
    PROJECT_ROOT / "test" / "PARM" / "code" / "training" / "pref_arm_trainer.py",
    PROJECT_ROOT / "test" / "PARM" / "code" / "training" / "train_pref_arm.py",
    PROJECT_ROOT / "test" / "PARM" / "generate.py",
    PROJECT_ROOT / "test" / "PARM" / "preference_gap_pilot.py",
    PROJECT_ROOT / "dataset" / "parm_taro" / "train.json",
    PROJECT_ROOT / "dataset" / "parm_taro" / "validation.json",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))


def current_files() -> list[dict]:
    missing = [str(path) for path in TRACKED if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing preregistration inputs: {missing}")
    return [{"path": relative(path), "sha256": digest(path), "bytes": path.stat().st_size} for path in TRACKED]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = current_files()
    if args.verify:
        payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
        expected = {row["path"]: row["sha256"] for row in payload["files"]}
        observed = {row["path"]: row["sha256"] for row in files}
        mismatches = sorted(path for path in set(expected) | set(observed) if expected.get(path) != observed.get(path))
        print(json.dumps({"status": "PASS" if not mismatches else "FAIL", "mismatches": mismatches}, indent=2))
        raise SystemExit(0 if not mismatches else 1)
    if OUTPUT.exists():
        raise FileExistsError(f"preregistration already exists: {OUTPUT}")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    config = json.loads((CONFIRM_ROOT / "configs" / "confirmatory_grid11.json").read_text())
    payload = {
        "schema_version": 1,
        "status": "locked_before_confirmatory_training",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit_at_lock": commit,
        "training_seeds": config["training_seeds"],
        "prompt_count": config["prompt_count"],
        "decision_rule": config["decision_rule"],
        "files": files,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
