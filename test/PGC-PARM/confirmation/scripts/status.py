#!/usr/bin/env python3
"""Report completion without treating missing confirmatory artifacts as results."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
config = json.loads((ROOT / "configs" / "confirmatory_grid11.json").read_text())
rows = []
for seed in config["training_seeds"]:
    for method in ("parm", "pgc"):
        checkpoint = ROOT / "checkpoints" / f"{method}_seed{seed}" / "final_checkpoint" / "adapter_model.safetensors"
        run = ROOT / "results" / f"seed_{seed}" / method
        rows.append({
            "seed": seed,
            "method": method,
            "checkpoint": checkpoint.is_file(),
            "generation": (run / "generation_records.jsonl").is_file(),
            "evaluator_A": (run / "scored_records_evaluator_A.jsonl").is_file(),
            "evaluator_B": (run / "scored_records_evaluator_B.jsonl").is_file(),
        })
print(json.dumps({
    "status": "complete" if all(all(row[key] for key in ("checkpoint", "generation", "evaluator_A", "evaluator_B")) for row in rows) else "not_complete",
    "runs": rows,
    "aggregate_report": (ROOT / "results" / "aggregate" / "report.md").is_file(),
}, indent=2))
