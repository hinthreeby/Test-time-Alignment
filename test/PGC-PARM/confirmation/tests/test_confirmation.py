from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PGC_ROOT = ROOT.parent
SPEC = importlib.util.spec_from_file_location("hierarchical_eval", ROOT / "scripts" / "hierarchical_eval.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def ids(rows):
    return {str(row.get("sample_id", row.get("id"))) for row in rows}


def prompts(rows):
    return {" ".join(str(row["prompt"]).split()) for row in rows}


def test_locked_fresh500_is_disjoint_and_hashed():
    fresh_path = ROOT / "data" / "fresh500.json"
    old_path = PGC_ROOT / "results" / "grid11_full200" / "parm" / "generation_input.json"
    manifest = json.loads((ROOT / "data" / "fresh500_manifest.json").read_text())
    fresh = json.loads(fresh_path.read_text())
    old = json.loads(old_path.read_text())
    assert len(fresh) == 500
    assert not (ids(fresh) & ids(old))
    assert not (prompts(fresh) & prompts(old))
    assert hashlib.sha256(fresh_path.read_bytes()).hexdigest() == manifest["output_sha256"]


def test_array_metrics_detect_uniform_improvement():
    alphas = np.asarray([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    baseline = np.full((4, 3, 2), 0.5)
    candidate = baseline + 0.1
    delta = MODULE.delta_metrics(baseline, candidate, alphas)
    assert delta["hv"] > 0.0
    assert np.isclose(delta["mip"], 0.1)
