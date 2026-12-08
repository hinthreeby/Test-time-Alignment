from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("mixed_gain_diagnosis", HERE / "diagnosis.py")
diagnosis = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(diagnosis)


def test_schedule_matches_historical_contract():
    assert diagnosis.clean.schedule_positions("5", 64) == [0, 16, 32, 47, 63]
    assert diagnosis.clean.schedule_positions("1", 64) == [32]
    assert diagnosis.clean.schedule_positions("FULL", 64) == list(range(64))


def test_frozen_input_and_holdout_guard():
    freeze, entries = diagnosis._assert_frozen_inputs()
    assert freeze["selected_k"] == "5"
    assert freeze["clean_confirm_evaluations_completed"] == 1
    assert len(entries) == 300
    allowed = {"prompt_sha256", "sample_ids", "source_indices"}
    assert all(set(row) <= allowed for row in entries)


def test_prepare_reclassifies_consumed_set_without_holdout_content():
    manifest = diagnosis.prepare()
    assert manifest["clean_confirm_dev_1"] == "CONSUMED_DEVELOPMENT_DIAGNOSTIC"
    assert manifest["final_holdout"]["status"] == "UNTOUCHED_IDS_HASHES_ONLY"
    assert manifest["final_holdout"]["generation"] is False
    assert "entries" not in manifest["final_holdout"]


def test_primary_diagnosis_k_mismatch_precedes_other_rules():
    per_k = [
        {"k": "STATIC", "delta_mip": 0.0, "delta_hv": 0.0},
        {"k": "5", "delta_mip": 0.003, "delta_hv": -0.006},
        {"k": "12", "delta_mip": 0.012, "delta_hv": 0.011},
    ]
    per_alpha = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        for k in ("STATIC", "5", "12"):
            per_alpha.append({"k": k, "alpha_helpfulness": alpha, "utility": 0.5, "delta_utility": 0.0, "actual_token_changes_per_response": 0.0 if k == "STATIC" else 1.0})
    quality = [{"oracle_headroom": 0.02, "selected_true_advantage": -0.01}] * 5
    label, _, evidence = diagnosis._primary_diagnosis(per_k, per_alpha, quality)
    assert label == "K_SELECTION_MISMATCH"
    assert evidence["qualifying_k"] == ["12"]

