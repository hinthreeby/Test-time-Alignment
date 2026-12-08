from __future__ import annotations

import json

import numpy as np

import study


def test_keep_apply_off_are_distinct_and_gate_matches_group_argmax():
    tokens = list(range(11))
    scores = np.asarray([0.1] * 11)
    scores[0] = 0.6
    scores[5] = 0.4
    result = study.decision_from_scores(scores, tokens)
    assert result["keep_index"] == 5
    assert result["apply_index"] == 0
    assert result["gate_action"] == "APPLY"
    assert result["predicted_advantage"] > 0
    scores[5] = 0.8
    assert study.decision_from_scores(scores, tokens)["gate_action"] == "KEEP"


def test_same_token_candidates_share_static_action_group():
    scores = np.linspace(0, 1, 11)
    tokens = [7] * 11
    result = study.decision_from_scores(scores, tokens)
    assert result["actionable"] is False
    assert result["apply_index"] is None
    assert result["gate_action"] == "KEEP"


def test_counterfactual_cache_integrity_checks_identity_and_token_hash(tmp_path):
    identity = {"case_id": "a", "action": "KEEP", "continuation": "static"}
    ids = [12, 13]
    record = {"generated_token_ids": ids, "generated_token_ids_sha256": study.p18.token_ids_sha256(ids),
              "prompt": "prompt", "response": "response",
              "response_key": study.p17.clean.response_key("prompt", "response")}
    path = tmp_path / "cached.json"
    path.write_text(json.dumps({"identity": identity, "identity_sha256": study.identity_hash(identity), "record": record}))
    assert study.valid_cache(path, identity)
    assert not study.valid_cache(path, {**identity, "action": "APPLY"})
    record["generated_token_ids"] = [99]
    path.write_text(json.dumps({"identity": identity, "identity_sha256": study.identity_hash(identity), "record": record}))
    assert not study.valid_cache(path, identity)
    path.write_text("")
    assert not study.valid_cache(path, identity)


def test_phase18_source_has_grouped_folds_and_no_final_holdout():
    audit = study.source_ready(study.DEFAULT_SOURCE)
    cases = study.p18.confirmation_cases(audit)
    prompt_folds = {}
    for case in cases:
        assert prompt_folds.setdefault(case["prompt_sha256"], case["fold"]) == case["fold"]
    assert len(prompt_folds) == 91
    final = study.p18.protected_prompt_sets()["final_holdout_ids_hashes_only"]
    assert not set(prompt_folds) & final
    states = study.pick_states(study.DEFAULT_SOURCE, audit)
    assert len(states) == 90 * 5 * 3
    assert len({item["case"]["prompt_sha256"] for item in states}) == 90


def test_prepare_is_exploratory_and_does_not_run_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(study.p18, "wait_for_gpu", lambda *_: (_ for _ in ()).throw(AssertionError("GPU used")))
    manifest = study.prepare(tmp_path, study.DEFAULT_SOURCE)
    assert manifest["status"] == "EXPLORATORY_READY"
    assert manifest["confirmatory_claim_allowed"] is False
    assert manifest["final_holdout_untouched"] is True
    assert json.loads((tmp_path / "action_space_audit.json").read_text())["OFF"].startswith("w=0")
