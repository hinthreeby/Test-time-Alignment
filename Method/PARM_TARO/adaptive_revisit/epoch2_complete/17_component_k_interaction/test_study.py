from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("phase17_component_study", HERE / "study.py")
assert SPEC is not None and SPEC.loader is not None
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_exact_pilot_and_full_factorial_contracts():
    folds, variants, ks = study.mode_spec("pilot")
    assert folds == (0,)
    assert variants == study.PILOT_VARIANTS
    assert ks == study.PILOT_KS
    folds, variants, ks = study.mode_spec("full")
    assert folds == (0, 1, 2)
    assert len(variants) == 9
    assert ks == study.KS


def test_full_f4_dimensions_and_parameter_count():
    model = study.ComponentQNet(929, "R0_FULL_F4")
    assert model.head[0].in_features == 385
    assert sum(parameter.numel() for parameter in model.parameters()) == 1_217_409
    x = torch.randn(2, 11, 929)
    base = torch.randn(2, 4096)
    parm = torch.randn(2, 4096)
    output = model(x, base, parm, torch.zeros(2, 1, 4096))
    assert output.shape == (2, 11)


def test_all_ablation_heads_match_declared_components():
    widths = {"action": 128, "base": 128, "parm": 64, "diff": 64, "cosine": 1}
    for variant, components in study.VARIANTS.items():
        model = study.ComponentQNet(929, variant)
        assert model.head[0].in_features == sum(widths[name] for name in components)
        assert "action" in components


def test_posthoc_occlusion_keeps_shape_and_is_labeled_noncausal():
    model = study.ComponentQNet(929, "R0_FULL_F4")
    pieces = model._pieces(torch.randn(1, 11, 929), torch.randn(1, 4096), torch.randn(1, 4096))
    full = model.score(pieces)
    for label, masked in study.OCCLUSIONS.items():
        assert model.score(pieces, masked).shape == full.shape
    assert study.OCCLUSIONS["MASK_HIDDEN_ALL"] == ("base", "parm", "diff", "cosine")


def test_prepare_uses_only_phase14_development_and_hash_only_final_holdout():
    result = study.prepare("pilot")
    assert result["development_unique_prompts"] == 91
    assert result["final_holdout_count_ids_hashes_only"] == 300
    assert result["final_holdout_untouched"] is True
    assert result["consumed_diagnostic_used_as_confirmation"] is False


def test_gpu_wait_recovers_from_transient_failure(monkeypatch):
    statuses = iter(({"error": "NVML unavailable"}, {"index": 0, "free_mib": 12000}, {"index": 0, "free_mib": 18000}))
    sleeps = []
    monkeypatch.setenv("PHASE17_GPU_WAIT_INTERVAL_SECONDS", "5")
    monkeypatch.setattr(study, "_gpu_status", lambda: next(statuses))
    monkeypatch.setattr(study.time, "sleep", lambda seconds: sleeps.append(seconds))
    assert study.wait_for_gpu(15000)["free_mib"] == 18000
    assert sleeps == [5, 5]


def test_schedule_grid_is_frozen():
    assert study.KS == ("1", "2", "4", "5", "6", "8", "12", "16", "32", "FULL")
    assert study.clean.schedule_positions("5", 64) == [0, 16, 32, 47, 63]


def test_historical_full_checkpoint_converts_losslessly(tmp_path):
    source = study.P14 / "internal/routers/fold_0.pt"
    target = tmp_path / "converted.pt"
    study._convert_full_checkpoint(source, target)
    old_model, _ = study.oldstudy.load_model(source)
    new_model, config = study.load_model(target)
    assert config["variant"] == "R0_FULL_F4"
    assert config["source_sha256"] == study.sha256(source)
    for key, value in old_model.state_dict().items():
        assert torch.equal(value, new_model.state_dict()[key])


def test_action_tensor_token_recovery_used_by_occlusion_is_exact():
    _, dataset = study.dev_dataset()
    state_id = dataset.ids["development"][0]
    action = dataset.action(state_id, "F2")
    assert action.shape == (11, 929)
    recovered = torch.from_numpy(action[:, 829] * 32000.0).round().long().numpy()
    assert (recovered == dataset.tokens(state_id)).all()


def test_generation_resume_rejects_empty_truncated_and_incomplete_batches(tmp_path):
    path = tmp_path / "batch.json"
    path.write_bytes(b"")
    assert not study.valid_generation_batch(path, ("1", "FULL"))

    path.write_text("[")
    assert not study.valid_generation_batch(path, ("1", "FULL"))

    path.write_text(json.dumps([
        {"k": "1", "response_key": "r1", "router_decisions": []},
    ]))
    assert not study.valid_generation_batch(path, ("1", "FULL"))

    path.write_text(json.dumps([
        {"k": "1", "response_key": "r1", "router_decisions": []},
        {"k": "FULL", "response_key": "r2", "router_decisions": []},
    ]))
    assert study.valid_generation_batch(path, ("1", "FULL"))


def test_resume_cache_validators_are_schema_aware(tmp_path):
    rollout = tmp_path / "rollout.json"
    score = tmp_path / "score.json"
    rollout.write_text(json.dumps({"response_key": "key", "response": "text"}))
    score.write_text(json.dumps({"response_key": "key", "score": 1.25}))
    assert study.valid_rollout_cache(rollout)
    assert study.valid_score_cache(score)

    score.write_text(json.dumps({"response_key": "key"}))
    assert not study.valid_score_cache(score)

