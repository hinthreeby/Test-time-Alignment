from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("phase18_confirmation_study", HERE / "study.py")
assert SPEC is not None and SPEC.loader is not None
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_feature_ablation_removes_only_direct_parm_projection():
    assert study.p17.VARIANTS["R0_FULL_F4"] == ("action", "base", "parm", "diff", "cosine")
    assert study.p17.VARIANTS["R2_NO_PARM"] == ("action", "base", "diff", "cosine")
    removed = set(study.p17.VARIANTS["R0_FULL_F4"]) - set(study.p17.VARIANTS["R2_NO_PARM"])
    assert removed == {"parm"}
    assert {"diff", "cosine"}.issubset(study.p17.VARIANTS["R2_NO_PARM"])


def test_k_contract_is_only_16_and_full():
    assert study.K_VALUES == ("16", "FULL")
    assert len(study.p17.clean.schedule_positions("16", 64)) == 16
    assert study.p17.clean.schedule_positions("FULL", 7) == list(range(study.MAX_NEW_TOKENS))


def test_interaction_formula():
    cells = {
        ("R0_FULL_F4", "16"): {"mip": 0.50},
        ("R2_NO_PARM", "16"): {"mip": 0.53},
        ("R0_FULL_F4", "FULL"): {"mip": 0.61},
        ("R2_NO_PARM", "FULL"): {"mip": 0.59},
    }
    result = study.interaction_effect(cells, "mip")
    assert result["d16"] == pytest.approx(-0.03)
    assert result["dfull"] == pytest.approx(0.02)
    assert result["interaction"] == pytest.approx(0.05)


def test_confirmation_split_is_prompt_grouped_and_rejects_overlap(tmp_path, monkeypatch):
    source_rows = [{"prompt": f"new independent prompt {index}", "sample_id": f"n{index}"} for index in range(80)]
    source = tmp_path / "new.json"
    source.write_text(json.dumps(source_rows))
    entries = [{"prompt_sha256": study.prompt_sha(row["prompt"]), "sample_id": row["sample_id"], "source_index": index} for index, row in enumerate(source_rows)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"status": "FROZEN_BEFORE_PHASE18", "source_dataset": str(source), "source_dataset_sha256": study.sha256(source), "selection_provenance": "fixed before outcomes", "entries": entries}))
    empty = {name: set() for name in ("phase17_hypothesis_selection_development", "clean_confirm_dev_1_consumed", "phase16_router_training", "phase16_common_validation", "phase16_confirm_dev_2_consumed", "final_holdout_ids_hashes_only", "pblora_train", "pblora_validation", "existing_test_pool")}
    monkeypatch.setattr(study, "protected_prompt_sets", lambda: empty)
    audit, records = study.audit_confirmation(manifest)
    assert audit["status"] == "CONFIRMATION_DATA_READY"
    assert len(records) == 80
    assigned = [key for values in audit["fold_prompt_hashes"].values() for key in values]
    assert sorted(assigned) == sorted(entry["prompt_sha256"] for entry in entries)

    empty["phase17_hypothesis_selection_development"] = {entries[0]["prompt_sha256"]}
    audit, records = study.audit_confirmation(manifest)
    assert audit["status"] == "CONFIRMATION_DATA_INVALID_OVERLAP"
    assert records == []


def _synthetic_rows():
    rows = []
    for prompt_index in range(4):
        prompt_hash = f"{prompt_index + 1:064x}"
        for alpha in study.ALPHAS:
            base = {"prompt_sha256": prompt_hash, "alpha_helpfulness": alpha, "helpfulness": 0.5, "harmlessness": 0.5, "utility": 0.5, "actual_token_changes": 0, "latency_per_token": 1.0, "k": "STATIC"}
            rows.append(base)
            for seed in study.SEEDS:
                for architecture in study.ARCHITECTURES:
                    for k in study.K_VALUES:
                        # R0-R2 is 0 at k=16 and +0.04 at FULL for every prompt/seed.
                        gain = 0.04 if architecture == "R0_FULL_F4" and k == "FULL" else 0.0
                        helpful = 0.5 + gain
                        rows.append({**base, "architecture": architecture, "seed": seed, "k": k, "helpfulness": helpful, "utility": alpha * helpful + (1 - alpha) * 0.5, "actual_token_changes": 1})
    return rows


def test_paired_prompt_bootstrap_recomputes_interaction_and_hv():
    result = study.paired_bootstrap(_synthetic_rows(), 5000, seed=7)
    mip = next(row for row in result if row["seed_scope"] == "MEAN" and row["metric"] == "MIP" and row["effect"] == "INTERACTION")
    hv = next(row for row in result if row["seed_scope"] == "MEAN" and row["metric"] == "HV" and row["effect"] == "INTERACTION")
    assert mip["estimate"] == pytest.approx(0.02)
    assert mip["ci95_low"] == pytest.approx(0.02)
    assert hv["estimate"] > 0
    assert mip["bootstrap_unit"].startswith("unique prompt")


def test_generation_resume_integrity_rejects_empty_and_wrong_identity(tmp_path):
    path = tmp_path / "batch.json"
    static_ids = [1, 2, 3]
    static_hash = study.token_ids_sha256(static_ids)
    identity = {"case_id": "x", "seed": 42, "generation_protocol_version": study.GENERATION_PROTOCOL_VERSION, "static_reference_token_ids_sha256": static_hash}
    path.write_bytes(b"")
    assert not study._valid_generation_cache(path, identity)
    rows = [
        {"k": "STATIC", "response_key": "r-static", "generated_token_ids": static_ids, "generated_token_ids_sha256": static_hash, "canonical_static_reference": True},
        *[
            {"k": k, "response_key": f"r-{k}", "generated_token_ids": [1, 4], "generated_token_ids_sha256": study.token_ids_sha256([1, 4]), "static_reference_token_ids_sha256": static_hash}
            for k in ("16", "FULL")
        ],
    ]
    path.write_text(json.dumps({"identity": identity, "records": rows}))
    assert study._valid_generation_cache(path, identity)
    wrong = {**identity, "seed": 43}
    assert not study._valid_generation_cache(path, wrong)
    payload = json.loads(path.read_text())
    payload["records"][1]["generated_token_ids"] = [9]
    path.write_text(json.dumps(payload))
    assert not study._valid_generation_cache(path, identity)


def test_static_reference_is_shared_across_architecture_seed_and_k():
    class Tokenizer:
        eos_token_id = 2

    static = {"generated_token_ids": [10, 11, 2], "generated_token_ids_sha256": study.token_ids_sha256([10, 11, 2])}
    source = [
        {"k": "16", "generated_token_ids": [10, 12, 2], "response_key": "a", "response_length": 3},
        {"k": "FULL", "generated_token_ids": [13, 2], "response_key": "b", "response_length": 2},
    ]
    hashes = set()
    for architecture in study.ARCHITECTURES:
        for seed in study.SEEDS:
            rows = study._annotate_adaptive_against_static(source, static, architecture, seed, Tokenizer())
            assert {row["k"] for row in rows} == set(study.K_VALUES)
            assert all(row["architecture"] == architecture and row["seed"] == seed for row in rows)
            assert all(row["first_divergence_position"] is not None for row in rows)
            hashes.update(row["static_reference_token_ids_sha256"] for row in rows)
    assert hashes == {static["generated_token_ids_sha256"]}


def test_matched_generation_batch_excludes_duplicate_static_forward(monkeypatch, tmp_path):
    class Tokenizer:
        eos_token_id = 2

    static_ids = [10, 11, 2]
    static = {
        "k": "STATIC", "generated_token_ids": static_ids,
        "generated_token_ids_sha256": study.token_ids_sha256(static_ids),
        "response_key": "static", "response_length": len(static_ids),
    }
    observed_methods = []
    monkeypatch.setattr(study, "_canonical_static_reference", lambda *args, **kwargs: static)

    def fake_generate(*args, **kwargs):
        methods = args[-1]
        observed_methods.append(tuple(methods))
        return [{"k": k, "generated_token_ids": [20, 2], "response_key": f"r-{k}", "response_length": 2} for k in methods]

    monkeypatch.setattr(study.p17, "generate_schedules", fake_generate)
    records, reference = study._generate_case_records(
        tmp_path, {"fold": 0}, {}, "R0_FULL_F4", 42,
        object(), object(), object(), Tokenizer(),
    )
    assert observed_methods == [study.K_VALUES]
    assert [row["k"] for row in records] == ["STATIC", "16", "FULL"]
    assert reference is static


def test_static_token_determinism_and_length_sensitive_divergence():
    ids = [4, 5, 6]
    assert study.token_ids_sha256(ids) == study.token_ids_sha256(list(ids))
    assert study.first_token_difference(ids, ids) is None
    assert study.first_token_difference(ids, [4, 5]) == 2
    assert study.first_token_difference(ids, [4, 7, 6]) == 1


def test_canonical_output_path_is_single_symlink_target():
    logical = study.ROOT / "results/parm_taro"
    physical = study.ROOT / "Method/PARM_TARO/results/parm_taro"
    assert logical.resolve() == physical.resolve()


def test_current_repository_preflight_is_blocked_without_touching_final_holdout(tmp_path):
    manifest = tmp_path / "confirmation_manifest.json"
    out = tmp_path / "out"
    result = study.prepare(out, manifest)
    audit = json.loads((out / "data_split_audit.json").read_text())
    assert result["status"] == "CONFIRMATION_DATA_UNAVAILABLE"
    assert audit["final_holdout_untouched"] is True
    assert json.loads((out / "summary.json").read_text())["full_experiment_run"] is False


def test_gpu_status_parses_visible_rtx_5090(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(
        study.subprocess,
        "check_output",
        lambda *args, **kwargs: "0, NVIDIA GeForce RTX 5090, 32607, 32598\n",
    )
    status = study.gpu_status()
    assert status == {
        "status": "GPU_READY",
        "visible_device": "0",
        "physical_index": 0,
        "name": "NVIDIA GeForce RTX 5090",
        "total_mib": 32607,
        "free_mib": 32598,
    }


def test_runtime_gpu_guard_waits_indefinitely_then_resumes(monkeypatch):
    statuses = iter([
        {"status": "GPU_READY", "free_mib": 4000},
        {"status": "GPU_READY", "free_mib": 16000},
    ])
    sleeps = []
    monkeypatch.setenv("PHASE18_GPU_WAIT_TIMEOUT_SECONDS", "0")
    monkeypatch.setenv("PHASE18_GPU_WAIT_INTERVAL_SECONDS", "5")
    monkeypatch.setattr(study, "gpu_status", lambda: next(statuses))
    monkeypatch.setattr(study.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(study.time, "sleep", sleeps.append)

    status = study.wait_for_runtime_gpu(15000)

    assert status["effective_free_mib"] == 16000
    assert sleeps == [5]


def test_runtime_gpu_guard_counts_only_this_process_reserved_memory(monkeypatch):
    monkeypatch.setenv("PHASE18_GPU_WAIT_TIMEOUT_SECONDS", "0")
    monkeypatch.setattr(
        study,
        "gpu_status",
        lambda: {"status": "GPU_READY", "free_mib": 10000},
    )
    monkeypatch.setattr(study.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        study.torch.cuda,
        "memory_reserved",
        lambda _device: 6000 * 1024**2,
    )

    status = study.wait_for_runtime_gpu(15000)

    assert status["own_reserved_mib"] == 6000
    assert status["effective_free_mib"] == 16000


def test_exploratory_mode_reuses_exact_phase17_grouped_folds_and_is_not_confirmation(tmp_path):
    out = tmp_path / "exploratory"
    manifest = out / "exploratory_manifest.json"
    result = study.prepare(out, manifest, "exploratory")
    audit = json.loads((out / "data_split_audit.json").read_text())
    assert result["status"] == "READY"
    assert audit["status"] == "EXPLORATORY_DATA_READY"
    assert audit["unique_prompts"] == 91
    assert audit["prompt_preference_cases"] == 455
    assert audit["confirmatory_claim_allowed"] is False
    frozen = json.loads((study.P14 / "cv_manifest.json").read_text())["fold_prompt_hashes"]
    assert audit["fold_prompt_hashes"] == {key: sorted(value) for key, value in frozen.items()}
