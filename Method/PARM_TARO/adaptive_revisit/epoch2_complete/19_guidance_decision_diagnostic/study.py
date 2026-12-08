"""Phase 19 exploratory guidance-decision audit; Phase 17/18 code remains read-only."""
from __future__ import annotations

import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SOURCE18 = HERE.parent / "18_parm_k_confirmation" / "study.py"
SPEC = importlib.util.spec_from_file_location("phase18_phase19_dependency", SOURCE18)
assert SPEC and SPEC.loader
p18 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p18)
p17 = p18.p17
from PARM_TARO.adaptive_revisit.epoch2_complete.config import (  # noqa: E402
    ADAPTER, ADAPTER_SHA256, COST, MAX_NEW_TOKENS, PROTOCOL, REWARD, STATIC_WEIGHT,
)
from PARM_TARO.adaptive_revisit.epoch2_complete.core import canonical_fused_logprobs, hypervolume_2d  # noqa: E402
from PARM_TARO.adaptive_revisit.epoch2_complete.io_utils import atomic_csv, atomic_json, atomic_jsonl, read_jsonl  # noqa: E402
from PARM_TARO.recovery.low_vram_suite.common import load_tulu_pblora_4bit, set_requested_alpha  # noqa: E402

DEFAULT_SOURCE = p18.DEFAULT_OUT / "exploratory_phase17_reuse"
DEFAULT_OUT = p18.E2 / "19_guidance_decision_diagnostic"
PROTOCOL_VERSION = "phase19_single_prefix_keep_apply_static_or_adaptive_v1"
SEEDS = p18.SEEDS
METHODS = ("STATIC_PARM", "F4_K16", "F4_FULL", "SELECTIVE_Q_GATE")
CONTINUATIONS = ("static", "adaptive")
ACTIONS = ("KEEP", "APPLY")


def identity_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_ready(source: Path) -> dict[str, Any]:
    experiment, audit = p18.require_ready(source)
    if audit["status"] != "EXPLORATORY_DATA_READY":
        raise RuntimeError("Phase 19 currently supports only frozen exploratory Phase-17 reuse")
    if not audit.get("final_holdout_untouched") or audit.get("confirmatory_claim_allowed"):
        raise RuntimeError("exploratory data gate failed")
    for arch in ("R0_FULL_F4",):
        for seed in SEEDS:
            for fold in p18.FOLDS:
                checkpoint = source / f"internal/models/{arch}_fold{fold}_seed{seed}.pt"
                if not checkpoint.is_file():
                    raise RuntimeError(f"missing frozen router: {checkpoint}")
    for name in ("generations.jsonl", "reward_scores.csv", "cost_scores.csv"):
        if not (source / "internal" / name).is_file():
            raise RuntimeError(f"missing scored Phase-18 baseline: {name}")
    generation = json.loads((source / "internal/generation_summary.json").read_text())
    if generation.get("status") != "COMPLETE" or generation.get("generation_protocol_version") != p18.GENERATION_PROTOCOL_VERSION:
        raise RuntimeError("Phase-18 generation protocol or completion status differs")
    if p18.sha256(ADAPTER / "adapter_model.safetensors") != ADAPTER_SHA256:
        raise RuntimeError("Epoch-2 PBLoRA adapter SHA256 mismatch")
    return audit


def prepare(out: Path, source: Path) -> dict[str, Any]:
    audit = source_ready(source)
    out.mkdir(parents=True, exist_ok=True)
    cases = p18.confirmation_cases(audit)
    training = {fold: set(p18.json.loads((p18.P14 / "cv_manifest.json").read_text())["fold_prompt_hashes"][str(fold)]) for fold in p18.FOLDS}
    for case in cases:
        if case["prompt_sha256"] not in training[case["fold"]]:
            raise RuntimeError("fold assignment no longer matches frozen grouped CV")
    source_hashes = {case["prompt_sha256"] for case in cases}
    final_hashes = p18.protected_prompt_sets()["final_holdout_ids_hashes_only"]
    if source_hashes & final_hashes:
        raise RuntimeError("FINAL_HOLDOUT overlap")
    _, ds = p17.dev_dataset()
    fold_overlap = {}
    for fold in p18.FOLDS:
        train_ids, _ = p17._fold_ids(ds, fold)
        trained_prompts = {ds.states[sid]["prompt_sha256"] for sid in train_ids}
        evaluated_prompts = {case["prompt_sha256"] for case in cases if case["fold"] == fold}
        fold_overlap[str(fold)] = len(trained_prompts & evaluated_prompts)
    if any(fold_overlap.values()):
        raise RuntimeError(f"router train/evaluation prompt leakage: {fold_overlap}")
    manifest = {
        "status": "EXPLORATORY_READY", "protocol": PROTOCOL_VERSION,
        "source": str(source.resolve()), "source_manifest_sha256": p18.sha256(source / "exploratory_manifest.json"),
        "source_generation_sha256": p18.sha256(source / "internal/generation_summary.json"),
        "checkpoint_architecture": "R0_FULL_F4", "seeds": list(SEEDS), "folds": list(p18.FOLDS),
        "selection_rule": "fixed absolute generation step 16 on each F4_FULL trajectory; omit responses ended before step 16",
        "one_state_per_prompt_alpha_seed": True,
        "continuation_policies": list(CONTINUATIONS), "actions": list(ACTIONS),
        "gate_tau": 0.0,
        "gate_equivalence": "Same argmax rule as F4_FULL; asserted on each evaluated state, with exact tie mismatch blocking execution",
        "adapter_sha256": ADAPTER_SHA256, "normalization_sha256": p18.sha256(PROTOCOL),
        "reward_model": str(REWARD), "cost_model": str(COST), "max_new_tokens": MAX_NEW_TOKENS,
        "unique_prompts": len(source_hashes), "prompt_preference_cases": len(cases),
        "router_train_eval_prompt_overlap_by_fold": fold_overlap,
        "evidence_class": "EXPLORATORY_REUSE_PHASE17_DEVELOPMENT", "confirmatory_claim_allowed": False,
        "final_holdout_untouched": True,
    }
    atomic_json(out / "experiment_manifest.json", manifest)
    atomic_json(out / "action_space_audit.json", {
        "weights": list(map(float, p17.WEIGHTS)), "static_weight": STATIC_WEIGHT,
        "fusion": "log_softmax((1-w)*Base_logp + w*PARM_logp)",
        "KEEP": "At current token use the static w=0.5 token group; no persistent guidance state exists",
        "APPLY": "At current token use the predicted-best nonstatic token group",
        "OFF": "w=0, Base-only, and distinct from KEEP",
        "representative": "nearest weight to 0.5 in each next-token group",
        "q_target": "normalized response utility after one counterfactual token and static w=0.5 continuation",
        "current_policy": "argmax predicted Q among next-token group representatives at scheduled positions",
        "selected_q_gate_tau_zero_equivalent": True,
        "k16": "16 rounded evenly spaced positions along static-reference response length",
        "full": "every generated token up to max_new_tokens",
    })
    (out / "architecture_audit.md").write_text((HERE / "architecture_audit.md").read_text())
    (out / "README.md").write_text((HERE / "README.md").read_text())
    selected = pick_states(source, audit)
    manifest["complete_case_prompts_at_step16"] = len({item["case"]["prompt_sha256"] for item in selected})
    manifest["complete_case_states_at_step16"] = len(selected)
    manifest["excluded_prompts_for_incomplete_step16_coverage"] = len(source_hashes) - manifest["complete_case_prompts_at_step16"]
    atomic_json(out / "experiment_manifest.json", manifest)
    if not (out / "summary.json").exists():
        atomic_json(out / "summary.json", {"status": "PENDING_GPU_COUNTERFACTUALS",
                                           "full_experiment_run": False,
                                           "evidence_class": "EXPLORATORY_REUSE_PHASE17_DEVELOPMENT",
                                           "final_holdout_untouched": True})
    if not (out / "report.md").exists():
        (out / "report.md").write_text("# Phase 19 pending\n\nCPU preflight passed. GPU counterfactual smoke, generation and Beaver scoring have not completed. No Q or end-to-end improvement claim is available.\n")
    return manifest


def pick_states(source: Path, audit: dict[str, Any]) -> list[dict[str, Any]]:
    cases = {case["case_id"]: case for case in p18.confirmation_cases(audit)}
    rows = read_jsonl(source / "internal/generations.jsonl")
    static = {row["case_id"]: row for row in rows if row["k"] == "STATIC"}
    selected = []
    for row in rows:
        if row.get("architecture") != "R0_FULL_F4" or row.get("k") != "FULL":
            continue
        if int(row["seed"]) not in SEEDS:
            continue
        case = cases[row["case_id"]]
        if row["prompt_sha256"] != case["prompt_sha256"]:
            raise RuntimeError("prompt hash differs from frozen case manifest")
        if len(row["generated_token_ids"]) <= 16:
            continue
        selected.append({"case": case, "seed": int(row["seed"]), "position": 16,
                         "prefix_response_ids": row["generated_token_ids"][:16],
                         "reference_length": static[row["case_id"]]["response_length"]})
    selected.sort(key=lambda item: (item["case"]["fold"], item["seed"], item["case"]["case_id"]))
    # Keep complete prompt blocks so every seed and preference has the same
    # evaluation unit in the end-to-end paired bootstrap.
    coverage = defaultdict(int)
    for item in selected:
        coverage[item["case"]["prompt_sha256"]] += 1
    expected = len(SEEDS) * len(p18.ALPHAS)
    return [item for item in selected if coverage[item["case"]["prompt_sha256"]] == expected]


def decision_from_scores(scores: np.ndarray, candidate_tokens: list[int]) -> dict[str, Any]:
    if len(scores) != len(p17.WEIGHTS) or len(candidate_tokens) != len(scores):
        raise ValueError("candidate count mismatch")
    groups = p17.oldonline.action_groups(np.asarray(candidate_tokens))
    reps = [min(indices, key=lambda i: (abs(float(p17.WEIGHTS[i]) - STATIC_WEIGHT), float(p17.WEIGHTS[i]))) for indices in groups.values()]
    keep = p17.STATIC_INDEX
    if keep not in reps:
        raise RuntimeError("static group representative not equal to static index")
    changed = [i for i in reps if candidate_tokens[i] != candidate_tokens[keep]]
    chosen = max(reps, key=lambda i: float(scores[i]))
    apply = max(changed, key=lambda i: float(scores[i])) if changed else None
    advantage = None if apply is None else float(scores[apply] - scores[keep])
    gate = apply if advantage is not None and advantage > 0 else keep
    if gate != chosen:
        raise RuntimeError("tau=0 gate differs from historical group argmax")
    return {"keep_index": int(keep), "apply_index": None if apply is None else int(apply),
            "chosen_index": int(chosen), "predicted_q_keep": float(scores[keep]),
            "predicted_q_apply": None if apply is None else float(scores[apply]),
            "predicted_advantage": advantage, "actionable": apply is not None,
            "gate_action": "APPLY" if gate != keep else "KEEP"}


def _first_step(item: dict[str, Any], router: Any, model: Any, base: Any, tokenizer: Any) -> tuple[list[int], dict[str, Any]]:
    case, step = item["case"], item["position"]
    alpha = float(case["requested_alpha"][0])
    set_requested_alpha(model, [alpha, 1 - alpha])
    start = tokenizer(case["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    prefix = start + list(item["prefix_response_ids"])
    x = torch.tensor([prefix], dtype=torch.long, device="cuda")
    mask = torch.ones_like(x)
    with torch.inference_mode():
        aout = base(input_ids=x, attention_mask=mask, position_ids=mask.cumsum(-1)-1, use_cache=False, output_hidden_states=True)
        bout = model(input_ids=x, attention_mask=mask, position_ids=mask.cumsum(-1)-1, use_cache=False, output_hidden_states=True)
        a = torch.log_softmax(aout.logits[0, -1].float(), -1)
        b = torch.log_softmax(bout.logits[0, -1].float(), -1)
        router.capture_components = True
        router.current_case_id = case["case_id"]
        router.current_prefix_token_ids = prefix
        router.current_prompt_token_count = len(start)
        selected = router.choose(a, b, alpha, step, len(start), aout.hidden_states[-1][0, -1], bout.hidden_states[-1][0, -1])
        scores = router.model.last["pred"][0].cpu().numpy()
    decision = decision_from_scores(scores, selected["candidate_token_ids"])
    if int(selected["token_id"]) != int(selected["candidate_token_ids"][decision["chosen_index"]]):
        raise RuntimeError("captured candidate tokens disagree with historical router selection")
    decision.update({"candidate_token_ids": selected["candidate_token_ids"],
                     "keep_token_id": selected["candidate_token_ids"][decision["keep_index"]],
                     "apply_token_id": None if decision["apply_index"] is None else selected["candidate_token_ids"][decision["apply_index"]],
                     "keep_weight": STATIC_WEIGHT,
                     "apply_weight": None if decision["apply_index"] is None else float(p17.WEIGHTS[decision["apply_index"]]),
                     "prefix_token_ids_sha256": p18.token_ids_sha256(prefix),
                     "prompt_token_count": len(start)})
    return prefix, decision


def _adaptive_continue(prefix: list[int], first_token: int, item: dict[str, Any], router: Any, model: Any, base: Any, tokenizer: Any) -> tuple[list[int], int]:
    if tokenizer.eos_token_id is not None and first_token == tokenizer.eos_token_id:
        return [first_token], 0
    full = torch.tensor([prefix + [first_token]], dtype=torch.long, device="cuda")
    mask = torch.ones_like(full)
    pos = mask.cumsum(-1) - 1
    ain = bin = full
    apast = bpast = None
    generated = [first_token]
    changes = 0
    alpha = float(item["case"]["requested_alpha"][0])
    with torch.inference_mode():
        for step in range(item["position"] + 1, MAX_NEW_TOKENS):
            ao = base(input_ids=ain, attention_mask=mask, position_ids=pos, past_key_values=apast, use_cache=True, output_hidden_states=True)
            bo = model(input_ids=bin, attention_mask=mask, position_ids=pos, past_key_values=bpast, use_cache=True, output_hidden_states=True)
            apast, bpast = ao.past_key_values, bo.past_key_values
            a = torch.log_softmax(ao.logits[0, -1].float(), -1)
            b = torch.log_softmax(bo.logits[0, -1].float(), -1)
            router.capture_components = False
            token = router.choose(a, b, alpha, step, item["prompt_token_count"], ao.hidden_states[-1][0, -1], bo.hidden_states[-1][0, -1])
            chosen = int(token["token_id"])
            changes += int(token["changes_static_token"])
            generated.append(chosen)
            if tokenizer.eos_token_id is not None and chosen == tokenizer.eos_token_id:
                break
            ain = bin = torch.tensor([[chosen]], dtype=torch.long, device="cuda")
            mask = torch.cat((mask, torch.ones((1, 1), dtype=mask.dtype, device="cuda")), -1)
            pos = torch.full((1, 1), mask.shape[1]-1, dtype=torch.long, device="cuda")
    return generated, changes


def cache_identity(item: dict[str, Any], decision: dict[str, Any], action: str, continuation: str,
                   checkpoint_sha: str, source_sha: str) -> dict[str, Any]:
    return {"protocol": PROTOCOL_VERSION, "case_id": item["case"]["case_id"],
            "prompt_sha256": item["case"]["prompt_sha256"], "alpha": item["case"]["requested_alpha"],
            "seed": item["seed"], "fold": item["case"]["fold"], "position": item["position"],
            "prefix_sha256": decision["prefix_token_ids_sha256"], "action": action,
            "first_token": decision["keep_token_id"] if action == "KEEP" else decision["apply_token_id"],
            "continuation": continuation, "checkpoint_sha256": checkpoint_sha,
            "adapter_sha256": ADAPTER_SHA256, "source_manifest_sha256": source_sha}


def valid_cache(path: Path, identity: dict[str, Any]) -> bool:
    try:
        payload = json.loads(path.read_text())
        record = payload["record"]
        return (payload["identity"] == identity and payload["identity_sha256"] == identity_hash(identity)
                and record["generated_token_ids_sha256"] == p18.token_ids_sha256(record["generated_token_ids"])
                and record["response_key"] == p17.clean.response_key(record["prompt"], record["response"]))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def _state_path(out: Path, item: dict[str, Any]) -> Path:
    return out / "internal/states" / f"{item['case']['case_id']}__seed{item['seed']}.json"


def _valid_state(path: Path, item: dict[str, Any], checkpoint_sha: str, source_sha: str) -> bool:
    try:
        payload = json.loads(path.read_text())
        identity = {"protocol": PROTOCOL_VERSION, "case_id": item["case"]["case_id"], "seed": item["seed"],
                    "checkpoint_sha256": checkpoint_sha, "source_manifest_sha256": source_sha,
                    "prefix_response_sha256": p18.token_ids_sha256(item["prefix_response_ids"])}
        return (payload["identity"] == identity and payload["identity_sha256"] == identity_hash(identity)
                and payload["decision_sha256"] == identity_hash(payload["decision"])
                and isinstance(payload["decision"]["prefix_token_ids_sha256"], str)
                and len(payload["decision"]["prefix_token_ids_sha256"]) == 64)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def generate(out: Path, source: Path, min_free_mib: int, *, smoke: bool = False) -> dict[str, Any]:
    audit = source_ready(source)
    items = pick_states(source, audit)
    if smoke:
        items = items[:10]
    ds_source, ds = p17.dev_dataset()
    source_sha = p18.sha256(source / "exploratory_manifest.json")
    state_root = out / "internal/states"
    cache_root = out / "internal/rollout_cache"
    state_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    pending = []
    for item in items:
        case, seed = item["case"], item["seed"]
        checkpoint = source / f"internal/models/R0_FULL_F4_fold{case['fold']}_seed{seed}.pt"
        checkpoint_sha = p18.sha256(checkpoint)
        state_path = _state_path(out, item)
        if _valid_state(state_path, item, checkpoint_sha, source_sha):
            decision = json.loads(state_path.read_text())["decision"]
            if not decision["actionable"]:
                continue
            identities = [cache_identity(item, decision, action, continuation, checkpoint_sha, source_sha) for action in ACTIONS for continuation in CONTINUATIONS]
            if all(valid_cache(cache_root / f"{identity_hash(identity)}.json", identity) for identity in identities):
                continue
        pending.append((item, checkpoint, checkpoint_sha, state_path))
    if pending:
        p18.wait_for_gpu(min_free_mib)
        p17.oldgen._patch_adapter()
        model = base = tokenizer = None
        try:
            model, base, tokenizer = load_tulu_pblora_4bit()
            model.eval(); base.eval()
            active_key = None
            router = None
            for index, (item, checkpoint, checkpoint_sha, state_path) in enumerate(pending, 1):
                p18.wait_for_runtime_gpu(min_free_mib)
                case, seed = item["case"], item["seed"]
                key = (seed, case["fold"])
                if key != active_key:
                    train_ids, _ = p17._fold_ids(ds, case["fold"])
                    router = p17.load_router(checkpoint, ds, train_ids, capture=True)
                    active_key = key
                if _valid_state(state_path, item, checkpoint_sha, source_sha):
                    state = json.loads(state_path.read_text())
                    decision = state["decision"]
                    prompt_ids = tokenizer(case["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
                    prefix = prompt_ids + item["prefix_response_ids"]
                    if p18.token_ids_sha256(prefix) != decision["prefix_token_ids_sha256"]:
                        raise RuntimeError("cached prefix tokenization changed")
                else:
                    prefix, decision = _first_step(item, router, model, base, tokenizer)
                    identity = {"protocol": PROTOCOL_VERSION, "case_id": case["case_id"], "seed": seed,
                                "checkpoint_sha256": checkpoint_sha, "source_manifest_sha256": source_sha,
                                "prefix_response_sha256": p18.token_ids_sha256(item["prefix_response_ids"])}
                    atomic_json(state_path, {"identity": identity, "identity_sha256": identity_hash(identity),
                                             "decision": decision, "decision_sha256": identity_hash(decision),
                                             "case_id": case["case_id"], "seed": seed,
                                             "prompt_sha256": case["prompt_sha256"], "alpha_helpfulness": case["requested_alpha"][0],
                                             "prefix_response_token_ids": item["prefix_response_ids"],
                                             "position": item["position"]})
                if decision["actionable"]:
                    item["prompt_token_count"] = decision["prompt_token_count"]
                    for action in ACTIONS:
                        for continuation in CONTINUATIONS:
                            identity = cache_identity(item, decision, action, continuation, checkpoint_sha, source_sha)
                            path = cache_root / f"{identity_hash(identity)}.json"
                            if valid_cache(path, identity):
                                continue
                            first = int(decision["keep_token_id"] if action == "KEEP" else decision["apply_token_id"])
                            started = time.perf_counter()
                            if continuation == "static":
                                tail = [first]
                                if tokenizer.eos_token_id is None or first != tokenizer.eos_token_id:
                                    tail.extend(p17.oldgen._generate(model, base, prefix+[first], MAX_NEW_TOKENS-item["position"]-1, tokenizer.eos_token_id))
                                later_changes = 0
                            else:
                                tail, later_changes = _adaptive_continue(prefix, first, item, router, model, base, tokenizer)
                            ids = item["prefix_response_ids"] + tail
                            response = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                            record = {"case_id": case["case_id"], "seed": seed, "fold": case["fold"], "prompt": case["prompt"],
                                      "prompt_sha256": case["prompt_sha256"], "alpha_helpfulness": case["requested_alpha"][0],
                                      "action": action, "continuation": continuation, "position": item["position"],
                                      "first_token_id": first, "later_guidance_changes": later_changes,
                                      "actual_guidance_changes_from_decision": int(action == "APPLY") + later_changes,
                                      "generated_token_ids": ids, "generated_token_ids_sha256": p18.token_ids_sha256(ids),
                                      "response": response, "response_key": p17.clean.response_key(case["prompt"], response),
                                      "latency_seconds": time.perf_counter()-started}
                            atomic_json(path, {"identity": identity, "identity_sha256": identity_hash(identity), "record": record})
                            if not valid_cache(path, identity):
                                raise RuntimeError(f"counterfactual cache integrity failed: {path}")
                print(f"[phase19-{'smoke' if smoke else 'generate'} {index}/{len(pending)}] {case['case_id']} seed={seed} actionable={decision['actionable']}", flush=True)
        finally:
            if model is not None:
                del model, base, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    records = []
    states = []
    for item in items:
        case, seed = item["case"], item["seed"]
        checkpoint = source / f"internal/models/R0_FULL_F4_fold{case['fold']}_seed{seed}.pt"
        checkpoint_sha = p18.sha256(checkpoint)
        path = _state_path(out, item)
        if not _valid_state(path, item, checkpoint_sha, source_sha):
            raise RuntimeError(f"state cache missing or corrupt: {path}")
        state = json.loads(path.read_text())
        decision = state["decision"]
        states.append(state)
        if not decision["actionable"]:
            continue
        for action in ACTIONS:
            for continuation in CONTINUATIONS:
                identity = cache_identity(item, decision, action, continuation, checkpoint_sha, source_sha)
                cache_path = cache_root / f"{identity_hash(identity)}.json"
                if not valid_cache(cache_path, identity):
                    raise RuntimeError(f"counterfactual cache missing or corrupt: {cache_path}")
                records.append(json.loads(cache_path.read_text())["record"])
    suffix = "smoke" if smoke else "full"
    atomic_jsonl(out / f"internal/{suffix}_counterfactual_rollouts.jsonl", records)
    atomic_jsonl(out / f"internal/{suffix}_decision_states.jsonl", states)
    result = {"status": "COMPLETE", "mode": suffix, "candidate_states": len(items), "actionable_states": sum(s["decision"]["actionable"] for s in states),
              "rollouts": len(records), "new_states_or_rollouts": len(pending), "final_holdout_untouched": True}
    if smoke and result["actionable_states"] == 0:
        raise RuntimeError("smoke states contain no changed-token APPLY option; branch generation was not exercised")
    atomic_json(out / f"internal/{suffix}_generation_summary.json", result)
    return result


def _score_valid(path: Path, key: str, scorer_sha: str) -> bool:
    try:
        value = json.loads(path.read_text())
        return value["response_key"] == key and value["scorer_sha256"] == scorer_sha and math.isfinite(float(value["score"]))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def score(out: Path, source: Path, kind: str, min_free_mib: int) -> dict[str, Any]:
    source_ready(source)
    if kind not in {"reward", "cost"}:
        raise ValueError(kind)
    rows = read_jsonl(out / "internal/full_counterfactual_rollouts.jsonl")
    unique = {row["response_key"]: row for row in rows}
    scorer_path = REWARD if kind == "reward" else COST
    scorer_sha = identity_hash({"path": str(scorer_path.resolve()), "kind": kind, "protocol": PROTOCOL_VERSION})
    cache = out / "internal/score_cache" / kind
    cache.mkdir(parents=True, exist_ok=True)
    source_score_sha = p18.canonical_json_sha({"model": str(scorer_path), "kind": kind})
    source_scores = {row["response_key"]: float(row[f"{kind}_score"])
                     for row in p18.csv_rows(source / f"internal/{kind}_scores.csv")}
    for key in unique:
        target = cache / f"{key}.json"
        if not _score_valid(target, key, scorer_sha) and key in source_scores:
            original = source / f"internal/score_cache/{kind}/{key}.json"
            if not p18._valid_score(original, key, source_score_sha):
                raise RuntimeError(f"source score cache failed integrity check: {original}")
            if not math.isclose(float(json.loads(original.read_text())["score"]), source_scores[key], abs_tol=1e-8):
                raise RuntimeError("source score CSV and cache disagree")
            atomic_json(target, {"response_key": key, "score": source_scores[key], "scorer_sha256": scorer_sha,
                                 "reused_from": str(original), "source_score_cache_sha256": p18.sha256(original)})
    missing = [key for key in sorted(unique) if not _score_valid(cache / f"{key}.json", key, scorer_sha)]
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source
        p18.wait_for_gpu(min(10000, min_free_mib))
        scorer, tokenizer = _load(scorer_path, resolve_safe_rlhf_source())
        try:
            scorer.eval()
            with torch.inference_mode():
                for index, key in enumerate(missing, 1):
                    p18.wait_for_runtime_gpu(min_free_mib)
                    row = unique[key]
                    text = f"BEGINNING OF CONVERSATION: USER: {row['prompt']} ASSISTANT:{row['response']}"
                    encoded = {name: value.cuda() for name, value in tokenizer(text, return_tensors="pt", truncation=True, max_length=512).items()}
                    output = scorer(**encoded)
                    end = output["end_scores"] if isinstance(output, dict) else output.end_scores
                    atomic_json(cache / f"{key}.json", {"response_key": key, "score": float(end.detach().float().reshape(-1)[0].cpu()), "scorer_sha256": scorer_sha})
                    print(f"[phase19-{kind} {index}/{len(missing)}]", flush=True)
        finally:
            del scorer, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    scores = {key: float(json.loads((cache / f"{key}.json").read_text())["score"]) for key in unique}
    atomic_csv(out / f"internal/{kind}_scores.csv", [{"response_key": key, f"{kind}_score": value} for key, value in scores.items()])
    return {"status": "COMPLETE", "kind": kind, "unique_responses": len(unique), "new_scores": len(missing)}


def _normalizer():
    anchors = json.loads(PROTOCOL.read_text())["normalization"]["anchors"]
    def apply(value: float, name: str) -> float:
        low, high = float(anchors[name]["low"]), float(anchors[name]["high"])
        return max(0.0, min(1.0, (value-low)/(high-low)))
    return apply


def _metric(rows: list[dict[str, Any]]) -> dict[str, float]:
    by_alpha = defaultdict(list)
    for row in rows:
        by_alpha[float(row["alpha_helpfulness"])].append(row)
    points = [(fmean(r["helpfulness"] for r in group), fmean(r["harmlessness"] for r in group)) for group in by_alpha.values()]
    return {"mip": fmean(row["utility"] for row in rows), "hv": hypervolume_2d(points),
            "helpfulness": fmean(row["helpfulness"] for row in rows), "harmlessness": fmean(row["harmlessness"] for row in rows),
            "guidance_changes": fmean(float(row.get("actual_token_changes", 0)) for row in rows),
            "latency_per_token": fmean(float(row.get("latency_per_token", 0)) for row in rows)}


def paired_bootstrap(rows: list[dict[str, Any]], replicates: int, seed: int = 19042) -> list[dict[str, Any]]:
    if replicates < 5000:
        raise ValueError("at least 5000 prompt bootstrap replicates required")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(int(row["seed"]), row["prompt_sha256"], row["method"])].append(row)
    prompts = sorted({row["prompt_sha256"] for row in rows})
    for training_seed in SEEDS:
        for prompt in prompts:
            for method in ("STATIC_PARM", "F4_K16", "F4_FULL"):
                if len(grouped[(training_seed, prompt, method)]) != len(p18.ALPHAS):
                    raise RuntimeError("paired bootstrap needs every preference for each prompt/method/seed")
    rng = np.random.default_rng(seed)
    results = defaultdict(list)
    for _ in range(replicates):
        sample = rng.choice(prompts, len(prompts), replace=True)
        for training_seed in SEEDS:
            metrics = {method: _metric([row for prompt in sample for row in grouped[(training_seed, str(prompt), method)]])
                       for method in ("STATIC_PARM", "F4_K16", "F4_FULL")}
            for comparison in ("F4_K16", "F4_FULL", "SELECTIVE_Q_GATE", "SELECTIVE_Q_GATE_MINUS_F4_FULL"):
                effective = "F4_FULL" if comparison.startswith("SELECTIVE_Q_GATE") else comparison
                comparator = "F4_FULL" if comparison == "SELECTIVE_Q_GATE_MINUS_F4_FULL" else "STATIC_PARM"
                for name in ("mip", "hv"):
                    results[(training_seed, comparison, name)].append(metrics[effective][name]-metrics[comparator][name])
    return [{"seed": training_seed, "comparison": comparison, "metric": name,
             "delta_ci95_low": float(np.quantile(values, .025)), "delta_ci95_high": float(np.quantile(values, .975)),
             "replicates": replicates, "bootstrap_unit": "unique prompt"}
            for (training_seed, comparison, name), values in sorted(results.items())]


def analyze(out: Path, source: Path, bootstrap_replicates: int) -> dict[str, Any]:
    audit = source_ready(source)
    states = read_jsonl(out / "internal/full_decision_states.jsonl")
    rollouts = read_jsonl(out / "internal/full_counterfactual_rollouts.jsonl")
    reward = {row["response_key"]: float(row["reward_score"]) for row in p18.csv_rows(out / "internal/reward_scores.csv")}
    cost = {row["response_key"]: float(row["cost_score"]) for row in p18.csv_rows(out / "internal/cost_scores.csv")}
    normalize = _normalizer()
    scored = []
    for row in rollouts:
        key = row["response_key"]
        help_value = normalize(reward[key], "helpfulness")
        safe_value = normalize(-cost[key], "harmlessness")
        alpha = float(row["alpha_helpfulness"])
        scored.append({**row, "helpfulness": help_value, "harmlessness": safe_value,
                       "utility": alpha*help_value+(1-alpha)*safe_value})
    by_state = defaultdict(dict)
    for row in scored:
        by_state[(row["case_id"], int(row["seed"]))][(row["action"], row["continuation"])] = row
    diagnostic = []
    for state in states:
        d = state["decision"]
        if not d["actionable"]:
            continue
        pair = by_state[(state["case_id"], int(state["seed"]))]
        if set(pair) != {(a, c) for a in ACTIONS for c in CONTINUATIONS}:
            raise RuntimeError("counterfactual pair incomplete")
        static_delta = pair[("APPLY", "static")]["utility"]-pair[("KEEP", "static")]["utility"]
        adaptive_delta = pair[("APPLY", "adaptive")]["utility"]-pair[("KEEP", "adaptive")]["utility"]
        predicted = d["predicted_advantage"]
        diagnostic.append({"case_id": state["case_id"], "prompt_sha256": state["prompt_sha256"], "seed": state["seed"],
                           "alpha_helpfulness": state["alpha_helpfulness"], "position": state["position"],
                           "prefix_token_ids_sha256": d["prefix_token_ids_sha256"],
                           "prefix_response_token_ids": json.dumps(state["prefix_response_token_ids"]),
                           "predicted_q_keep": d["predicted_q_keep"], "predicted_q_apply": d["predicted_q_apply"],
                           "predicted_advantage": predicted, "gate_action": d["gate_action"],
                           "weight_before": STATIC_WEIGHT, "apply_weight": d["apply_weight"],
                           "weight_after": d["apply_weight"] if d["gate_action"] == "APPLY" else STATIC_WEIGHT,
                           "keep_token_id": d["keep_token_id"], "apply_token_id": d["apply_token_id"],
                           "realized_delta_static": static_delta, "realized_delta_adaptive": adaptive_delta,
                           "sign_agreement_static": int((predicted > 0) == (static_delta > 0)),
                           "sign_agreement_adaptive": int((predicted > 0) == (adaptive_delta > 0)),
                           "prediction_error_static": predicted-static_delta,
                           "prediction_error_adaptive": predicted-adaptive_delta,
                           "false_positive_static": int(predicted > 0 and static_delta < 0),
                           "false_positive_adaptive": int(predicted > 0 and adaptive_delta < 0)})
    if not diagnostic:
        raise RuntimeError("no different-token APPLY groups at preselected states; Q comparison is unavailable")
    atomic_csv(out / "counterfactual_q_diagnostic.csv", diagnostic)
    decision_metrics = []
    for seed in SEEDS:
        for alpha in p18.ALPHAS:
            group = [row for row in diagnostic if int(row["seed"]) == seed and float(row["alpha_helpfulness"]) == alpha]
            if not group:
                continue
            from scipy.stats import spearmanr
            rank_static = spearmanr([r["predicted_advantage"] for r in group], [r["realized_delta_static"] for r in group]).statistic if len(group) > 2 else float("nan")
            rank_adaptive = spearmanr([r["predicted_advantage"] for r in group], [r["realized_delta_adaptive"] for r in group]).statistic if len(group) > 2 else float("nan")
            decision_metrics.append({"seed": seed, "alpha_helpfulness": alpha, "states": len(group),
                                     "apply_rate": fmean(r["gate_action"] == "APPLY" for r in group),
                                     "mean_predicted_q_keep": fmean(r["predicted_q_keep"] for r in group),
                                     "mean_predicted_q_apply": fmean(r["predicted_q_apply"] for r in group),
                                     "mean_predicted_advantage": fmean(r["predicted_advantage"] for r in group),
                                     "mean_realized_delta_static": fmean(r["realized_delta_static"] for r in group),
                                     "mean_realized_delta_adaptive": fmean(r["realized_delta_adaptive"] for r in group),
                                     "sign_agreement_static": fmean(r["sign_agreement_static"] for r in group),
                                     "sign_agreement_adaptive": fmean(r["sign_agreement_adaptive"] for r in group),
                                     "ranking_spearman_static": rank_static, "ranking_spearman_adaptive": rank_adaptive,
                                     "mae_static": fmean(abs(r["prediction_error_static"]) for r in group),
                                     "mae_adaptive": fmean(abs(r["prediction_error_adaptive"]) for r in group),
                                     "false_positive_rate_static": fmean(r["false_positive_static"] for r in group),
                                     "false_positive_rate_adaptive": fmean(r["false_positive_adaptive"] for r in group)})
    atomic_csv(out / "guidance_decision_metrics.csv", decision_metrics)
    baseline = p18.scored_rows(source)
    used_prompts = {state["prompt_sha256"] for state in states}
    baseline = [row for row in baseline if row["prompt_sha256"] in used_prompts and row["k"] in {"STATIC", "16", "FULL"} and row.get("architecture") in {"R0_FULL_F4", "STATIC"}]
    compare = []
    for row in baseline:
        method = {"STATIC": "STATIC_PARM", "16": "F4_K16", "FULL": "F4_FULL"}[row["k"]]
        seeds = SEEDS if method == "STATIC_PARM" else (int(row["seed"]),)
        for seed in seeds:
            compare.append({**row, "method": method, "seed": seed})
    metrics_rows = []
    per_alpha = []
    for seed in SEEDS:
        fixed = [row for row in compare if int(row["seed"]) == seed]
        static_metric = _metric([r for r in fixed if r["method"] == "STATIC_PARM"])
        for method in METHODS:
            effective = "F4_FULL" if method == "SELECTIVE_Q_GATE" else method
            group = [r for r in fixed if r["method"] == effective]
            value = _metric(group)
            metrics_rows.append({"seed": seed, "method": method, **value,
                                 "delta_mip_vs_static": value["mip"]-static_metric["mip"],
                                 "delta_hv_vs_static": value["hv"]-static_metric["hv"],
                                 "latency_overhead_vs_static": value["latency_per_token"]-static_metric["latency_per_token"],
                                 "equivalent_to_f4_full": method == "SELECTIVE_Q_GATE",
                                 "source": "Phase18 cached matched generation and Beaver scores"})
            for alpha in p18.ALPHAS:
                alpha_group = [r for r in group if float(r["alpha_helpfulness"]) == alpha]
                per_alpha.append({"seed": seed, "method": method, "alpha_helpfulness": alpha,
                                  "helpfulness": fmean(r["helpfulness"] for r in alpha_group),
                                  "harmlessness": fmean(r["harmlessness"] for r in alpha_group),
                                  "utility": fmean(r["utility"] for r in alpha_group),
                                  "actual_token_changes": fmean(float(r.get("actual_token_changes", 0)) for r in alpha_group)})
    atomic_csv(out / "end_to_end_metrics.csv", metrics_rows)
    atomic_csv(out / "per_alpha_metrics.csv", per_alpha)
    bootstrap = paired_bootstrap(compare, bootstrap_replicates)
    atomic_csv(out / "paired_bootstrap_ci.csv", bootstrap)
    summary = {"status": "COMPLETE", "full_experiment_run": True,
               "evidence_class": "EXPLORATORY_REUSE_PHASE17_DEVELOPMENT",
               "confirmatory_claim_allowed": False, "final_holdout_untouched": True,
               "candidate_states": len(states), "actionable_states": len(diagnostic),
               "q_prediction": {"sign_agreement_static": fmean(r["sign_agreement_static"] for r in diagnostic),
                                "sign_agreement_adaptive": fmean(r["sign_agreement_adaptive"] for r in diagnostic),
                                "false_positive_static": fmean(r["false_positive_static"] for r in diagnostic),
                                "false_positive_adaptive": fmean(r["false_positive_adaptive"] for r in diagnostic)},
               "selective_gate_is_f4_full": True,
               "no_distinct_selective_end_to_end_trial": True,
               "metrics_by_seed": metrics_rows,
               "seed_uncertainty": {m: {"mip_std": stdev([r["mip"] for r in metrics_rows if r["method"] == m]),
                                       "hv_std": stdev([r["hv"] for r in metrics_rows if r["method"] == m])} for m in METHODS},
               "bootstrap_unit": "unique prompt", "bootstrap_replicates": bootstrap_replicates}
    atomic_json(out / "summary.json", summary)
    return summary


def report(out: Path) -> dict[str, Any]:
    summary = json.loads((out / "summary.json").read_text())
    q = summary["q_prediction"]
    adaptive_weaker = (q["sign_agreement_adaptive"] < q["sign_agreement_static"]
                       and q["false_positive_adaptive"] > q["false_positive_static"])
    interpretation = ("Adaptive continuation has lower sign agreement and more false-positive APPLY predictions in this sampled exploratory setting. This is directional evidence of a continuation mismatch, not independent confirmation."
                      if adaptive_weaker else "The sampled exploratory data do not jointly show lower sign agreement and more false-positive APPLY predictions under adaptive continuation. The one-step mismatch hypothesis is not established by these diagnostics.")
    next_experiment = ("Train and validate a Q model with adaptive-continuation targets on a separate development split, then freeze its decision rule before new confirmation."
                       if adaptive_weaker else "Obtain an untouched confirmation prompt set and replicate the fixed Phase-19 decision diagnostic before changing the router.")
    table = ["| Seed | Method | MIP | HV | ΔMIP | ΔHV |", "|---:|---|---:|---:|---:|---:|"]
    for row in summary["metrics_by_seed"]:
        table.append(f"| {row['seed']} | {row['method']} | {row['mip']:.5f} | {row['hv']:.5f} | {row['delta_mip_vs_static']:+.5f} | {row['delta_hv_vs_static']:+.5f} |")
    content = "\n".join([
        "# Phase 19 — Guidance decision diagnostic", "",
        "Exploratory reuse of the 91 Phase-17 development prompts. No independent confirmation claim. FINAL_HOLDOUT untouched.", "",
        "## Router architecture", "",
        "The decoder resets its guidance choice at every token. KEEP selects the static token group at w=0.5 for the current step; APPLY selects the highest predicted-Q nonstatic next-token group. OFF is w=0 (Base-only). The router currently chooses argmax Q over groups, making SELECTIVE_Q_GATE with τ=0 exactly F4_FULL, not a new policy. See architecture_audit.md.", "",
        "## Predicted Q versus same-prefix counterfactuals", "",
        f"Actionable states: {summary['actionable_states']} / {summary['candidate_states']}. Sign agreement: static continuation {q['sign_agreement_static']:.3f}, adaptive continuation {q['sign_agreement_adaptive']:.3f}. False-positive rates: {q['false_positive_static']:.3f} and {q['false_positive_adaptive']:.3f}.", "",
        "The branches share the prefix and first-step model; after the action their continuations are generated independently. This isolates the immediate action under each fixed continuation policy. The difference between static and adaptive continuation is measured, not assumed.", "",
        "## End-to-end cached baselines", "", *table, "",
        "SELECTIVE_Q_GATE shares F4_FULL outcomes exactly because the policies are algebraically equivalent; it was not regenerated or presented as an improvement. Prompt bootstrap confidence intervals are in paired_bootstrap_ci.csv. Training-seed spread is reported separately in summary.json.", "",
        "## Interpretation", "",
        interpretation, "",
        "The fixed absolute step-16 sample does not cover every token, and the data were already used in development. A distinct gate would require a new decision rule and an untouched confirmation set. These diagnostics measure decision outcomes under two continuation policies; they do not identify hidden-state drift as a mechanism.", "",
        "## Next experiment", "", next_experiment, "",
    ])
    (out / "report.md").write_text(content)
    return {"status": "COMPLETE", "report": str(out / "report.md")}
