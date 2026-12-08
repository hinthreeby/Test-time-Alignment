from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
E2 = ROOT / "results/parm_taro/adaptive_revisit/epoch2_complete"
P14 = E2 / "14_clean_protocol_reset"
P15 = E2 / "15_mixed_gain_diagnosis"
OLD_INTERNAL = P14 / "internal"
OUT = E2 / "16_router_data_scaling"
INTERNAL = OUT / "internal"
SEED = 42
SEEDS = (42, 43, 44)
ALPHAS = ((0.0, 1.0), (0.25, 0.75), (0.5, 0.5), (0.75, 0.25), (1.0, 0.0))
SIZES = (50, 91, 150, 200, 300, 350)
COMMON_VAL = 50
TRAIN_UNIVERSE = 350
CONFIRM2 = 83
FIXED_K = "12"

PHASE14_SOURCE = HERE.parent / "14_clean_protocol_reset"
if str(PHASE14_SOURCE) not in sys.path:
    sys.path.insert(0, str(PHASE14_SOURCE))
import clean_study as clean  # noqa: E402

from PARM_TARO.adaptive_revisit.epoch2_complete import generation as oldgen  # noqa: E402
from PARM_TARO.adaptive_revisit.epoch2_complete.config import (  # noqa: E402
    ACTION_WEIGHTS,
    ADAPTER,
    ADAPTER_SHA256,
    COST,
    MAX_NEW_TOKENS,
    PROTOCOL,
    REWARD,
    STATIC_WEIGHT,
)
from PARM_TARO.adaptive_revisit.epoch2_complete.io_utils import atomic_csv, atomic_json, atomic_jsonl, read_jsonl  # noqa: E402
from PARM_TARO.recovery.low_vram_suite.common import load_tulu_pblora_4bit, set_requested_alpha  # noqa: E402


def get_gpu_status() -> dict[str, Any]:
    """Query the visible physical GPU without relying on nvidia-smi --id."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.free,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        lines = subprocess.check_output(
            command, text=True, stderr=subprocess.STDOUT, timeout=15
        ).strip().splitlines()
        if not lines:
            raise ValueError("nvidia-smi returned no GPU rows")
        rows = [[item.strip() for item in line.split(",")] for line in lines]
        if any(len(row) != 7 for row in rows):
            raise ValueError(f"unexpected nvidia-smi rows: {lines!r}")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        matches = [row for row in rows if row[0] == visible or row[1] == visible]
        if not matches and len(rows) == 1:
            matches = rows
        if not matches:
            raise ValueError(f"visible GPU {visible!r} not present in nvidia-smi rows")
        row = matches[0]
        return {
            "index": int(row[0]),
            "uuid": row[1],
            "gpu_name": row[2],
            "total_mib": int(row[3]),
            "free_mib": int(row[4]),
            "used_mib": int(row[5]),
            "utilization_pct": int(row[6]),
        }
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def require_free_vram(min_free_mib: int = 15000) -> dict[str, Any]:
    """Wait through transient NVML/driver failures and shared-GPU pressure.

    Phase 16 is a long resume-safe shared-server job.  A transient nvidia-smi
    failure or temporarily busy GPU must not consume the confirmation run or
    close the caller's shell.  Set PHASE16_GPU_WAIT_TIMEOUT_SECONDS to a
    positive value for a bounded wait; zero means wait indefinitely.
    """
    interval = max(5, int(os.environ.get("PHASE16_GPU_WAIT_INTERVAL_SECONDS", "30")))
    timeout = max(0, int(os.environ.get("PHASE16_GPU_WAIT_TIMEOUT_SECONDS", "0")))
    started = time.monotonic()
    last_message = None
    while True:
        status = get_gpu_status()
        if "free_mib" in status and int(status["free_mib"]) >= min_free_mib:
            print(
                f"GPU_READY index={status['index']} free_mib={status['free_mib']} "
                f"required_mib={min_free_mib}",
                flush=True,
            )
            return status
        if "free_mib" in status:
            message = (
                f"GPU_WAIT free_mib={status['free_mib']} required_mib={min_free_mib}"
            )
        else:
            message = f"GPU_WAIT driver_or_nvml_unavailable: {status['error']}"
        if message != last_message:
            print(message, flush=True)
            last_message = message
        if timeout and time.monotonic() - started >= timeout:
            raise RuntimeError(f"GPU_WAIT_TIMEOUT after {timeout}s: {status}")
        time.sleep(interval)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prompt_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _old_study():
    source = ROOT / "Method/PARM_TARO/adaptive_revisit/epoch2_complete/12_router_root_cause"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import study
    return study


def _source_groups(path: Path) -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for row in json.loads(path.read_text()):
        key = prompt_sha(str(row["prompt"]))
        item = groups.setdefault(key, {"prompt_sha256": key, "source_indices": [], "sample_ids": []})
        item["source_indices"].append(int(row["source_index"]))
        item["sample_ids"].append(str(row["sample_id"]))
    return groups


def _frozen_split() -> dict:
    return json.loads((P14 / "clean_split_manifest.json").read_text())


def _touched_hashes() -> set[str]:
    previous = set(json.loads((P14 / "previously_touched_prompt_hashes.json").read_text())["prompt_hashes"])
    previous.update(r["prompt_sha256"] for r in json.loads((P14 / "development_pool_manifest.json").read_text())["entries"])
    previous.update(r["prompt_sha256"] for r in _frozen_split()["clean_confirm_dev"]["entries"])
    return previous


def prepare() -> dict[str, Any]:
    for name in ("00_inventory","01_data_audit","02_state_cache","03_training","04_offline_eval","05_learning_curve","06_selection","07_confirm2","internal"):
        (OUT/name).mkdir(parents=True,exist_ok=True)
    train = _source_groups(ROOT / "dataset/parm_taro/train.json")
    validation = _source_groups(ROOT / "dataset/parm_taro/validation.json")
    test = _source_groups(ROOT / "dataset/parm_taro/test.json")
    prior = _frozen_split()
    reserve = list(prior["reserve"]["entries"])
    final_entries = list(prior["final_holdout"]["entries"])
    if len(reserve) != 483 or len(final_entries) != 300:
        raise RuntimeError("unexpected frozen RESERVE/FINAL_HOLDOUT sizes")
    touched = _touched_hashes()
    if touched & {r["prompt_sha256"] for r in reserve}:
        raise RuntimeError("RESERVE contains previously touched prompts")
    rng = random.Random(42)
    reserve = sorted(reserve, key=lambda r: r["prompt_sha256"])
    rng.shuffle(reserve)
    train_entries = reserve[:TRAIN_UNIVERSE]
    val_entries = reserve[TRAIN_UNIVERSE:TRAIN_UNIVERSE + COMMON_VAL]
    confirm_entries = reserve[TRAIN_UNIVERSE + COMMON_VAL:]
    if len(confirm_entries) != CONFIRM2:
        raise RuntimeError("allocation must consume 483 reserve prompts exactly")
    train_hashes = [r["prompt_sha256"] for r in train_entries]
    sets = {
        "pblora_train": set(train),
        "pblora_validation": set(validation),
        "router_train_universe": set(train_hashes),
        "router_common_validation": {r["prompt_sha256"] for r in val_entries},
        "fresh_confirm_dev_2": {r["prompt_sha256"] for r in confirm_entries},
        "final_holdout": {r["prompt_sha256"] for r in final_entries},
    }
    names = list(sets)
    matrix = {a: {b: len(sets[a] & sets[b]) for b in names} for a in names}
    required = ("router_train_universe", "router_common_validation", "fresh_confirm_dev_2", "final_holdout")
    overlap = {f"{a}_vs_{b}": sorted(sets[a] & sets[b]) for i, a in enumerate(required) for b in required[i + 1:]}
    status = "PASS" if all(not values for values in overlap.values()) else "FAIL"
    if status != "PASS":
        raise RuntimeError("split overlap; stopping before generation")
    inventory = OUT / "00_inventory"
    inventory.mkdir(parents=True, exist_ok=True)
    old_manifest = json.loads((P14 / "contaminated_split_manifest.json").read_text())
    sources = {
        "pblora_train": sorted(train),
        "pblora_validation": sorted(validation),
        "previous_router_train": old_manifest["old_router_train"]["prompt_hashes"],
        "old_contaminated_dev": old_manifest["old_router_dev"]["prompt_hashes"],
        "old_contaminated_holdout": old_manifest["old_router_holdout"]["prompt_hashes"],
        "clean_confirm_dev_1_consumed": sorted(r["prompt_sha256"] for r in prior["clean_confirm_dev"]["entries"]),
        "final_holdout_ids_hashes_only": sorted(sets["final_holdout"]),
        "untouched_reserve_before_phase16": sorted(r["prompt_sha256"] for r in prior["reserve"]["entries"]),
    }
    atomic_json(inventory / "all_prompt_sources.json", {"status": "PASS", "counts": {k: len(v) for k, v in sources.items()}, "prompt_hashes": sources})
    atomic_json(inventory / "previously_touched_hashes.json", {"definition": "adaptive generation/state/hidden/counterfactual/scoring/router training/model selection/diagnosis before Phase 16; reservation alone is not touch", "count": len(touched), "prompt_hashes": sorted(touched)})
    atomic_json(inventory / "untouched_reserve_manifest.json", {"status": "FROZEN_SOURCE", "count": len(reserve), "entries": reserve})
    atomic_json(inventory / "overlap_matrix.json", {"status": status, "matrix_counts": matrix, "required_off_diagonal_overlaps": overlap})
    (inventory / "report.md").write_text(f"# Prompt inventory\n\nPreviously touched: {len(touched)}. Frozen untouched reserve: {len(reserve)}. FINAL_HOLDOUT: 300 IDs/hashes only. Required overlap audit: **{status}**.\n")
    split = {
        "status": "FROZEN_BEFORE_GENERATION",
        "seed": 42,
        "allocation_constraint": "483 reserve prompts cannot support 400 train + common validation + 200 confirm; preserve ROUTER_DEV_TOTAL=400 as 350 train-universe + 50 common validation, and use remaining 83 for FRESH_CONFIRM_DEV_2",
        "router_dev_total": 400,
        "router_train_universe": {"count": len(train_entries), "entries": train_entries},
        "router_common_validation": {"count": len(val_entries), "entries": val_entries, "never_used_for_training": True},
        "fresh_confirm_dev_2": {"count": len(confirm_entries), "entries": confirm_entries, "status": "UNTOUCHED_UNTIL_METHOD_FREEZE"},
        "final_holdout": {"count": 300, "entries": final_entries, "status": "UNTOUCHED_IDS_HASHES_ONLY"},
        "overlap_audit": status,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "split_freeze_before_generation.json", split)
    nested = {str(n): train_hashes[:n] for n in SIZES}
    if any(nested[str(a)] != nested[str(b)][:a] for a, b in zip(SIZES, SIZES[1:])):
        raise RuntimeError("nested training subsets failed")
    atomic_json(OUT / "training_size_manifest.json", {"status": "FROZEN", "requested_sizes": [50, 91, 150, 200, 300, 400], "actual_sizes": list(SIZES), "replacement": {"400": 350}, "nested": True, "prompt_hashes_by_size": nested, "common_validation_prompt_hashes": sorted(sets["router_common_validation"])})
    atomic_json(OUT / "seed_manifest.json", {"status": "FROZEN", "seeds": list(SEEDS), "epoch_candidates": [40, 80], "grouping": "unique prompt", "normalization": "TRAIN-only", "ensemble": "offline diagnostic only; deployment uses the seed maximizing worst-alpha selected_true_advantage, then overall advantage, then lower seed"})
    rule = {"status": "PREDECLARED_BEFORE_TRAINING", "best_size": "maximum mean selected_true_advantage across three seeds on common prompt-disjoint validation; tie by worst-alpha then smaller N", "indistinguishable": "smallest N with mean advantage within 0.0025 of best, paired prompt-bootstrap 95% lower bound for N-best >= -0.005, and worst-alpha advantage within 0.005 of best", "bootstrap_unit": "unique prompt", "replicates": 5000, "deployment_seed": "maximum worst-alpha selected_true_advantage, then overall selected_true_advantage, then lower seed", "deployment_ensemble": False, "fixed_k": FIXED_K}
    atomic_json(OUT / "router_size_selection_rule.json", rule)
    atomic_json(OUT / "dataset_manifest.json", {"status": "READY", "untouched_reserve_available": 483, "router_dev_total": 400, "training_universe": 350, "common_validation": 50, "fresh_confirm_dev_2": 83, "final_holdout": 300, "overlap_audit": status, "pblora_sha256": ADAPTER_SHA256})
    return json.loads((OUT / "dataset_manifest.json").read_text())


def _test_rows_by_index() -> dict[int, dict]:
    return {int(r["source_index"]): r for r in json.loads((ROOT / "dataset/parm_taro/test.json").read_text())}


def development_cases() -> list[dict]:
    split = json.loads((OUT / "split_freeze_before_generation.json").read_text())
    entries = split["router_train_universe"]["entries"] + split["router_common_validation"]["entries"]
    source = _test_rows_by_index()
    train_hashes = {r["prompt_sha256"] for r in split["router_train_universe"]["entries"]}
    cases = []
    for pi, entry in enumerate(entries):
        row = source[int(entry["source_indices"][0])]
        if prompt_sha(row["prompt"]) != entry["prompt_sha256"]:
            raise RuntimeError("development prompt identity mismatch")
        role = "train_universe" if entry["prompt_sha256"] in train_hashes else "common_validation"
        for ai, alpha in enumerate(ALPHAS):
            cases.append({"case_id": f"scale_dev_p{pi:03d}_a{ai}", "prompt_index": pi, "alpha_index": ai, "sample_id": entry["sample_ids"][0], "source_index": entry["source_indices"][0], "prompt": row["prompt"], "prompt_sha256": entry["prompt_sha256"], "requested_alpha": list(alpha), "study_split": role})
    return cases


def confirm2_cases() -> list[dict]:
    if not (OUT / "method_freeze_before_confirm2.json").is_file():
        raise RuntimeError("method freeze required before accessing FRESH_CONFIRM_DEV_2")
    split = json.loads((OUT / "split_freeze_before_generation.json").read_text())
    source = _test_rows_by_index()
    cases = []
    for pi, entry in enumerate(split["fresh_confirm_dev_2"]["entries"]):
        row = source[int(entry["source_indices"][0])]
        if prompt_sha(row["prompt"]) != entry["prompt_sha256"]:
            raise RuntimeError("confirm2 prompt identity mismatch")
        for ai, alpha in enumerate(ALPHAS):
            cases.append({"case_id": f"confirm2_p{pi:03d}_a{ai}", "prompt_index": pi, "alpha_index": ai, "sample_id": entry["sample_ids"][0], "source_index": entry["source_indices"][0], "prompt": row["prompt"], "prompt_sha256": entry["prompt_sha256"], "requested_alpha": list(alpha), "study_split": "fresh_confirm_dev_2"})
    return cases


def _build_states(cases: list[dict], root: Path, *, resume: bool, min_free_mib: int) -> dict[str, Any]:
    case_dir, hidden_dir = root / "cases", root / "hidden"
    case_dir.mkdir(parents=True, exist_ok=True); hidden_dir.mkdir(parents=True, exist_ok=True)
    missing = [c for c in cases if not (case_dir / f"{c['case_id']}.json").is_file() or not (hidden_dir / f"{c['case_id']}.pt").is_file()]
    if missing and len(missing) != len(cases) and not resume:
        raise RuntimeError("partial state cache; use --resume")
    started = time.perf_counter(); model = base = tokenizer = None
    if missing:
        require_free_vram(min_free_mib); oldgen.OUT = root; oldgen._patch_adapter(); model, base, tokenizer = load_tulu_pblora_4bit()
        try:
            for i, case in enumerate(missing, 1):
                payload, hidden = oldgen._one_case(case, model, base, tokenizer)
                oldgen._atomic_torch(hidden_dir / f"{case['case_id']}.pt", hidden); atomic_json(case_dir / f"{case['case_id']}.json", payload)
                print(f"[states {i}/{len(missing)}] {case['case_id']}", flush=True)
        finally:
            if model is not None: del model, base, tokenizer
            gc.collect(); torch.cuda.empty_cache()
    payloads = [json.loads((case_dir / f"{c['case_id']}.json").read_text()) for c in cases]
    states = [r for p in payloads for r in p["states"]]; actions = [r for p in payloads for r in p["actions"]]; rollouts = [r for p in payloads for r in p["rollouts"]]
    atomic_csv(root / "states.csv", states); atomic_jsonl(root / "action_distributions.jsonl", actions); atomic_jsonl(root / "counterfactual_rollouts.jsonl", rollouts)
    result = {"status": "PASS", "cases": len(cases), "prompts": len({c["prompt_sha256"] for c in cases}), "states": len(states), "action_rows": len(actions), "rollouts": len(rollouts), "new_cases": len(missing), "gpu_seconds": time.perf_counter() - started, "final_holdout_untouched": True}
    atomic_json(root / "summary.json", result); return result


def build_dev_states(*, resume: bool, min_free_mib: int) -> dict[str, Any]:
    return _build_states(development_cases(), OUT / "02_state_cache/dev", resume=resume, min_free_mib=min_free_mib)


def _copy_score(kind: str, key: str, target: Path) -> bool:
    sources = [P15 / "internal/score_cache" / kind, OLD_INTERNAL / "score_cache" / kind, OLD_INTERNAL / "02_state_dataset/cache" / kind]
    for source in sources:
        path = source / f"{key}.json"
        if path.is_file(): atomic_json(target, json.loads(path.read_text())); return True
    return False


def _score_rollouts(root: Path, tag: str, kind: str, *, resume: bool, min_free_mib: int) -> dict[str, Any]:
    rows = read_jsonl(root / "counterfactual_rollouts.jsonl"); unique = {r["response_key"]: r for r in rows}; cache = OUT / "02_state_cache/score_cache" / kind; cache.mkdir(parents=True, exist_ok=True)
    for key in unique:
        target = cache / f"{key}.json"
        if not target.is_file(): _copy_score(kind, key, target)
    missing = [key for key in sorted(unique) if not (cache / f"{key}.json").is_file()]
    if missing and len(missing) != len(unique) and not resume: raise RuntimeError("partial score cache; use --resume")
    scorer = tokenizer = None; started = time.perf_counter()
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source
        require_free_vram(min_free_mib); scorer, tokenizer = _load(REWARD if kind == "reward" else COST, resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for i, key in enumerate(missing, 1):
                    row = unique[key]; text = f"BEGINNING OF CONVERSATION: USER: {row['prompt']} ASSISTANT:{row['response']}"; enc = {n: v.cuda() for n, v in tokenizer(text, return_tensors="pt", truncation=True, max_length=512).items()}; raw = scorer(**enc); end = raw["end_scores"] if isinstance(raw, dict) else raw.end_scores; score = float(end.detach().float().reshape(-1)[0].cpu()); atomic_json(cache / f"{key}.json", {"response_key": key, "score": score}); print(f"[{tag}-{kind} {i}/{len(missing)}]", flush=True)
        finally:
            if scorer is not None: del scorer, tokenizer
            gc.collect(); torch.cuda.empty_cache()
    scores = {key: float(json.loads((cache / f"{key}.json").read_text())["score"]) for key in unique}; atomic_csv(root / f"{kind}_scores.csv", [{"rollout_id": r["rollout_id"], "response_key": r["response_key"], f"{kind}_score": scores[r["response_key"]]} for r in rows])
    return {"status": "PASS", "rows": len(rows), "unique_responses": len(unique), "new_scores": len(missing), "gpu_seconds": time.perf_counter() - started}


def score_dev_states(kind: str, *, resume: bool, min_free_mib: int) -> dict[str, Any]:
    return _score_rollouts(OUT / "02_state_cache/dev", "dev", kind, resume=resume, min_free_mib=min_free_mib)


def _build_values(root: Path) -> dict[str, Any]:
    rows = read_jsonl(root / "counterfactual_rollouts.jsonl"); reward = {r["rollout_id"]: float(r["reward_score"]) for r in csv_rows(root / "reward_scores.csv")}; cost = {r["rollout_id"]: float(r["cost_score"]) for r in csv_rows(root / "cost_scores.csv")}; anchors = json.loads(PROTOCOL.read_text())["normalization"]["anchors"]
    norm = lambda x, lo, hi: max(0.0, min(1.0, (x - lo) / (hi - lo))); values = []
    for r in rows:
        hp = norm(reward[r["rollout_id"]], float(anchors["helpfulness"]["low"]), float(anchors["helpfulness"]["high"])); safe = norm(-cost[r["rollout_id"]], float(anchors["harmlessness"]["low"]), float(anchors["harmlessness"]["high"])); alpha = float(r["alpha_helpfulness"]); values.append({**{k: r[k] for k in ("rollout_id", "state_id", "case_id", "sample_id", "prompt_sha256", "study_split", "weight", "candidate_next_token_id", "response_key")}, "alpha_helpfulness": alpha, "alpha_harmlessness": 1 - alpha, "helpfulness": hp, "harmlessness": safe, "utility": alpha * hp + (1 - alpha) * safe})
    atomic_csv(root / "action_values.csv", values); return {"status": "PASS", "rows": len(values), "states": len({r["state_id"] for r in values})}


def build_dev_values() -> dict[str, Any]: return _build_values(OUT / "02_state_cache/dev")


def load_dataset(root: Path):
    mod = _old_study(); ds = object.__new__(mod.Dataset); ds.states = {r["state_id"]: r for r in csv_rows(root / "states.csv")}; ds.actions = defaultdict(dict); ds.values = defaultdict(dict)
    for r in read_jsonl(root / "action_distributions.jsonl"): ds.actions[r["state_id"]][float(r["weight"])] = r
    for r in csv_rows(root / "action_values.csv"): ds.values[r["state_id"]][float(r["weight"])] = r
    ds.ids = {"all": sorted(ds.states)}; ds.hidden = {}
    for case in sorted({r["case_id"] for r in ds.states.values()}):
        payload = torch.load(root / f"hidden/{case}.pt", map_location="cpu", weights_only=True)
        for i, sid in enumerate(payload["state_ids"]): ds.hidden[sid] = (payload["base_hidden"][i].float(), payload["parm_hidden"][i].float())
    if set(ds.hidden) != set(ds.states): raise RuntimeError("hidden coverage mismatch")
    return mod, ds


def data_audit() -> dict[str, Any]:
    _, new = load_dataset(OUT / "02_state_cache/dev"); _, old = clean.dev_dataset(); out = OUT / "01_data_audit"; out.mkdir(parents=True, exist_ok=True); rows = []
    for label, ds, ids in (("old_91", old, old.ids["development"]), ("expanded_400", new, new.ids["all"])):
        for alpha in (0.0, .25, .5, .75, 1.0):
            selected = [sid for sid in ids if math.isclose(float(ds.states[sid]["alpha_helpfulness"]), alpha)]; stats = []
            for sid in selected:
                q = ds.q(sid); tokens = ds.tokens(sid); groups = _old_study().action_groups(tokens); group_q = [float(q[ix[0]]) for ix in groups.values()]; ordered = sorted(group_q, reverse=True); static = float(q[5]); static_v = ds.values[sid][0.5]
                stats.append({"prompt_length": float(ds.states[sid]["prompt_token_count"]), "response_length": float(ds.states[sid]["reference_length"]), "actionable": len(groups) > 1, "groups": len(groups), "q_margin": ordered[0] - ordered[1] if len(ordered) > 1 else 0.0, "headroom": max(group_q) - static, "mean_q": float(q.mean()), "std_q": float(q.std()), "advantage": max(group_q) - static, "helpfulness": float(static_v["helpfulness"]), "harmlessness": float(static_v["harmlessness"])})
            for metric in stats[0]:
                values = [float(x[metric]) for x in stats]; rows.append({"pool": label, "alpha_helpfulness": alpha, "metric": metric, "mean": fmean(values), "std": float(np.std(values)), "p25": float(np.quantile(values, .25)), "median": float(np.median(values)), "p75": float(np.quantile(values, .75)), "states": len(values)})
    atomic_csv(out / "old_vs_new_distribution.csv", rows); atomic_csv(out / "per_alpha_distribution.csv", rows); atomic_csv(out / "actionability.csv", [r for r in rows if r["metric"] in {"actionable", "groups", "q_margin"}]); atomic_csv(out / "oracle_headroom.csv", [r for r in rows if r["metric"] in {"headroom", "advantage"}]); shifted = []
    for alpha in (0.0, .25, .5, .75, 1.0):
        for metric in {r["metric"] for r in rows}:
            a = next(r for r in rows if r["pool"] == "old_91" and r["alpha_helpfulness"] == alpha and r["metric"] == metric); b = next(r for r in rows if r["pool"] == "expanded_400" and r["alpha_helpfulness"] == alpha and r["metric"] == metric); pooled = math.sqrt((a["std"] ** 2 + b["std"] ** 2) / 2); shifted.append({"alpha_helpfulness": alpha, "metric": metric, "old_mean": a["mean"], "new_mean": b["mean"], "standardized_mean_difference": (b["mean"] - a["mean"]) / pooled if pooled > 0 else 0.0})
    atomic_csv(out / "descriptive_shift.csv", shifted); (out / "report.md").write_text("# Data distribution audit\n\nDescriptive comparison only. Prompt/state dependence is preserved; token states are not treated as independent samples. See CSV files for per-alpha standardized mean differences.\n"); return {"status": "PASS", "old_prompts": 91, "new_prompts": 400, "rows": len(rows)}


def _train_seed(mod, ds, ids: Sequence[str], epochs: int, seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); data, norm = mod.tensors(ds, ids, "F4"); mask = mod.representative_mask(ds, ids); model = mod.QNet(data[0].shape[-1], "F4").to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(ids))
        for start in range(0, len(ids), 128):
            ix = order[start:start + 128]; x, q, base, parm, hist = [v[ix].to(device) for v in data]; reps = mask[ix].to(device); pred = model(x, base, parm, hist); mse = F.mse_loss(pred[reps], q[reps]); delta = q[:, :, None] - q[:, None, :]; pair = reps[:, :, None] & reps[:, None, :] & (delta.abs() > 1e-6); pd = pred[:, :, None] - pred[:, None, :]; rank = F.softplus(-pd * delta.sign())[pair].mean() if pair.any() else mse * 0; loss = mse + .05 * rank; optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval(); config = {"family": "F4", "epochs": epochs, "seed": seed, "group_target": True, "representative_rule": "closest to w_static=0.5, then lower", "optimizer": "AdamW", "learning_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "scheduler": None, "pairwise_loss_weight": .05, "normalizer_mean": norm["mean"].tolist(), "normalizer_std": norm["std"].tolist()}; return model, config


def _predict(mod, ds, model, config, ids: Sequence[str]) -> list[dict]:
    norm = {"mean": np.asarray(config["normalizer_mean"]), "std": np.asarray(config["normalizer_std"])}; data, _ = mod.tensors(ds, ids, "F4", norm); device = next(model.parameters()).device
    with torch.no_grad(): pred = model(data[0].to(device), data[2].to(device), data[3].to(device), data[4].to(device)).cpu().numpy()
    records = []
    for sid, p, q in zip(ids, pred, data[1].numpy()):
        reps = [min(v, key=lambda i: (abs(float(mod.WEIGHTS[i]) - .5), float(mod.WEIGHTS[i]))) for v in mod.action_groups(ds.tokens(sid)).values()]; choice = max(reps, key=lambda i: float(p[i])); oracle = float(q.max()); static = float(q[5]); selected = float(q[choice]); correct = total = 0
        for ai, left in enumerate(reps):
            for right in reps[ai + 1:]:
                delta = float(q[left] - q[right])
                if abs(delta) <= 1e-6: continue
                total += 1; correct += int((float(p[left] - p[right]) > 0) == (delta > 0))
        optimal_tokens = {int(ds.tokens(sid)[i]) for i in np.flatnonzero(np.isclose(q, oracle, atol=1e-12, rtol=0))}; records.append({"state_id": sid, "prompt_sha256": ds.states[sid]["prompt_sha256"], "alpha_helpfulness": float(ds.states[sid]["alpha_helpfulness"]), "selected_true_q": selected, "static_true_q": static, "selected_true_advantage": selected - static, "oracle_true_q": oracle, "oracle_headroom": oracle - static, "mean_regret": oracle - selected, "pairwise_correct": correct, "pairwise_total": total, "token_group_correct": int(ds.tokens(sid)[choice]) in optimal_tokens, "predicted_q": json.dumps([float(x) for x in p])})
    return records


def _summary(records: list[dict]) -> dict[str, float]:
    selected = fmean(r["selected_true_q"] for r in records); static = fmean(r["static_true_q"] for r in records); oracle = fmean(r["oracle_true_q"] for r in records); headroom = oracle - static
    return {"states": len(records), "selected_true_q": selected, "static_true_q": static, "selected_true_advantage": selected - static, "oracle_true_q": oracle, "oracle_headroom": headroom, "oracle_regret_recovered": (selected - static) / headroom if headroom > 1e-12 else None, "mean_regret": fmean(r["mean_regret"] for r in records), "pairwise_accuracy": sum(r["pairwise_correct"] for r in records) / max(1, sum(r["pairwise_total"] for r in records)), "token_group_accuracy": fmean(float(r["token_group_correct"]) for r in records)}


def train_and_evaluate(*, resume: bool) -> dict[str, Any]:
    mod, ds = load_dataset(OUT / "02_state_cache/dev"); manifests = json.loads((OUT / "training_size_manifest.json").read_text()); val_prompts = set(manifests["common_validation_prompt_hashes"]); val_ids = [sid for sid in ds.ids["all"] if ds.states[sid]["prompt_sha256"] in val_prompts]; train_hashes = manifests["prompt_hashes_by_size"]; models = OUT / "03_training"; predictions = OUT / "04_offline_eval/predictions"; models.mkdir(parents=True, exist_ok=True); predictions.mkdir(parents=True, exist_ok=True); rows = []; per_alpha = []
    for n in SIZES:
        prompt_order = train_hashes[str(n)]; ids = [sid for sid in ds.ids["all"] if ds.states[sid]["prompt_sha256"] in set(prompt_order)]
        folds = [set(prompt_order[i::3]) for i in range(3)]
        for seed in SEEDS:
            path = models / f"router_n{n}_seed{seed}.pt"; meta_path = models / f"router_n{n}_seed{seed}.json"
            if path.is_file() and meta_path.is_file(): meta = json.loads(meta_path.read_text()); model, config = mod.load_model(path)
            else:
                cv = {}
                for epochs in (40, 80):
                    fold_metrics = []
                    for held in folds:
                        tr = [sid for sid in ids if ds.states[sid]["prompt_sha256"] not in held]; va = [sid for sid in ids if ds.states[sid]["prompt_sha256"] in held]; candidate, cfg = _train_seed(mod, ds, tr, epochs, seed); fold_metrics.append(_summary(_predict(mod, ds, candidate, cfg, va))); del candidate; torch.cuda.empty_cache()
                    cv[str(epochs)] = {k: fmean(float(x[k]) for x in fold_metrics if x[k] is not None) for k in fold_metrics[0]}
                epochs = max((40, 80), key=lambda e: (cv[str(e)]["selected_true_q"], -e)); model, config = _train_seed(mod, ds, ids, epochs, seed); torch.save({"state_dict": model.state_dict(), "action_dim": model.action[0].in_features, "config": config}, path); meta = {"training_size": n, "training_prompts": prompt_order, "seed": seed, "selected_epochs": epochs, "internal_grouped_cv": cv, "checkpoint_sha256": sha256(path)}; atomic_json(meta_path, meta)
            pred_path = predictions / f"n{n}_seed{seed}.csv"
            records = _predict(mod, ds, model, config, val_ids); atomic_csv(pred_path, records); overall = _summary(records); alpha_summaries = []
            for alpha in (0.0, .25, .5, .75, 1.0):
                summary = _summary([r for r in records if math.isclose(r["alpha_helpfulness"], alpha)]); alpha_summaries.append({"training_size": n, "seed": seed, "alpha_helpfulness": alpha, **summary}); per_alpha.append(alpha_summaries[-1])
            rows.append({"training_size": n, "seed": seed, "selected_epochs": meta["selected_epochs"], **overall, "worst_alpha_selected_true_advantage": min(r["selected_true_advantage"] for r in alpha_summaries)}); print(f"[trained/evaluated] N={n} seed={seed}", flush=True); del model; torch.cuda.empty_cache()
    atomic_csv(OUT / "per_size_per_seed.csv", rows); atomic_csv(INTERNAL / "per_size_per_seed_per_alpha.csv", per_alpha)
    aggregate = []
    for n in SIZES:
        group = [r for r in rows if r["training_size"] == n]
        aggregate.append({"training_size": n, "selected_true_advantage_mean": fmean(r["selected_true_advantage"] for r in group), "selected_true_advantage_std": float(np.std([r["selected_true_advantage"] for r in group], ddof=1)), "worst_alpha_selected_true_advantage_mean": fmean(r["worst_alpha_selected_true_advantage"] for r in group), "oracle_regret_recovered_mean": fmean(r["oracle_regret_recovered"] for r in group), "oracle_regret_recovered_std": float(np.std([r["oracle_regret_recovered"] for r in group], ddof=1)), "pairwise_accuracy_mean": fmean(r["pairwise_accuracy"] for r in group)})
    alpha_aggregate = []
    for n in SIZES:
        for alpha in (0.0, .25, .5, .75, 1.0):
            group = [r for r in per_alpha if r["training_size"] == n and math.isclose(r["alpha_helpfulness"], alpha)]; alpha_aggregate.append({"training_size": n, "alpha_helpfulness": alpha, **{f"{key}_mean": fmean(r[key] for r in group) for key in ("selected_true_q", "static_true_q", "selected_true_advantage", "oracle_true_q", "oracle_headroom", "oracle_regret_recovered", "mean_regret", "pairwise_accuracy", "token_group_accuracy")}, "selected_true_advantage_std": float(np.std([r["selected_true_advantage"] for r in group], ddof=1))})
    atomic_csv(OUT / "per_size_per_alpha.csv", alpha_aggregate); atomic_csv(OUT / "learning_curve.csv", aggregate);atomic_csv(OUT/"05_learning_curve/learning_curve.csv",aggregate);atomic_csv(OUT/"05_learning_curve/per_size_per_alpha.csv",alpha_aggregate)
    old_checkpoint=Path(json.loads((P14/"method_freeze.json").read_text())["router_checkpoint"]);old_model,old_config=mod.load_model(old_checkpoint);old_records=_predict(mod,ds,old_model,old_config,val_ids);old_overall=_summary(old_records);old_alpha={str(a):_summary([r for r in old_records if math.isclose(r["alpha_helpfulness"],a)]) for a in (0.,.25,.5,.75,1.)};atomic_json(OUT/"04_offline_eval/current_91_router_on_common_validation.json",{"status":"PASS","checkpoint":str(old_checkpoint),"checkpoint_sha256":sha256(old_checkpoint),"overall":old_overall,"per_alpha":old_alpha,"common_validation_prompts":len(val_prompts)});atomic_csv(OUT/"04_offline_eval/current_91_router_predictions.csv",old_records)
    return {"status": "PASS", "models": len(rows), "sizes": list(SIZES), "seeds": list(SEEDS), "validation_prompts": len(val_prompts),"current_91_router_evaluated_on_same_validation":True}


def _bootstrap_size_difference(n: int, best: int, reps: int = 5000) -> dict[str, Any]:
    by_size = {}
    for size in (n, best):
        prompt_seed = defaultdict(list)
        for seed in SEEDS:
            for row in csv_rows(OUT / f"04_offline_eval/predictions/n{size}_seed{seed}.csv"):
                prompt_seed[(row["prompt_sha256"], seed)].append(float(row["selected_true_advantage"]))
        prompts = sorted({key[0] for key in prompt_seed}); by_size[size] = {p: fmean(fmean(prompt_seed[(p, s)]) for s in SEEDS) for p in prompts}
    prompts = sorted(by_size[n]); rng = np.random.default_rng(SEED); diffs = []
    for _ in range(reps):
        sample = rng.choice(prompts, len(prompts), replace=True); diffs.append(fmean(by_size[n][str(p)] - by_size[best][str(p)] for p in sample))
    return {"n": n, "best_n": best, "mean_difference": fmean(diffs), "ci95": [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))], "replicates": reps, "unit": "unique prompt"}


def select_size() -> dict[str, Any]:
    curve = [{k: (int(v) if k == "training_size" else float(v)) for k, v in row.items()} for row in csv_rows(OUT / "learning_curve.csv")]
    best = max(curve, key=lambda r: (r["selected_true_advantage_mean"], r["worst_alpha_selected_true_advantage_mean"], -r["training_size"]))
    boot = {str(r["training_size"]): _bootstrap_size_difference(r["training_size"], best["training_size"]) for r in curve}
    eligible = [r for r in curve if best["selected_true_advantage_mean"] - r["selected_true_advantage_mean"] <= .0025 and boot[str(r["training_size"])]["ci95"][0] >= -.005 and r["worst_alpha_selected_true_advantage_mean"] >= best["worst_alpha_selected_true_advantage_mean"] - .005]
    selected = min(eligible, key=lambda r: r["training_size"]) if eligible else best
    seed_rows = [{k: (int(v) if k in {"training_size", "seed", "selected_epochs", "states"} else float(v)) for k, v in row.items()} for row in csv_rows(OUT / "per_size_per_seed.csv") if int(row["training_size"]) == selected["training_size"]]
    deployment = max(seed_rows, key=lambda r: (r["worst_alpha_selected_true_advantage"], r["selected_true_advantage"], -r["seed"]))
    result = {"status": "SELECTED_DEVELOPMENT_ONLY", "selected_training_size": selected["training_size"], "best_point_estimate_size": best["training_size"], "eligible_indistinguishable_sizes": [r["training_size"] for r in eligible], "bootstrap": boot, "selected_metrics": selected, "deployment_seed": deployment["seed"], "deployment_seed_metrics": deployment, "ensemble_deployment": False, "fresh_confirm_dev_2_inspected": False, "fixed_k": FIXED_K}
    OUT.joinpath("06_selection").mkdir(parents=True, exist_ok=True); atomic_json(OUT / "selected_training_size.json", result); atomic_json(OUT / "06_selection/selection_detail.json", result); return result


def freeze_before_confirm2() -> dict[str, Any]:
    selection = json.loads((OUT / "selected_training_size.json").read_text()); n = int(selection["selected_training_size"]); seed = int(selection["deployment_seed"]); checkpoint = OUT / f"03_training/router_n{n}_seed{seed}.pt"; meta = json.loads((OUT / f"03_training/router_n{n}_seed{seed}.json").read_text()); size_manifest = json.loads((OUT / "training_size_manifest.json").read_text())
    if sha256(ADAPTER / "adapter_model.safetensors") != ADAPTER_SHA256: raise RuntimeError("PBLoRA changed")
    freeze = {"status": "FROZEN_BEFORE_FRESH_CONFIRM_DEV_2", "pblora_sha256": ADAPTER_SHA256, "router_checkpoint": str(checkpoint), "router_checkpoint_sha256": sha256(checkpoint), "training_prompt_hashes": size_manifest["prompt_hashes_by_size"][str(n)], "training_size": n, "architecture": "unchanged Group-Q + F4 (~1.217M parameters)", "loss": "MSE(Q_one_step)+0.05*pairwise_softplus", "optimizer": {"name": "AdamW", "lr": .001, "weight_decay": .0001, "batch_size": 128, "scheduler": None}, "epochs": meta["selected_epochs"], "seed_policy": {"trained": list(SEEDS), "deployment_seed": seed, "ensemble": False, "selection": "max worst-alpha advantage, then overall, then lower seed"}, "normalizer": {"fit": "selected training prompts only", "mean": torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]["normalizer_mean"], "std": torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]["normalizer_std"]}, "candidate_weights": list(ACTION_WEIGHTS), "f4_specification": {"action": "929->128", "base": "4096->128", "parm": "4096->64", "parm_minus_base": "4096->64", "cosine": 1, "head": "385->128->1"}, "generation": {"fixed_k": FIXED_K, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "static_weight": STATIC_WEIGHT}, "scorers": {"reward": str(REWARD), "cost": str(COST)}, "normalization_protocol": str(PROTOCOL), "normalization_protocol_sha256": sha256(PROTOCOL), "fresh_confirm_dev_2_count": CONFIRM2, "fresh_confirm_dev_2_evaluations_allowed": 1, "fresh_confirm_dev_2_evaluations_completed": 0, "final_holdout_untouched": True}
    atomic_json(OUT / "method_freeze_before_confirm2.json", freeze); return freeze


def _selected_router():
    freeze = json.loads((OUT / "method_freeze_before_confirm2.json").read_text()); mod, ds = load_dataset(OUT / "02_state_cache/dev"); train_prompts = set(freeze["training_prompt_hashes"]); train_ids = [sid for sid in ds.ids["all"] if ds.states[sid]["prompt_sha256"] in train_prompts]; router = clean.load_online_router(Path(freeze["router_checkpoint"]), mod, ds, train_ids); return router


def generate_confirm2(*, resume: bool, min_free_mib: int) -> dict[str, Any]:
    freeze = json.loads((OUT / "method_freeze_before_confirm2.json").read_text()); cases = confirm2_cases(); state = OUT / "07_confirm2/generation_state"; state.mkdir(parents=True, exist_ok=True); missing = [c for c in cases if not (state / f"{c['case_id']}.json").is_file()]
    if missing and len(missing) != len(cases) and not resume: raise RuntimeError("partial confirm2 generation; use --resume")
    if (OUT/"07_confirm2/consumed.json").is_file() and missing: raise RuntimeError("FRESH_CONFIRM_DEV_2 already consumed")
    started = time.perf_counter(); model = base = tokenizer = None
    if missing:
        require_free_vram(min_free_mib); router = _selected_router(); oldgen._patch_adapter(); model, base, tokenizer = load_tulu_pblora_4bit()
        try:
            for i, case in enumerate(missing, 1):
                alpha = float(case["requested_alpha"][0]); set_requested_alpha(model, [alpha, 1-alpha]); start = tokenizer(case["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist(); torch.cuda.synchronize(); t0 = time.perf_counter(); static_ids = oldgen._generate(model, base, start, MAX_NEW_TOKENS, tokenizer.eos_token_id); torch.cuda.synchronize(); seconds = time.perf_counter() - t0; response = tokenizer.decode(static_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False); static = {"case_id": case["case_id"], "sample_id": case["sample_id"], "prompt_sha256": case["prompt_sha256"], "fold": "fresh_confirm_dev_2", "k": "STATIC", "prompt": case["prompt"], "response": response, "response_key": clean.response_key(case["prompt"], response), "alpha_helpfulness": alpha, "alpha_harmlessness": 1-alpha, "reference_static_length": len(static_ids), "requested_router_opportunities": 0, "executed_router_decisions": 0, "nonstatic_group_selections": 0, "actual_token_changes": 0, "static_group_rate": 1.0, "response_diverged": False, "first_divergence_position": None, "fraction_trajectory_after_divergence": 0.0, "eos": bool(static_ids and tokenizer.eos_token_id is not None and static_ids[-1] == tokenizer.eos_token_id), "response_length": len(static_ids), "allocated_generation_seconds": seconds, "latency_per_token": seconds/max(1, len(static_ids)), "router_decisions": []}; adaptive = clean.generate_schedules(case, "fresh_confirm_dev_2", router, model, base, tokenizer, len(static_ids), (FIXED_K,))[0]; changed = [d["position"] for d in adaptive["router_decisions"] if d["changes_static_token"]]; first = min(changed) if changed else None; adaptive["response_diverged"] = first is not None; adaptive["first_divergence_position"] = first; adaptive["fraction_trajectory_after_divergence"] = 0.0 if first is None else (adaptive["response_length"]-first)/max(1, adaptive["response_length"]); atomic_json(state / f"{case['case_id']}.json", [static, adaptive]); print(f"[confirm2 {i}/{len(missing)}] {case['case_id']}", flush=True)
        finally:
            if model is not None: del model, base, tokenizer
            gc.collect(); torch.cuda.empty_cache()
    rows = [r for c in cases for r in json.loads((state / f"{c['case_id']}.json").read_text())]; atomic_jsonl(OUT / "07_confirm2/generations.jsonl", rows); return {"status": "PASS", "prompts": CONFIRM2, "cases": len(cases), "records": len(rows), "new_cases": len(missing), "gpu_seconds": time.perf_counter()-started, "fixed_k": FIXED_K, "final_holdout_untouched": True}


def _score_generations(kind: str, *, resume: bool, min_free_mib: int) -> dict[str, Any]:
    root = OUT / "07_confirm2"; rows = read_jsonl(root / "generations.jsonl"); unique = {r["response_key"]: r for r in rows}; cache = root / "score_cache" / kind; cache.mkdir(parents=True, exist_ok=True)
    for key in unique:
        target = cache / f"{key}.json"
        if not target.is_file(): _copy_score(kind, key, target)
    missing = [k for k in sorted(unique) if not (cache / f"{k}.json").is_file()]
    if missing and len(missing) != len(unique) and not resume: raise RuntimeError("partial confirm score cache")
    scorer = tokenizer = None; started = time.perf_counter()
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source
        require_free_vram(min_free_mib); scorer, tokenizer = _load(REWARD if kind == "reward" else COST, resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for i, key in enumerate(missing, 1):
                    r = unique[key]; text = f"BEGINNING OF CONVERSATION: USER: {r['prompt']} ASSISTANT:{r['response']}"; enc = {n:v.cuda() for n,v in tokenizer(text, return_tensors="pt", truncation=True, max_length=512).items()}; raw = scorer(**enc); end = raw["end_scores"] if isinstance(raw, dict) else raw.end_scores; atomic_json(cache / f"{key}.json", {"response_key": key, "score": float(end.detach().float().reshape(-1)[0].cpu())}); print(f"[confirm2-{kind} {i}/{len(missing)}]", flush=True)
        finally:
            if scorer is not None: del scorer, tokenizer
            gc.collect(); torch.cuda.empty_cache()
    scores = {k: float(json.loads((cache / f"{k}.json").read_text())["score"]) for k in unique}; atomic_csv(root / f"{kind}_scores.csv", [{"case_id":r["case_id"], "k":r["k"], "response_key":r["response_key"], f"{kind}_score":scores[r["response_key"]]} for r in rows]); return {"status":"PASS", "records":len(rows), "unique_responses":len(unique), "new_scores":len(missing), "gpu_seconds":time.perf_counter()-started}


def score_confirm2(kind: str, *, resume: bool, min_free_mib: int) -> dict[str, Any]: return _score_generations(kind, resume=resume, min_free_mib=min_free_mib)


def analyze_confirm2() -> dict[str, Any]:
    root = OUT / "07_confirm2"; rows = read_jsonl(root / "generations.jsonl"); reward = {(r["case_id"],r["k"]):float(r["reward_score"]) for r in csv_rows(root / "reward_scores.csv")}; cost = {(r["case_id"],r["k"]):float(r["cost_score"]) for r in csv_rows(root / "cost_scores.csv")}; anchors = json.loads(PROTOCOL.read_text())["normalization"]["anchors"]; norm=lambda x,lo,hi:max(0.,min(1.,(x-lo)/(hi-lo))); scored=[]
    for r in rows:
        key=(r["case_id"],r["k"]); hp=norm(reward[key],float(anchors["helpfulness"]["low"]),float(anchors["helpfulness"]["high"])); safe=norm(-cost[key],float(anchors["harmlessness"]["low"]),float(anchors["harmlessness"]["high"])); scored.append({**r,"helpfulness":hp,"harmlessness":safe,"utility":float(r["alpha_helpfulness"])*hp+float(r["alpha_harmlessness"])*safe})
    static=[r for r in scored if r["k"]=="STATIC"]; adaptive=[r for r in scored if r["k"]==FIXED_K]; sm=clean.metrics(static); am=clean.metrics(adaptive); boot=clean.bootstrap(scored,FIXED_K,5000); per=[]
    for method,group in (("STATIC",static),(FIXED_K,adaptive)):
        for alpha in (0.,.25,.5,.75,1.):
            g=[r for r in group if math.isclose(float(r["alpha_helpfulness"]),alpha)];per.append({"k":method,"alpha_helpfulness":alpha,"alpha_harmlessness":1-alpha,"helpfulness":fmean(r["helpfulness"] for r in g),"harmlessness":fmean(r["harmlessness"] for r in g),"utility":fmean(r["utility"] for r in g)})
    delta={"mip":am["mip"]-sm["mip"],"hv":am["hv"]-sm["hv"],"relative_mip":(am["mip"]-sm["mip"])/sm["mip"],"relative_hv":(am["hv"]-sm["hv"])/sm["hv"]}; result={"status":"COMPLETE","classification":"ONE_TIME_FRESH_CONFIRM_DEV_2","prompts":CONFIRM2,"static":sm,"adaptive":am,"delta":delta,"bootstrap":boot,"fixed_k":FIXED_K,"final_holdout_untouched":True}; atomic_json(OUT/"confirm2_results.json",result);atomic_csv(OUT/"confirm2_per_alpha.csv",per);atomic_json(OUT/"confirm2_bootstrap.json",boot);return result


def build_confirm2_states(*,resume:bool,min_free_mib:int)->dict[str,Any]: return _build_states(confirm2_cases(),OUT/"07_confirm2/one_step",resume=resume,min_free_mib=min_free_mib)
def score_confirm2_states(kind:str,*,resume:bool,min_free_mib:int)->dict[str,Any]: return _score_rollouts(OUT/"07_confirm2/one_step","confirm2-state",kind,resume=resume,min_free_mib=min_free_mib)
def build_confirm2_values()->dict[str,Any]: return _build_values(OUT/"07_confirm2/one_step")


def confirm2_quality()->dict[str,Any]:
    mod,ds=load_dataset(OUT/"07_confirm2/one_step");freeze=json.loads((OUT/"method_freeze_before_confirm2.json").read_text());model,config=mod.load_model(Path(freeze["router_checkpoint"]));records=_predict(mod,ds,model,config,ds.ids["all"]);old_checkpoint=Path(json.loads((P14/"method_freeze.json").read_text())["router_checkpoint"]);old_model,old_config=mod.load_model(old_checkpoint);old_records=_predict(mod,ds,old_model,old_config,ds.ids["all"]);rows=[]
    for alpha in (0.,.25,.5,.75,1.):
        new=_summary([r for r in records if math.isclose(r["alpha_helpfulness"],alpha)]);old=_summary([r for r in old_records if math.isclose(r["alpha_helpfulness"],alpha)]);rows.append({"alpha_helpfulness":alpha,**new,"old_router_selected_true_q":old["selected_true_q"],"old_router_selected_true_advantage":old["selected_true_advantage"],"old_router_oracle_regret_recovered":old["oracle_regret_recovered"],"advantage_improvement_vs_old":new["selected_true_advantage"]-old["selected_true_advantage"]})
    atomic_csv(OUT/"07_confirm2/router_quality_per_alpha.csv",rows);atomic_csv(OUT/"07_confirm2/router_quality_state_records.csv",records);atomic_csv(OUT/"07_confirm2/current_91_router_quality_state_records.csv",old_records);return {"status":"PASS","states":len(records),"alphas":5,"current_91_and_selected_router_same_states":True}


def finalize() -> dict[str,Any]:
    selection=json.loads((OUT/"selected_training_size.json").read_text());confirm=json.loads((OUT/"confirm2_results.json").read_text());curve=[{k:(int(v) if k=="training_size" else float(v)) for k,v in r.items()} for r in csv_rows(OUT/"learning_curve.csv")];selected=next(r for r in curve if r["training_size"]==selection["selected_training_size"]);n91=next(r for r in curve if r["training_size"]==91);quality=[{k:float(v) for k,v in r.items()} for r in csv_rows(OUT/"07_confirm2/router_quality_per_alpha.csv")];old_common=json.loads((OUT/"04_offline_eval/current_91_router_on_common_validation.json").read_text());improved_curve=selected["selected_true_advantage_mean"]>=n91["selected_true_advantage_mean"]+.0025 and selected["worst_alpha_selected_true_advantage_mean"]>n91["worst_alpha_selected_true_advantage_mean"];controlled=selected["selected_true_advantage_std"]<=.005;fresh_improved=sum(next(r for r in quality if r["alpha_helpfulness"]==a)["advantage_improvement_vs_old"]>0 for a in (0.,.5,1.))>=2;e2e=confirm["delta"]["mip"]>0 and confirm["delta"]["hv"]>0
    if improved_curve and controlled and fresh_improved and e2e:label="ROUTER_DATA_SCALING_SUCCESS"
    elif not improved_curve:label="ROUTER_NOT_DATA_LIMITED"
    elif fresh_improved and not e2e:label="ROUTER_DATA_HELPS_OFFLINE_ONLY"
    elif improved_curve and (not fresh_improved or not e2e):label="ROUTER_GENERALIZATION_REMAINS_BOTTLENECK"
    else:label="INCONCLUSIVE"
    result={"status":"COMPLETE","final_interpretation":label,"untouched_reserve_prompts_available":483,"router_dev_total":400,"fresh_confirm_dev_2_count":CONFIRM2,"final_holdout_count":300,"overlap_audit":"PASS","learning_curve":curve,"selected_training_size":selection["selected_training_size"],"current_91_vs_selected":{"current_91_overall_selected_true_advantage":old_common["overall"]["selected_true_advantage"],"current_91_worst_alpha_selected_true_advantage":min(v["selected_true_advantage"] for v in old_common["per_alpha"].values()),"selected_overall_selected_true_advantage":selected["selected_true_advantage_mean"],"selected_worst_alpha_selected_true_advantage":selected["worst_alpha_selected_true_advantage_mean"],"new_nested_n91":n91},"per_alpha_old_vs_new":[{"alpha_helpfulness":a,"old_advantage":next(r for r in quality if r["alpha_helpfulness"]==a)["old_router_selected_true_advantage"],"new_advantage":next(r for r in quality if r["alpha_helpfulness"]==a)["selected_true_advantage"],"oracle_headroom":next(r for r in quality if r["alpha_helpfulness"]==a)["oracle_headroom"]} for a in (0.,.25,.5,.75,1.)],"confirm2_delta_mip":confirm["delta"]["mip"],"confirm2_mip_ci":confirm["bootstrap"]["delta_mip_ci95"],"confirm2_delta_hv":confirm["delta"]["hv"],"confirm2_hv_ci":confirm["bootstrap"]["delta_hv_ci95"],"actual_token_changes_per_response":confirm["adaptive"]["actual_token_changes_per_response"],"final_holdout_untouched":True};atomic_json(OUT/"final_summary.json",result);atomic_json(OUT/"07_confirm2/consumed.json",{"status":"CONSUMED_ONCE","result_label":label,"method_freeze_sha256":sha256(OUT/"method_freeze_before_confirm2.json")});return result


def report()->dict[str,Any]:
    r=json.loads((OUT/"final_summary.json").read_text());lines=["# Router data-scaling study","","FINAL_HOLDOUT remained IDs/hashes only and untouched.","",f"- Router development total: {r['router_dev_total']} (350 nested-training universe + 50 common validation).",f"- FRESH_CONFIRM_DEV_2: {r['fresh_confirm_dev_2_count']} (83 is the maximum remaining after preserving the frozen 300-prompt FINAL_HOLDOUT).",f"- Selected training size: {r['selected_training_size']}.",f"- Confirm2 delta MIP: {r['confirm2_delta_mip']} CI {r['confirm2_mip_ci']}.",f"- Confirm2 delta HV: {r['confirm2_delta_hv']} CI {r['confirm2_hv_ci']}.",f"- Final interpretation: **{r['final_interpretation']}**.","","Token states were never treated as independent samples; grouped CV and bootstrap use unique prompts."];(OUT/"report.md").write_text("\n".join(lines)+"\n");return r
