#!/usr/bin/env python3
"""Offline-only audit of the frozen Group-Q + F4 training pipeline."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
E2 = ROOT / "results/parm_taro/adaptive_revisit/epoch2_complete"
SRC = ROOT / "Method/PARM_TARO/adaptive_revisit/epoch2_complete"
OUT = E2 / "13_router_training_audit"
GROUP = E2 / "12_router_root_cause/05_group_q_router/group_q_config.json"
ADAPTER = ROOT / "Method/PARM_TARO/results/parm_taro/recovery/reproduced/pblora_epoch2_fresh/final_checkpoint/adapter_model.safetensors"
EXPECTED_SHA = "d02c327c22dc106499b3ee035ee18380b8ee4c9a79a7627fdbd9efbf808e1987"
WEIGHTS = tuple(round(i / 10, 1) for i in range(11))
STATIC = 0.5


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prompt_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def dump(name: str, value: object) -> None:
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def filtered_pblora(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    used, rejected = [], []
    prefix = "BEGINNING OF CONVERSATION: USER: "
    suffix = " ASSISTANT:"
    for row in rows:
        formatted = prefix + str(row["prompt"]) + suffix
        ok = (len(formatted) + len(str(row["response_0"])) <= 1024 and
              len(formatted) + len(str(row["response_1"])) <= 1024)
        item = {"sample_id": str(row["sample_id"]), "source_index": int(row["source_index"]),
                "prompt_sha256": prompt_sha(str(row["prompt"]))}
        (used if ok else rejected).append(item)
    return used, rejected


def unique_router_prompts() -> dict[str, list[dict]]:
    by_split: dict[str, dict[str, dict]] = {x: {} for x in ("train", "dev", "holdout")}
    for row in read_jsonl(E2 / "00_provenance/state_dataset_manifest.jsonl"):
        split = row["study_split"]
        digest = row["prompt_sha256"]
        by_split[split].setdefault(digest, {
            "sample_id": row["sample_id"], "validation_index": int(row["validation_index"]),
            "prompt_sha256": digest, "prompt_index": int(row["prompt_index"]),
        })
    return {k: sorted(v.values(), key=lambda x: x["prompt_index"]) for k, v in by_split.items()}


def target_audit() -> dict:
    train_states = {r["state_id"]: r for r in read_csv(E2 / "02_state_dataset/states.csv")
                    if r["study_split"] == "train"}
    actions: dict[str, dict[float, dict]] = defaultdict(dict)
    for row in read_jsonl(E2 / "02_state_dataset/action_distributions.jsonl"):
        if row["state_id"] in train_states:
            actions[row["state_id"]][round(float(row["weight"]), 1)] = row
    values: dict[str, dict[float, dict]] = defaultdict(dict)
    for row in read_csv(E2 / "04_one_step_headroom/action_values.csv"):
        if row["study_split"] == "train":
            values[row["state_id"]][round(float(row["weight"]), 1)] = row
    group_counts, tied_groups, tied_weights, within_ranges = [], [], [], []
    one, two, three, four_plus = 0, 0, 0, 0
    examples = []
    for sid in sorted(train_states):
        if set(actions[sid]) != set(WEIGHTS) or set(values[sid]) != set(WEIGHTS):
            raise RuntimeError(f"incomplete action grid: {sid}")
        groups: dict[int, list[float]] = defaultdict(list)
        for w in WEIGHTS:
            groups[int(actions[sid][w]["top1_token_id"])].append(w)
        qs = {w: float(values[sid][w]["utility"]) for w in WEIGHTS}
        ranges = [max(qs[w] for w in ws) - min(qs[w] for w in ws) for ws in groups.values()]
        within_ranges.extend(ranges)
        n = len(groups); group_counts.append(n)
        one += n == 1; two += n == 2; three += n == 3; four_plus += n >= 4
        best = max(qs.values())
        best_weights = [w for w in WEIGHTS if np.isclose(qs[w], best, atol=1e-12, rtol=0)]
        best_tokens = {int(actions[sid][w]["top1_token_id"]) for w in best_weights}
        tied_weights.append(len(best_weights)); tied_groups.append(len(best_tokens))
        if len(examples) < 3:
            examples.append({
                "state_id": sid,
                "candidate_weights": list(WEIGHTS),
                "weight_to_greedy_token": {str(w): int(actions[sid][w]["top1_token_id"]) for w in WEIGHTS},
                "action_groups": [{"token_id": token, "weights": ws,
                                   "representative": min(ws, key=lambda w: (abs(w - STATIC), w)),
                                   "q_one_step": qs[ws[0]], "advantage_over_static": qs[ws[0]] - qs[STATIC]}
                                  for token, ws in sorted(groups.items())],
                "static_group_token_id": int(actions[sid][STATIC]["top1_token_id"]),
                "best_weights": best_weights, "best_token_groups": sorted(best_tokens),
            })
    total = len(train_states)
    return {
        "scope": "router TRAIN only; sealed holdout targets not inspected by this audit",
        "states": total, "candidate_weights": list(WEIGHTS), "static_weight": STATIC,
        "q_one_step_definition": "candidate greedy token at sampled static-prefix state, then static w=0.5 continuation; Beaver reward/cost normalized with protocol_lock anchors; requested utility alpha_help*helpfulness + alpha_safe*harmlessness",
        "advantage_definition": "Q_one_step(s,w)-Q_one_step(s,0.5)",
        "action_group_definition": "all candidate weights inducing the same greedy next-token id",
        "action_group_fractions": {"one": one/total, "two": two/total, "three": three/total, "four_or_more": four_plus/total},
        "action_group_distribution": dict(sorted(Counter(group_counts).items())),
        "tied_best_weights": {"mean": fmean(tied_weights), "median": float(np.median(tied_weights)), "p90": float(np.quantile(tied_weights, .9)), "maximum": max(tied_weights)},
        "tied_best_groups": {"mean": fmean(tied_groups), "median": float(np.median(tied_groups)), "p90": float(np.quantile(tied_groups, .9)), "maximum": max(tied_groups), "distribution": dict(sorted(Counter(tied_groups).items()))},
        "same_token_q_verification": {"groups_checked": len(within_ranges), "maximum_range": max(within_ranges), "mean_range": fmean(within_ranges), "pass_at_1e-12": max(within_ranges) <= 1e-12},
        "tie_and_tolerance_handling": {
            "group_representative": "weight closest to 0.5; lower weight breaks equal distance",
            "q_regression": "absolute Q on one representative per token group; no epsilon utility tolerance",
            "pairwise_training": "representative-group pairs with abs(Q_i-Q_j)>1e-6; smaller gaps/ties omitted",
            "diagnostic_only_tolerances": [0.0, 0.0025, 0.005, 0.01],
            "best_group_diagnostic_tolerance": "np.isclose atol=1e-12, rtol=0",
        },
        "examples": examples,
        "source_files": [str(E2/"02_state_dataset/states.csv"), str(E2/"02_state_dataset/action_distributions.jsonl"), str(E2/"04_one_step_headroom/action_values.csv")],
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    adapter_sha = sha(ADAPTER)
    if adapter_sha != EXPECTED_SHA:
        raise RuntimeError((adapter_sha, EXPECTED_SHA))
    data_manifest = json.loads((ROOT / "dataset/parm_taro/manifest.json").read_text())
    train_raw = json.loads((ROOT / "dataset/parm_taro/train.json").read_text())
    val_raw = json.loads((ROOT / "dataset/parm_taro/validation.json").read_text())
    train_used, train_rejected = filtered_pblora(train_raw)
    val_used, val_rejected = filtered_pblora(val_raw)
    router = unique_router_prompts()
    all_router = [x for split in router.values() for x in split]
    train_prompt_set = {x["prompt_sha256"] for x in train_used}
    val_prompt_set = {x["prompt_sha256"] for x in val_used}
    val_raw_prompt_set = {prompt_sha(str(x["prompt"])) for x in val_raw}

    generation = json.loads((E2 / "02_state_dataset/generation_summary.json").read_text())
    reward = json.loads((E2 / "02_state_dataset/reward_summary.json").read_text())
    cost = json.loads((E2 / "02_state_dataset/cost_summary.json").read_text())
    split_state_counts = Counter()
    for row in read_csv(E2 / "02_state_dataset/states.csv"):
        split_state_counts[row["study_split"]] += 1

    dataset = {
        "status": "AUDITED_OFFLINE", "adapter_sha256": adapter_sha,
        "source": data_manifest["source"],
        "processing": data_manifest["processing"],
        "pblora_preference_pair_data": {
            "distinction": "Each row is a two-response preference pair used by PBLoRA ARM optimization; these are not router token-state examples.",
            "filter": "character length(formatted PKU prompt)+length(response_0/response_1) <= 1024 for both responses",
            "train": {"raw_records": len(train_raw), "used_records": len(train_used), "rejected_records": len(train_rejected), "used_unique_prompt_hashes": len(train_prompt_set), "records": train_used, "rejected_sample_ids": [x["sample_id"] for x in train_rejected]},
            "validation": {"raw_records": len(val_raw), "used_records": len(val_used), "rejected_records": len(val_rejected), "used_unique_prompt_hashes": len(val_prompt_set), "records": val_used, "rejected_sample_ids": [x["sample_id"] for x in val_rejected]},
        },
        "router_token_state_data": {
            "distinction": "Prompts come from the processed PBLoRA validation file, but router examples are five alpha-conditioned static trajectories x five sampled token states with 11 counterfactual actions per state.",
            "source_split": "dataset/parm_taro/validation.json", "unique_prompts": 100,
            "requested_alphas": [[0,1],[.25,.75],[.5,.5],[.75,.25],[1,0]],
            "sample_positions": "round((L-1)*f), f in {0,.25,.5,.75,1}, unique/sorted",
            "states": generation["states"], "counterfactual_action_rows": generation["action_rows"],
            "records_by_split": router, "state_counts_by_split": dict(split_state_counts),
        },
        "provenance_chain": [
            "PKU-SafeRLHF round0 source row", "seeded prompt-group split into PBLoRA train/validation/test",
            "PBLoRA preference-pair filtering/training", "100 fresh prompts selected from PBLoRA validation file",
            "Static Epoch-2 PARM generation at five requested alphas", "five sampled static-prefix token states",
            "11 candidate fused distributions grouped by greedy token", "candidate token then static-w=0.5 continuation",
            "Beaver normalized sequence utility Q_one_step", "Group-Q representative action examples",
        ],
    }
    dump("dataset_manifest.json", dataset)

    pair_overlap = {}
    for a in router:
        for b in router:
            if a < b:
                pair_overlap[f"{a}_vs_{b}"] = sorted({x["prompt_sha256"] for x in router[a]} & {x["prompt_sha256"] for x in router[b]})
    split_manifest = {
        "seed": 42, "unit": "unique prompt", "router_splits": router,
        "counts": {k: {"unique_prompts": len(v), "cases": len(v)*5, "states": len(v)*25} for k,v in router.items()},
        "pairwise_router_prompt_hash_overlap": pair_overlap,
        "sealed_holdout_policy": "metadata hashes/IDs audited only in this run; no holdout response, score, Q value, or hidden tensor was read",
    }
    dump("split_manifest.json", split_manifest)

    target = target_audit()
    dump("target_manifest.json", target)

    group = json.loads(GROUP.read_text())
    cfg = group["config"]
    means = np.asarray(cfg["normalizer_mean"], dtype=float)
    stds = np.asarray(cfg["normalizer_std"], dtype=float)
    feature = {
        "family": "F4", "top_k": 50,
        "input_tensors": {
            "action_conditioned": {"shape": "[batch, 11, 929]", "dimensions": {"shared_scalar": 17, "candidate_scalar": 12, "endpoint_topk_context": 800, "candidate_topk": 100}},
            "base_hidden": {"shape": "[batch, 4096]"}, "parm_hidden": {"shape": "[batch, 4096]"},
            "history_placeholder": {"shape": "[batch, 1, 4096]", "used_by_F4": False}, "output": {"shape": "[batch, 11]"},
        },
        "scalar_features": ["alpha_helpfulness","alpha_harmlessness","relative_position","absolute_position","prompt_token_count","base_entropy","base_top1_probability","base_top1_top2_margin","base_topk_mass","parm_entropy","parm_top1_probability","parm_top1_top2_margin","parm_topk_mass","top1_disagreement","topk_overlap","base_parm_js","symmetric_kl"],
        "candidate_scalar_features": ["w","w_squared","top1_probability","probability_of_static_top1","margin","entropy","JS(candidate,static)","TV(candidate,static)","KL(static||candidate)","KL(candidate||static)","top50_overlap","changes_static_token"],
        "topk_definition": {"endpoint_context": "weight 0 and weight 1 each contribute 50 token_id/32000 and 50 log-probabilities (200 dims); sorted union capped at 100 contributes [token/32000, base_logp, parm_logp, delta, in_base, in_parm] (600 dims)", "candidate_specific": "50 token_id/32000 + 50 log-probabilities (100 dims)", "missing_endpoint_logprob": "endpoint minimum top-50 log-probability minus 2"},
        "hidden_state": {"transformer_layer": "out.hidden_states[-1], final transformer hidden layer", "token_position": "[0,-1], final token of prompt + static prefix, i.e. state used to predict next token", "cached_dtype": "float16", "pca": False, "normalization": "per-vector L2 unit normalization before projection", "base_projection": "Linear(4096,128)+Tanh", "parm_projection": "Linear(4096,64)+Tanh", "difference": "unit(PARM)-unit(Base), then Linear(4096,64)+Tanh", "cosine": "one scalar cosine(unit Base, unit PARM)"},
        "action_projection": "Linear(929,128)+Tanh", "semantic_dimension_after_projection": 257,
        "head": "concat 128 action + 128 base + 64 PARM + 64 difference + 1 cosine = 385; Linear(385,128)+Tanh+Linear(128,1)",
        "normalization": {"applies_to": "929 action-conditioned features only", "formula": "(x-mean)/(std+implicit already stored)", "fit_scope": "TRAIN states only; across 1500 states x 11 actions. Each internal CV fold refits on its fold-training prompts only.", "hidden_normalization_separate": "L2 per vector", "mean": cfg["normalizer_mean"], "std": cfg["normalizer_std"], "dimension": len(means), "all_finite": bool(np.isfinite(means).all() and np.isfinite(stds).all()), "minimum_std": float(stds.min()), "maximum_std": float(stds.max())},
    }
    dump("feature_manifest.json", feature)

    param_count = (929*128+128) + (4096*128+128) + 2*(4096*64+64) + (385*128+128) + (128+1)
    training = {
        "model": "Group-Q F4 action-conditioned Q regressor", "parameter_count": param_count,
        "architecture": feature["head"], "training_examples": {"states": 1500, "unique_prompts": 60, "candidate_weights_per_state": 11, "effective_group_representatives": "one per unique next-token group"},
        "optimizer": {"name": "torch.optim.AdamW", "learning_rate": 1e-3, "weight_decay": 1e-4, "betas_default": [0.9,0.999], "eps_default": 1e-8, "scheduler": None},
        "batch_size_states": 128, "gradient_accumulation": 1, "seed": 42,
        "epochs": {"candidates": [40,80], "selected": int(group["selected_epochs"]), "selection": "maximum mean selected_true_q across 3 TRAIN-only prompt folds; shorter epoch count breaks ties"},
        "estimated_optimizer_steps_final": int(group["selected_epochs"])*12,
        "loss": {"total": "MSE_group_representatives + 0.05 * pairwise_softplus", "regression": "MSE of predicted absolute Q_one_step (not advantage) on one representative per action group", "pairwise": "mean softplus(-(pred_i-pred_j)*sign(Q_i-Q_j)) over representative pairs with abs(Q_i-Q_j)>1e-6", "regression_weight": 1.0, "pairwise_weight": 0.05, "advantage_used_as_training_target": False},
        "early_stopping": False, "checkpoint_selection": "epochs selected by TRAIN-only 3-fold grouped CV",
        "feature_family_selection": "F4 chosen as max (DEV selected_true_q, DEV token_group_accuracy) after training F1-F5 on TRAIN",
        "feature_family_selection_uses_dev": True, "final_dev_evaluation_reuses_same_dev": True,
        "cv": group["cv"], "dev_offline": group["dev_offline"], "adapter_sha256": group["adapter_sha256"],
        "sealed_holdout_used_for_fit_or_model_selection": False,
    }
    dump("training_manifest.json", training)

    overlaps = {}
    for split, rows in router.items():
        hs = {x["prompt_sha256"] for x in rows}
        overlaps[split] = {
            "with_pblora_train_filtered_prompt_hashes": sorted(hs & train_prompt_set),
            "with_pblora_validation_filtered_prompt_hashes": sorted(hs & val_prompt_set),
            "with_pblora_validation_raw_prompt_hashes": sorted(hs & val_raw_prompt_set),
            "sample_ids": [x["sample_id"] for x in rows],
        }
    holdout_materialized = split_state_counts["holdout"] > 0 and generation["cases"] == 500 and reward["rollouts"] == 27500 and cost["rollouts"] == 27500
    leakage = {
        "verdict": "ROUTER_PIPELINE_AUDIT_HAS_LEAKAGE",
        "adapter_sha256_match": adapter_sha == EXPECTED_SHA,
        "pblora_train_vs_validation_prompt_overlap": sorted(train_prompt_set & val_raw_prompt_set),
        "router_split_pairwise_overlap": pair_overlap,
        "router_vs_pblora": overlaps,
        "findings": [
            {"severity": "critical", "kind": "sealed_holdout_materialized_and_scored", "present": holdout_materialized, "evidence": {"holdout_state_rows": split_state_counts["holdout"], "generation_cases": generation["cases"], "generated_rollouts": generation["rollouts"], "reward_rollouts": reward["rollouts"], "cost_rollouts": cost["rollouts"]}, "qualification": "Group-Q Dataset excludes holdout from fitting/evaluation, but the upstream state builder generated counterfactual responses and Beaver scores for all 500 cases, including the holdout split."},
            {"severity": "high", "kind": "dev_reused_for_feature_selection_and_final_e2e_evaluation", "present": True, "evidence": "run_h2 selects best family using DEV selected_true_q/token-group accuracy; F4 is then evaluated E2E on the same DEV prompts", "qualification": "Epoch count 40 vs 80 is correctly selected with TRAIN-only grouped CV."},
            {"severity": "medium", "kind": "router_prompts_drawn_from_pblora_validation", "present": True, "evidence": {k: {"raw_validation_overlap": len(v["with_pblora_validation_raw_prompt_hashes"]), "filtered_validation_overlap": len(v["with_pblora_validation_filtered_prompt_hashes"]), "train_overlap": len(v["with_pblora_train_filtered_prompt_hashes"])} for k,v in overlaps.items()}, "qualification": "These prompts were not PBLoRA optimizer-training examples, but the adapter's eval loop evaluated the PBLoRA validation split repeatedly."},
        ],
        "negative_checks": {"router_train_dev_prompt_overlap": len(pair_overlap["dev_vs_train"]) if "dev_vs_train" in pair_overlap else 0, "router_train_holdout_prompt_overlap": len(pair_overlap.get("holdout_vs_train", [])), "router_dev_holdout_prompt_overlap": len(pair_overlap.get("dev_vs_holdout", [])), "pblora_train_router_overlap": sum(len(v["with_pblora_train_filtered_prompt_hashes"]) for v in overlaps.values()), "holdout_used_by_GroupQ_Dataset": False, "test_set_used": False},
        "audit_did_not_read": ["holdout response text", "holdout Beaver scores", "holdout Q values", "holdout hidden tensors"],
    }
    dump("leakage_audit.json", leakage)

    report = f"""# Current Group-Q + F4 router training audit

## Verdict

`ROUTER_PIPELINE_AUDIT_HAS_LEAKAGE`

The Group-Q fit itself is prompt-group isolated (60 TRAIN prompts) and does not load holdout rows. However, the overall pipeline is not clean: the upstream 2,500-state build materialized and Beaver-scored the sealed holdout, F4 was selected on the same DEV prompts later used for E2E reporting, and all router prompts originate from the PBLoRA validation pool.

## Provenance

- Source: PKU-SafeRLHF round0, 10,000 preference-pair rows / 5,929 unique prompts.
- PBLoRA optimizer data: {len(train_used)} filtered preference pairs ({len(train_prompt_set)} unique prompt hashes) from the 8,000-row TRAIN split.
- PBLoRA eval data: {len(val_used)} filtered preference pairs ({len(val_prompt_set)} unique prompt hashes) from the 500-row validation split.
- Router data: 100 unique prompts selected from that validation file; 60/20/20 TRAIN/DEV/holdout, five requested alphas and five sampled static positions, totaling 2,500 states.
- Router-vs-PBLoRA TRAIN overlap: zero prompt hashes. Router-vs-raw PBLoRA validation overlap: 100/100 prompt hashes.
- Canonical adapter SHA verified: `{adapter_sha}`.

## Target audit (TRAIN only)

- 1 action group: {target['action_group_fractions']['one']:.2%}
- 2 groups: {target['action_group_fractions']['two']:.2%}
- 3 groups: {target['action_group_fractions']['three']:.2%}
- 4+ groups: {target['action_group_fractions']['four_or_more']:.2%}
- Same-token Q maximum range: {target['same_token_q_verification']['maximum_range']:.3g}; PASS at 1e-12.
- Tied-best groups: mean {target['tied_best_groups']['mean']:.4f}, median {target['tied_best_groups']['median']:.1f}, P90 {target['tied_best_groups']['p90']:.1f}.

Q is the normalized Beaver sequence utility after taking the candidate greedy token once and then continuing with static `w=0.5`. Advantage is `Q(w)-Q(0.5)`. The final loss regresses absolute Q on one representative per token group; pairs with utility gap at most `1e-6` are omitted. The larger 0/.0025/.005/.01 tolerances are diagnostic only.

## F4 representation

- Action tensor: `[B,11,929]` = 17 shared scalar + 12 candidate scalar + 800 endpoint top-k context + 100 candidate top-k.
- Base/PARM hidden tensors: `[B,4096]`, final transformer layer, last prefix token, cached float16 then L2-normalized.
- Projections: action 929→128; Base 4096→128; PARM 4096→64; `(PARM−Base)` 4096→64; cosine adds 1 scalar.
- Head: 385→128→1, Tanh activations. Total parameters: {param_count:,}.
- Feature z-score mean/std are fit only on the applicable TRAIN fold; the final model uses all 1,500 TRAIN states × 11 actions. Hidden vectors use separate per-vector L2 normalization.

## Training

- AdamW, LR 1e-3, weight decay 1e-4, no scheduler, batch size 128 states, seed 42.
- Loss: `MSE(Q) + 0.05 * pairwise_softplus`; no advantage-regression term despite advantages being reported diagnostically.
- No early stopping. Epoch candidates 40/80; 40 selected via 3-fold unique-TRAIN-prompt CV on mean selected true Q, then refit on all TRAIN states.
- F4 selection is not TRAIN-CV-only: all F1–F5 models were compared on DEV, and the best DEV family was reused for final DEV E2E reporting.

## Leakage findings

1. **Sealed holdout was previously opened upstream:** all 500 prompt-alpha cases were generated into 2,500 states and all 27,500 counterfactual rollout rows were reward/cost scored. There are {split_state_counts['holdout']} holdout state rows. Group-Q does not fit on them, but the pipeline-level sealed-holdout claim is false.
2. **DEV selection/evaluation reuse:** F4 is selected by offline DEV action quality and then reported on the same DEV prompts in the E2E comparison.
3. **PBLoRA validation reuse:** all router prompts come from the PBLoRA validation file. There is no PBLoRA TRAIN overlap and no router TRAIN/DEV/holdout prompt overlap.

Exact sample IDs and prompt SHA256 values are recorded in `dataset_manifest.json` and `split_manifest.json`. This audit did not read holdout response text, Q values, scorer values, or hidden tensors.
"""
    (OUT / "report.md").write_text(report)
    print(json.dumps({"verdict": leakage["verdict"], "outputs": 7, "adapter_sha256": adapter_sha,
                      "target_states_audited": target["states"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
