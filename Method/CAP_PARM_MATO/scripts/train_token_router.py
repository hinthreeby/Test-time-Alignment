#!/usr/bin/env python3
"""Train a leakage-safe TARO token router from counterfactual utilities."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

CAP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAP_DIR))
from src.models.token_router import TokenRouter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-data", type=Path, required=True)
    parser.add_argument("--ckpt-out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--w-fixed", type=float, default=1.0)
    parser.add_argument("--mode", choices=("binary", "continuous", "utility_grid"),
                        default="utility_grid")
    parser.add_argument("--utility-scale", type=float, default=100.0,
                        help="Scale utility advantages to avoid tiny regression gradients.")
    parser.add_argument("--decision-margin", type=float, default=0.005,
                        help="Minimum predicted raw utility gain over w=1 before adapting.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience, args.restarts) <= 0:
        parser.error("epochs, batch-size, patience and restarts must be positive")
    if not 0 < args.validation_fraction < 1 or not 0 < args.test_fraction < 1:
        parser.error("validation/test fractions must be in (0, 1)")
    if args.validation_fraction + args.test_fraction >= 0.8:
        parser.error("validation-fraction + test-fraction must be < 0.8")
    if args.utility_scale <= 0 or args.decision_margin < 0:
        parser.error("utility-scale must be positive and decision-margin non-negative")
    return args


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Oracle dataset not found: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Oracle dataset is empty: {path}")
    required = {"feature_values", "gate_label", "sample_id", "feature_schema", "top_k"}
    for index, row in enumerate(rows):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"Row {index} is missing required fields: {sorted(missing)}")
    return rows


def grouped_split(rows: list[dict[str, Any]], validation_fraction: float,
                  test_fraction: float, seed: int):
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["sample_id"])].append(row)
    keys = sorted(groups)
    if len(keys) < 10:
        raise ValueError(f"Need at least 10 prompt groups for train/validation/test; got {len(keys)}")
    random.Random(seed).shuffle(keys)
    n_test = max(1, round(len(keys) * test_fraction))
    n_validation = max(1, round(len(keys) * validation_fraction))
    test_keys = set(keys[:n_test])
    validation_keys = set(keys[n_test:n_test + n_validation])
    train_keys = set(keys) - test_keys - validation_keys

    def materialize(selected: set[str]) -> list[dict[str, Any]]:
        return [row for key in keys if key in selected for row in groups[key]]

    return (materialize(train_keys), materialize(validation_keys), materialize(test_keys),
            sorted(validation_keys), sorted(test_keys))


def tensors(rows: list[dict[str, Any]], expected_dim: int, mode: str):
    features = torch.tensor([row["feature_values"] for row in rows], dtype=torch.float32)
    key = "target_weight" if mode == "continuous" else "gate_label"
    if mode == "continuous" and any(key not in row for row in rows):
        raise ValueError("Continuous training requires target_weight; rebuild the v3 oracle")
    targets = torch.tensor([float(row[key]) for row in rows], dtype=torch.float32)
    if features.dim() != 2 or features.shape[1] != expected_dim:
        raise ValueError(f"Expected feature matrix (*, {expected_dim}), got {tuple(features.shape)}")
    if not torch.isfinite(features).all() or not torch.isfinite(targets).all():
        raise ValueError("Oracle data contains NaN or Inf")
    if mode == "binary" and not set(targets.tolist()) <= {0.0, 1.0}:
        raise ValueError("gate_label must contain only 0 or 1")
    if mode == "continuous" and ((targets < 0) | (targets > 1)).any():
        raise ValueError("target_weight must be in [0, 1]")
    return features, targets


def utility_tensors(rows: list[dict[str, Any]], expected_dim: int,
                    candidate_weights: list[float], scale: float):
    features = torch.tensor([row["feature_values"] for row in rows], dtype=torch.float32)
    targets = []
    for row in rows:
        raw = row.get("utility_by_weight")
        if not isinstance(raw, dict):
            raise ValueError("utility_grid training requires utility_by_weight")
        values = [float(raw[str(weight)]) if str(weight) in raw else float(raw[str(float(weight))])
                  for weight in candidate_weights]
        fallback = values[candidate_weights.index(1.0)]
        targets.append([(value - fallback) * scale for value in values])
    targets_t = torch.tensor(targets, dtype=torch.float32)
    if features.dim() != 2 or features.shape[1] != expected_dim:
        raise ValueError(f"Expected feature matrix (*, {expected_dim}), got {tuple(features.shape)}")
    if not torch.isfinite(features).all() or not torch.isfinite(targets_t).all():
        raise ValueError("Oracle data contains NaN or Inf")
    return features, targets_t


def utility_metrics(predicted: torch.Tensor, targets: torch.Tensor,
                    rows: list[dict[str, Any]], candidate_weights: list[float],
                    decision_margin_scaled: float) -> dict[str, float]:
    fallback_index = candidate_weights.index(1.0)
    best = predicted.argmax(-1)
    gain = predicted.gather(-1, best[:, None]).squeeze(-1) - predicted[:, fallback_index]
    chosen = torch.where(
        (best != fallback_index) & (gain > decision_margin_scaled),
        best,
        torch.full_like(best, fallback_index),
    )
    oracle = torch.tensor(
        [candidate_weights.index(float(row["target_weight"])) for row in rows],
        dtype=torch.long,
    )
    regret = targets.max(-1).values - targets.gather(-1, chosen[:, None]).squeeze(-1)
    return {
        "loss": float(F.smooth_l1_loss(predicted, targets)),
        "mean_utility_regret_scaled": float(regret.mean()),
        "action_accuracy": float((chosen == oracle).float().mean()),
        "fallback_rate": float((chosen == fallback_index).float().mean()),
        "adaptive_rate": float((chosen != fallback_index).float().mean()),
    }


def prediction(logits: torch.Tensor, mode: str, w_fixed: float) -> torch.Tensor:
    probability = logits.sigmoid()
    return probability * w_fixed if mode == "continuous" else (probability >= 0.5).float()


def metrics(logits: torch.Tensor, targets: torch.Tensor, mode: str,
            w_fixed: float, rows: list[dict[str, Any]]) -> dict[str, float]:
    predicted = prediction(logits, mode, w_fixed)
    result = {
        "loss": float(F.smooth_l1_loss(predicted, targets)) if mode == "continuous"
                else float(F.binary_cross_entropy_with_logits(logits, targets)),
        "mae": float((predicted - targets).abs().mean()),
    }
    if mode == "binary":
        truth = targets.bool(); choice = predicted.bool()
        tp = int((choice & truth).sum()); tn = int((~choice & ~truth).sum())
        result.update({
            "accuracy": float((choice == truth).float().mean()),
            "balanced_accuracy": 0.5 * (
                tp / max(1, int(truth.sum())) + tn / max(1, int((~truth).sum()))
            ),
        })
    else:
        result["within_0.25"] = float(((predicted - targets).abs() <= 0.25).float().mean())
        regrets = []
        for value, row in zip(predicted.tolist(), rows):
            utilities = row.get("utility_by_weight")
            if not utilities:
                continue
            parsed = {float(weight): float(utility) for weight, utility in utilities.items()}
            selected = min(parsed, key=lambda weight: (abs(weight - value), -weight))
            regrets.append(max(parsed.values()) - parsed[selected])
        if regrets:
            result["mean_utility_regret"] = sum(regrets) / len(regrets)
    return result


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    rows = load_rows(args.oracle_data)
    schemas = {str(row["feature_schema"]) for row in rows}
    top_ks = {int(row["top_k"]) for row in rows}
    objective_counts = {int(row.get("num_objectives", 2)) for row in rows}
    if len(schemas) != 1 or len(top_ks) != 1 or len(objective_counts) != 1:
        raise ValueError("All rows must use one feature_schema, top_k and num_objectives")
    schema, top_k, num_objectives = schemas.pop(), top_ks.pop(), objective_counts.pop()
    train_rows, validation_rows, test_rows, validation_groups, test_groups = grouped_split(
        rows, args.validation_fraction, args.test_fraction, args.seed
    )

    candidate_sets = {
        tuple(float(value) for value in row.get("candidate_weights", [])) for row in rows
    }
    if args.mode == "utility_grid" and (len(candidate_sets) != 1 or not next(iter(candidate_sets), ())):
        raise ValueError("utility_grid requires one shared non-empty candidate_weights grid")
    candidate_weights = list(next(iter(candidate_sets))) if args.mode == "utility_grid" else None
    router_margin = args.decision_margin * args.utility_scale
    prototype = TokenRouter(num_objectives=num_objectives, top_k=top_k,
                            hidden_dim=args.hidden_dim, w_fixed=args.w_fixed,
                            mode=args.mode, dropout=args.dropout, feature_schema=schema,
                            candidate_weights=candidate_weights,
                            decision_margin=router_margin)
    if args.mode == "utility_grid":
        train_x, train_y = utility_tensors(train_rows, prototype.input_dim, candidate_weights, args.utility_scale)
        validation_x, validation_y = utility_tensors(validation_rows, prototype.input_dim, candidate_weights, args.utility_scale)
        test_x, test_y = utility_tensors(test_rows, prototype.input_dim, candidate_weights, args.utility_scale)
    else:
        train_x, train_y = tensors(train_rows, prototype.input_dim, args.mode)
        validation_x, validation_y = tensors(validation_rows, prototype.input_dim, args.mode)
        test_x, test_y = tensors(test_rows, prototype.input_dim, args.mode)
    feature_mean = train_x.mean(0)
    feature_scale = train_x.std(0, unbiased=False).clamp_min(1e-6)
    # Do not inverse-balance continuous targets: that changed the effective
    # target mean from ~0.70 to ~0.50 and caused the observed router collapse.
    train_weight = torch.ones(len(train_y), dtype=torch.float32)

    best_model_state = None; best_validation = math.inf; best_restart = -1
    best_history: list[dict[str, float]] = []; restart_summaries = []
    for restart in range(args.restarts):
        run_seed = args.seed + restart * 1009
        random.seed(run_seed); torch.manual_seed(run_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(run_seed)
        model = TokenRouter(num_objectives=num_objectives, top_k=top_k,
                            hidden_dim=args.hidden_dim, w_fixed=args.w_fixed,
                            mode=args.mode, dropout=args.dropout, feature_schema=schema,
                            candidate_weights=candidate_weights,
                            decision_margin=router_margin).to(device)
        model.set_feature_normalization(feature_mean, feature_scale)
        loader = DataLoader(TensorDataset(train_x, train_y, train_weight),
                            batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(run_seed))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                      weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        local_best = math.inf; local_state = None; stale = 0; history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch_x, batch_y, batch_weight in loader:
                batch_x = batch_x.to(device); batch_y = batch_y.to(device)
                batch_weight = batch_weight.to(device)
                optimizer.zero_grad(set_to_none=True)
                if args.mode == "utility_grid":
                    logits = model.utility_logits_from_features(batch_x)
                    per_item = F.smooth_l1_loss(logits, batch_y, reduction="none").mean(-1)
                else:
                    logits = model.gate_logits_from_features(batch_x)
                if args.mode == "continuous":
                    per_item = F.smooth_l1_loss(logits.sigmoid() * args.w_fixed,
                                                batch_y, reduction="none")
                elif args.mode == "binary":
                    per_item = F.binary_cross_entropy_with_logits(logits, batch_y,
                                                                  reduction="none")
                loss = (per_item * batch_weight).mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step(); model.eval()
            with torch.no_grad():
                val_logits = (model.utility_logits_from_features(validation_x.to(device)).cpu()
                              if args.mode == "utility_grid" else
                              model.gate_logits_from_features(validation_x.to(device)).cpu())
            epoch_metrics = (utility_metrics(val_logits, validation_y, validation_rows,
                                             candidate_weights, router_margin)
                             if args.mode == "utility_grid" else
                             metrics(val_logits, validation_y, args.mode,
                                     args.w_fixed, validation_rows))
            epoch_metrics["epoch"] = epoch; history.append(epoch_metrics)
            # Select for downstream utility first while retaining a smooth
            # imitation term so training can improve between grid boundaries.
            score = (epoch_metrics.get("mean_utility_regret_scaled",
                                       epoch_metrics.get("mean_utility_regret", 0.0))
                     + 0.1 * epoch_metrics["loss"])
            if score < local_best - 1e-7:
                local_best = score
                local_state = {key: value.detach().cpu().clone()
                               for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    break
        if local_state is None:
            raise RuntimeError("Training did not produce a checkpoint")
        restart_summaries.append({"restart": restart, "seed": run_seed,
                                  "validation_selection_score": local_best,
                                  "epochs": len(history)})
        if local_best < best_validation:
            best_validation = local_best; best_model_state = local_state
            best_restart = restart; best_history = history

    assert best_model_state is not None
    model = TokenRouter(num_objectives=num_objectives, top_k=top_k,
                        hidden_dim=args.hidden_dim, w_fixed=args.w_fixed,
                        mode=args.mode, dropout=args.dropout, feature_schema=schema,
                        candidate_weights=candidate_weights,
                        decision_margin=router_margin).to(device)
    model.load_state_dict(best_model_state); model.eval()
    with torch.no_grad():
        predictor = (model.utility_logits_from_features if args.mode == "utility_grid"
                     else model.gate_logits_from_features)
        train_logits = predictor(train_x.to(device)).cpu()
        validation_logits = predictor(validation_x.to(device)).cpu()
        test_logits = predictor(test_x.to(device)).cpu()
    metric_fn = (lambda logits, targets, metric_rows: utility_metrics(
        logits, targets, metric_rows, candidate_weights, router_margin
    )) if args.mode == "utility_grid" else (lambda logits, targets, metric_rows: metrics(
        logits, targets, args.mode, args.w_fixed, metric_rows
    ))
    metadata = {
        "schema_version": int(rows[0].get("schema_version", 1)),
        "feature_schema": schema, "router_mode": args.mode, "seed": args.seed,
        "best_restart": best_restart, "restarts": args.restarts,
        "oracle_data": str(args.oracle_data.resolve()),
        "train_examples": len(train_rows), "validation_examples": len(validation_rows),
        "test_examples": len(test_rows), "validation_groups": validation_groups,
        "test_groups": test_groups,
        "target_distribution_train": (
            {"utility_vectors": len(train_y)}
            if args.mode == "utility_grid"
            else dict(Counter(str(float(x)) for x in train_y.tolist()))
        ),
        "candidate_weights": candidate_weights,
        "utility_scale": args.utility_scale,
        "decision_margin_raw": args.decision_margin,
        "train_metrics": metric_fn(train_logits, train_y, train_rows),
        "validation_metrics": metric_fn(validation_logits, validation_y, validation_rows),
        "test_metrics": metric_fn(test_logits, test_y, test_rows),
        "selection_rule": "lowest validation utility-regret + 0.1*loss; test evaluated once",
    }
    model.cpu().save(str(args.ckpt_out), metadata=metadata)
    report_path = args.ckpt_out.with_suffix(args.ckpt_out.suffix + ".metrics.json")
    report_path.write_text(json.dumps({**metadata, "restart_summaries": restart_summaries,
                                      "history": best_history}, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint": str(args.ckpt_out), **metadata}, indent=2))


if __name__ == "__main__":
    main()
