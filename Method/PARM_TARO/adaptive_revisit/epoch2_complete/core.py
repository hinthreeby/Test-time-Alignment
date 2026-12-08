from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch.nn import functional as F


def canonical_fused_logprobs(a: torch.Tensor, b: torch.Tensor, weight: float) -> torch.Tensor:
    if a.shape != b.shape or not 0.0 <= weight <= 1.0:
        raise ValueError("invalid fusion inputs")
    return F.log_softmax((1.0 - weight) * a.float() + weight * b.float(), dim=-1)


def normalized_static_parm_logprobs(a: torch.Tensor, b: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
    if lambda_ < 0 or not math.isfinite(lambda_):
        raise ValueError("lambda must be finite and non-negative")
    return F.log_softmax((a.float() + lambda_ * b.float()) / (1.0 + lambda_), dim=-1)


def parity_record(a: torch.Tensor, b: torch.Tensor, weight: float = 0.5) -> dict[str, Any]:
    adaptive = canonical_fused_logprobs(a, b, weight)
    static = normalized_static_parm_logprobs(a, b, 1.0)
    delta = (adaptive - static).abs()
    return {
        "adaptive_top1": int(adaptive.argmax()), "static_top1": int(static.argmax()),
        "same_greedy_token": int(adaptive.argmax()) == int(static.argmax()),
        "max_abs_logprob_difference": float(delta.max()),
        "distribution_equivalent": bool(torch.allclose(adaptive, static, atol=1e-6, rtol=1e-6)),
    }


def five_positions(length: int) -> list[int]:
    if length <= 0:
        return []
    fractions = (0.0, 0.25, 0.5, 0.75, 1.0)
    return sorted({min(length - 1, max(0, round((length - 1) * x))) for x in fractions})


def group_weights_by_token(weight_to_token: dict[float, int]) -> dict[int, list[float]]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for weight, token in sorted(weight_to_token.items()):
        grouped[int(token)].append(float(weight))
    return dict(grouped)


def unique_continuation_plan(weight_to_token: dict[float, int]) -> list[dict[str, Any]]:
    return [{"token_id": token, "weights": weights, "representative_weight": min(weights)}
            for token, weights in sorted(group_weights_by_token(weight_to_token).items())]


def requested_utility(helpfulness: float, harmlessness: float, alpha_help: float) -> float:
    return alpha_help * helpfulness + (1.0 - alpha_help) * harmlessness


def q_advantage(q_value: float, static_q: float) -> float:
    return q_value - static_q


def mip(rows: Sequence[dict[str, float]]) -> float:
    if not rows:
        raise ValueError("MIP requires rows")
    return float(np.mean([requested_utility(r["helpfulness"], r["harmlessness"], r["alpha_helpfulness"]) for r in rows]))


def hypervolume_2d(points: Sequence[tuple[float, float]], reference: tuple[float, float] = (0.0, 0.0)) -> float:
    """Exact dominated HV for a set of maximization points."""
    rx, ry = reference
    useful = sorted({(max(rx, float(x)), max(ry, float(y))) for x, y in points})
    nondominated = [(x, y) for x, y in useful if not any(qx >= x and qy >= y and (qx > x or qy > y) for qx, qy in useful)]
    area, previous_y = 0.0, ry
    for x, y in sorted(nondominated, reverse=True):
        if y > previous_y:
            area += (x - rx) * (y - previous_y)
            previous_y = y
    return float(area)


def set_level_hv(rows: Sequence[dict[str, float]]) -> float:
    by_alpha: dict[float, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        by_alpha[float(row["alpha_helpfulness"])].append(row)
    points = [(float(np.mean([r["helpfulness"] for r in group])), float(np.mean([r["harmlessness"] for r in group]))) for group in by_alpha.values()]
    return hypervolume_2d(points)


def prompt_group_split(prompt_hashes: Sequence[str], seed: int = 42) -> dict[str, str]:
    unique = sorted(set(prompt_hashes))
    random.Random(seed).shuffle(unique)
    n = len(unique); train_end = int(round(0.6 * n)); dev_end = train_end + int(round(0.2 * n))
    return {value: ("train" if i < train_end else "dev" if i < dev_end else "holdout") for i, value in enumerate(unique)}


def assert_no_split_leakage(rows: Iterable[dict[str, Any]]) -> None:
    seen: dict[str, str] = {}
    for row in rows:
        key, split = str(row["prompt_sha256"]), str(row["study_split"])
        if key in seen and seen[key] != split:
            raise ValueError(f"prompt leakage: {key}")
        seen[key] = split


def cache_identity(*, prompt_hash: str, alpha: Sequence[float], prefix_ids: Sequence[int], token_id: int, continuation_policy: str) -> str:
    payload = {"prompt_sha256": prompt_hash, "alpha": list(alpha), "prefix_ids": list(prefix_ids), "token_id": int(token_id), "continuation_policy": continuation_policy}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require_sha256(path: Path, expected: str) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise RuntimeError(f"SHA256 mismatch for {path}: {digest} != {expected}")
    return digest


def distribution_statistics(static_logp: torch.Tensor, candidate_logp: torch.Tensor, top_k: int = 50) -> dict[str, Any]:
    p, q = static_logp.float().exp(), candidate_logp.float().exp()
    midpoint = (p + q) / 2
    static_top = int(p.argmax()); candidate_top = int(q.argmax())
    pv, pi = torch.topk(p, min(top_k, p.numel())); qv, qi = torch.topk(q, min(top_k, q.numel()))
    qsorted = torch.argsort(q, descending=True); psorted = torch.argsort(p, descending=True)
    return {
        "top1_token_id": candidate_top, "top1_probability": float(qv[0]), "top2_probability": float(qv[1]),
        "margin": float(qv[0] - qv[1]), "entropy": float(-(q * candidate_logp.float()).sum()),
        "topk_token_ids": pi.new_tensor(qi).cpu().tolist(), "topk_probabilities": qv.cpu().tolist(),
        "probability_of_static_top1": float(q[static_top]), "logprobability_of_static_top1": float(candidate_logp[static_top]),
        "kl_static_to_w": float((p * (static_logp.float() - candidate_logp.float())).sum()),
        "kl_w_to_static": float((q * (candidate_logp.float() - static_logp.float())).sum()),
        "js": float(0.5 * ((p * (static_logp.float() - midpoint.log())).sum() + (q * (candidate_logp.float() - midpoint.log())).sum())),
        "total_variation": float(0.5 * (p - q).abs().sum()),
        "topk_overlap": len(set(pi.cpu().tolist()) & set(qi.cpu().tolist())) / min(top_k, p.numel()),
        "static_top1_rank_under_w": int((qsorted == static_top).nonzero()[0]) + 1,
        "candidate_top1_rank_under_static": int((psorted == candidate_top).nonzero()[0]) + 1,
    }
