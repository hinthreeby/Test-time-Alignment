# RECONSTRUCTED SOURCE
# Original file was lost because router_v2/cache was gitignored.
# Reconstructed from imports, documentation, schemas, and historical artifacts.
# Do not treat this file as byte-identical to the historical implementation.

"""Schema construction and validation for reconstructed Router V2 shards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from router_v2.cache.features import DERIVED_FEATURE_NAMES, compute_confidence_disagreement


SCHEMA_VERSION = 1
FEATURE_SCHEMA = "router_v2.feature_cache.v1"
ROUTER_FEATURE_FIELDS = (
    "position", "base_token_ids", "base_logits", "guide_token_ids",
    "guide_logits", "preference_vector", "derived",
)
TARGET_FIELDS = ("gold_token_id",)


def _tensor(value: Any, *, name: str, dtype: torch.dtype) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype != dtype:
        raise TypeError(f"{name} must use {dtype}")
    return value.detach().cpu()


def build_cache_shard(
    *,
    split: str,
    shard_index: int,
    sample_ids: Sequence[str],
    position: torch.Tensor,
    base_token_ids: torch.Tensor,
    base_logits: torch.Tensor,
    guide_token_ids: torch.Tensor,
    guide_logits: torch.Tensor,
    gold_token_id: torch.Tensor,
    max_position: int,
    vocab_size: int,
    source: Mapping[str, Any],
    preference_vector: torch.Tensor | None = None,
) -> dict[str, Any]:
    if not split or shard_index < 0 or vocab_size <= 0:
        raise ValueError("split, non-negative shard_index, and positive vocab_size are required")
    base_ids = _tensor(base_token_ids, name="base_token_ids", dtype=torch.long)
    guide_ids = _tensor(guide_token_ids, name="guide_token_ids", dtype=torch.long)
    pos = _tensor(position, name="position", dtype=torch.long)
    gold = _tensor(gold_token_id, name="gold_token_id", dtype=torch.long)
    base_values = base_logits.detach().cpu().float()
    guide_values = guide_logits.detach().cpu().float()
    number = len(sample_ids)
    if number <= 0 or any(not isinstance(item, str) or not item for item in sample_ids):
        raise ValueError("sample_ids must contain non-empty strings")
    if pos.shape != (number,) or gold.shape != (number,):
        raise ValueError("position and gold_token_id must have one value per record")
    if base_ids.ndim != 2 or base_ids.shape[0] != number:
        raise ValueError("candidate tensors must have shape [records, top_k]")
    if guide_ids.shape != base_ids.shape or base_values.shape != base_ids.shape or guide_values.shape != base_ids.shape:
        raise ValueError("candidate IDs and logits must agree in record and candidate lengths")
    if bool((base_ids < 0).any()) or bool((base_ids >= vocab_size).any()) or bool((guide_ids < 0).any()) or bool((guide_ids >= vocab_size).any()):
        raise ValueError("candidate IDs must be within vocab_size")
    if bool((gold < 0).any()) or bool((gold >= vocab_size).any()):
        raise ValueError("gold_token_id must be within vocab_size")
    preference = None
    if preference_vector is not None:
        preference = preference_vector.detach().cpu().float()
        if preference.ndim != 2 or preference.shape[0] != number:
            raise ValueError("preference_vector must have shape [records, objectives]")
        if not bool(torch.isfinite(preference).all()):
            raise ValueError("preference_vector must be finite")
    derived = compute_confidence_disagreement(
        base_ids, base_values, guide_ids, guide_values, pos,
        max_position=max_position,
    ).as_dict()
    shard: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "feature_schema": FEATURE_SCHEMA,
        "split": split,
        "shard_index": int(shard_index),
        "top_k": int(base_ids.shape[-1]),
        "max_position": int(max_position),
        "vocab_size": int(vocab_size),
        "num_records": number,
        "source": dict(source),
        "sample_ids": list(sample_ids),
        "position": pos,
        "base_token_ids": base_ids,
        "base_logits": base_values,
        "guide_token_ids": guide_ids,
        "guide_logits": guide_values,
        "preference_vector": preference,
        "derived": derived,
        "gold_token_id": gold,
        "router_feature_fields": list(ROUTER_FEATURE_FIELDS),
        "target_fields": list(TARGET_FIELDS),
        "reconstruction_status": "RECONSTRUCTED_FROM_REPO_EVIDENCE",
    }
    validate_cache_shard(shard)
    return shard


def build_cache_shard_from_full_logits(
    *,
    split: str,
    shard_index: int,
    sample_ids: Sequence[str],
    position: torch.Tensor,
    base_full_logits: torch.Tensor,
    guide_full_logits: torch.Tensor,
    gold_token_id: torch.Tensor,
    top_k: int,
    max_position: int,
    source: Mapping[str, Any],
    preference_vector: torch.Tensor | None = None,
) -> dict[str, Any]:
    if base_full_logits.ndim != 2 or guide_full_logits.shape != base_full_logits.shape:
        raise ValueError("full logits must have identical [records, vocab] shapes")
    if top_k <= 0 or top_k > base_full_logits.shape[-1]:
        raise ValueError("top_k must be within the full vocabulary")
    if not bool(torch.isfinite(base_full_logits).all()) or not bool(torch.isfinite(guide_full_logits).all()):
        raise ValueError("full logits must be finite")
    base_values, base_ids = base_full_logits.detach().float().topk(top_k, dim=-1)
    guide_values, guide_ids = guide_full_logits.detach().float().topk(top_k, dim=-1)
    return build_cache_shard(
        split=split, shard_index=shard_index, sample_ids=sample_ids,
        position=position, base_token_ids=base_ids, base_logits=base_values,
        guide_token_ids=guide_ids, guide_logits=guide_values,
        gold_token_id=gold_token_id, max_position=max_position,
        vocab_size=int(base_full_logits.shape[-1]), source=source,
        preference_vector=preference_vector,
    )


def validate_cache_shard(shard: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version", "feature_schema", "split", "shard_index", "top_k",
        "max_position", "vocab_size", "num_records", "source", "sample_ids",
        "position", "base_token_ids", "base_logits", "guide_token_ids",
        "guide_logits", "preference_vector", "derived", "gold_token_id",
        "router_feature_fields", "target_fields",
    }
    missing = sorted(required - set(shard))
    if missing:
        raise ValueError(f"cache shard missing required fields: {missing}")
    if shard["schema_version"] != SCHEMA_VERSION or shard["feature_schema"] != FEATURE_SCHEMA:
        raise ValueError("unsupported cache schema")
    if tuple(shard["router_feature_fields"]) != ROUTER_FEATURE_FIELDS or any(item in TARGET_FIELDS for item in shard["router_feature_fields"]):
        raise ValueError("router_feature_fields do not match the target-independent contract")
    if tuple(shard["target_fields"]) != TARGET_FIELDS:
        raise ValueError("target_fields do not match the cache contract")
    number = int(shard["num_records"])
    top_k = int(shard["top_k"])
    if len(shard["sample_ids"]) != number:
        raise ValueError("sample_ids length disagrees with num_records")
    shapes = {
        "position": (number,), "gold_token_id": (number,),
        "base_token_ids": (number, top_k), "base_logits": (number, top_k),
        "guide_token_ids": (number, top_k), "guide_logits": (number, top_k),
    }
    for name, expected in shapes.items():
        value = shard[name]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected:
            raise ValueError(f"{name} shape disagrees with cache metadata")
    for name in ("base_logits", "guide_logits"):
        if not bool(torch.isfinite(shard[name]).all()):
            raise ValueError(f"{name} must be finite")
    preference = shard["preference_vector"]
    if preference is not None and (not isinstance(preference, torch.Tensor) or preference.ndim != 2 or preference.shape[0] != number or not bool(torch.isfinite(preference).all())):
        raise ValueError("preference_vector is invalid")
    recomputed = compute_confidence_disagreement(
        shard["base_token_ids"], shard["base_logits"],
        shard["guide_token_ids"], shard["guide_logits"], shard["position"],
        max_position=int(shard["max_position"]),
    ).as_dict()
    if set(shard["derived"]) != set(DERIVED_FEATURE_NAMES):
        raise ValueError("derived fields do not match the feature contract")
    for name, expected in recomputed.items():
        actual = shard["derived"][name]
        if not isinstance(actual, torch.Tensor) or not bool(torch.isfinite(actual).all()):
            raise ValueError(f"derived feature {name} must be a finite tensor")
        if not torch.allclose(actual.float(), expected.float(), rtol=0.0, atol=1e-6):
            raise ValueError(f"derived feature {name} cannot be reconstructed from raw inputs")
    return {"schema_version": SCHEMA_VERSION, "num_records": number, "top_k": top_k,
            "has_preference": preference is not None, "valid": True}
