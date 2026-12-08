# RECONSTRUCTED SOURCE
# Original file was lost because router_v2/cache was gitignored.
# Reconstructed from imports, documentation, schemas, and historical artifacts.
# Do not treat this file as byte-identical to the historical implementation.

"""Reconstructed, target-leakage-safe Router V2 feature-cache contract."""

from router_v2.cache.features import (
    DERIVED_FEATURE_NAMES,
    ConfidenceDisagreementFeatures,
    compute_confidence_disagreement,
)
from router_v2.cache.io import (
    load_cache_shard,
    require_path_within,
    save_cache_shard,
    sha256_file,
    write_json_atomic,
)
from router_v2.cache.schema import (
    ROUTER_FEATURE_FIELDS,
    TARGET_FIELDS,
    build_cache_shard,
    build_cache_shard_from_full_logits,
    validate_cache_shard,
)

RECONSTRUCTION_STATUS = "RECONSTRUCTED_FROM_REPO_EVIDENCE"

__all__ = [
    "DERIVED_FEATURE_NAMES",
    "ROUTER_FEATURE_FIELDS",
    "TARGET_FIELDS",
    "ConfidenceDisagreementFeatures",
    "build_cache_shard",
    "build_cache_shard_from_full_logits",
    "compute_confidence_disagreement",
    "load_cache_shard",
    "require_path_within",
    "save_cache_shard",
    "sha256_file",
    "validate_cache_shard",
    "write_json_atomic",
]
