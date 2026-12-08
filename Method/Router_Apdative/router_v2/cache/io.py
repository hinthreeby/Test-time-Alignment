# RECONSTRUCTED SOURCE
# Original file was lost because router_v2/cache was gitignored.
# Reconstructed from imports, documentation, schemas, and historical artifacts.
# Do not treat this file as byte-identical to the historical implementation.

"""Atomic, no-clobber I/O helpers used by Router V2 cache callers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch

from router_v2.cache.schema import validate_cache_shard


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_path_within(path: str | Path, root: str | Path, *, label: str) -> Path:
    resolved = Path(path).resolve()
    boundary = Path(root).resolve()
    try:
        resolved.relative_to(boundary)
    except ValueError as exc:
        raise ValueError(f"{label} must be under {boundary}: {resolved}") from exc
    return resolved


def _atomic_replace_bytes(path: Path, writer: Any, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temp_path = Path(temporary)
    try:
        writer(temp_path)
        with temp_path.open("rb") as handle:
            os.fsync(handle.fileno())
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        os.replace(temp_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_json_atomic(path: str | Path, value: Any, *, overwrite: bool = False) -> None:
    destination = Path(path)
    encoded = (json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_replace_bytes(destination, lambda target: target.write_bytes(encoded), overwrite=overwrite)


def save_cache_shard(shard: dict[str, Any], path: str | Path, *, overwrite: bool = False) -> dict[str, Any]:
    summary = validate_cache_shard(shard)
    destination = Path(path)
    _atomic_replace_bytes(destination, lambda target: torch.save(shard, target), overwrite=overwrite)
    return {**summary, "path": str(destination), "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination)}


def load_cache_shard(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = torch.load(source, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(source, map_location="cpu")
    if not isinstance(value, dict):
        raise ValueError("cache shard must contain a mapping")
    validate_cache_shard(value)
    return value
