#!/usr/bin/env python3
"""Run the offline, no-training 250-state confidence audit."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / ".git").exists())
for entry in (ROOT / "Method/Router_Apdative", ROOT / "Method/PARM_TARO", ROOT):
    value = str(entry)
    if value not in sys.path:
        sys.path.insert(0, value)

from PARM_TARO.adaptive_revisit.same_token_confidence.audit import run  # noqa: E402


if __name__ == "__main__":
    result = run(ROOT)
    print(result["verdict"])

