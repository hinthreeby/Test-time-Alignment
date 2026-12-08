#!/usr/bin/env python3
"""Compatibility entry point for the complete multi-objective evaluator.

The previous file was a truncated fragment of ``eval_multi.py`` and could not
be parsed or executed.  Keep a single implementation of HV, MIP, scoring,
normalization, pairing, and bootstrap logic by re-exporting the public API from
``eval_multi``.  This module works both as a script and as ``eval.eval_multi_v2``.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

_implementation = importlib.import_module("eval_multi")

# Preserve compatibility for code that imports helpers from eval_multi_v2.
__all__ = [name for name in dir(_implementation) if not name.startswith("_")]
globals().update({name: getattr(_implementation, name) for name in __all__})


if __name__ == "__main__":
    _implementation.main()
