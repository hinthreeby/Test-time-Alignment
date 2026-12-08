#!/usr/bin/env python3
"""Frozen estimate (PREREG section 5): hours = [15000*64*sec_per_token + 5000*16*sec_per_router_decision]/3600, measured on the smoke run in the GPU state at that moment.
sec_per_token = median over smoke cases (all three configs pooled; router cases exclude their own choose() time). Writes ESTIMATE.json; exit code 3 if > 24 h."""
import json, sys, statistics as st
from common22 import HERE, read_jsonl, atomic_json
g = read_jsonl(HERE / "smoke/generations.jsonl"); per = []; ch = []
for r in g:
    sec = r["seconds"] - (r.get("choose_seconds") or 0.0); per.append(sec / max(1, r["n_tokens"]))
    if r.get("choose_calls"): ch.append(r["choose_seconds"] / r["choose_calls"])
sec_tok = st.median(per); sec_dec = st.median(ch) if ch else 0.0
hours = (15000 * 64 * sec_tok + 5000 * 16 * sec_dec) / 3600
out = {"smoke_cases": len(g), "median_sec_per_token": sec_tok, "median_sec_per_router_decision": sec_dec, "estimated_hours_upper_bound": hours, "limit_hours": 24, "exceeds_limit": hours > 24,
       "note": "smoke uses 8 new tokens, so per-token time includes prefill and warm-up (conservative); GPU may be shared"}
atomic_json(HERE / "ESTIMATE.json", out); print(json.dumps(out, indent=1)); sys.exit(3 if hours > 24 else 0)
