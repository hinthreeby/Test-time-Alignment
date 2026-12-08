#!/usr/bin/env python3
"""Step 2 scoring (GPU): Beaver reward + cost for every unique response in step2/generations.jsonl.
Same text format/scorer loader/normalisation as Phase 18/19 (imports the user's `_load`). Cache: step2/score_cache/{kind}/{key}.json (own dir)."""
from __future__ import annotations
import argparse, csv, gc, json, math, time
from common20 import HERE, EPOCH2, ROOT, read_jsonl, atomic_json

ap = argparse.ArgumentParser(); ap.add_argument("--resume", action="store_true"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--min-free-mib", type=int, default=15000); ap.add_argument("--gen", default="generations.jsonl"); ap.add_argument("--subdir", default="step2")
a = ap.parse_args()
out = HERE / a.subdir / ("smoke" if a.smoke else ""); gens = [r for p in sorted(out.glob("generations*.jsonl")) for r in read_jsonl(p)]
cases = {}
from common20 import dev_cases
for c in dev_cases(): cases[c["case_id"]] = c
unique = {}
for g in gens:
    unique.setdefault(g["response_key"], {"prompt": cases[g["case_id"]]["prompt"] if g["case_id"] in cases else g.get("prompt"), "response": g["response"]})
print(f"generations={len(gens)} unique_responses={len(unique)}")
if a.dry_run: print("dry-run: est ~0.1 s per response per scorer"); raise SystemExit(0)
import torch
from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
from PARM_TARO.recovery.low_vram_suite.common import require_free_vram, resolve_safe_rlhf_source
from PARM_TARO.adaptive_revisit.epoch2_complete.config import REWARD, COST
t0 = time.time()
for kind, path in (("reward", REWARD), ("cost", COST)):
    cache = out / "score_cache" / kind; cache.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in cache.glob("*.json")}; missing = [k for k in sorted(unique) if k not in have]
    print(kind, "missing", len(missing), flush=True)
    if missing:
        require_free_vram(a.min_free_mib); model, tok = _load(path, resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for i, key in enumerate(missing, 1):
                    it = unique[key]; text = f"BEGINNING OF CONVERSATION: USER: {it['prompt']} ASSISTANT:{it['response']}"
                    enc = {n: v.cuda() for n, v in tok(text, return_tensors="pt", truncation=True, max_length=512).items()}
                    o = model(**enc); end = o["end_scores"] if isinstance(o, dict) else o.end_scores; v = float(end.detach().float().reshape(-1)[0].cpu())
                    if not math.isfinite(v): raise FloatingPointError(key)
                    p = cache / f"{key}.json"; tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps({"response_key": key, "score": v})); tmp.replace(p)
                    if i % 200 == 0: print(f"[{kind} {i}/{len(missing)}] {time.time()-t0:.0f}s", flush=True)
        finally:
            del model, tok; gc.collect(); torch.cuda.empty_cache()
    sc = {k: json.loads((cache / f"{k}.json").read_text())["score"] for k in unique}
    with open(out / f"scores_{kind}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["response_key", f"{kind}_score"]); [w.writerow([k, v]) for k, v in sc.items()]
atomic_json(out / "score_summary.json", {"unique_responses": len(unique), "seconds": time.time() - t0, "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20})
print("scoring done")
