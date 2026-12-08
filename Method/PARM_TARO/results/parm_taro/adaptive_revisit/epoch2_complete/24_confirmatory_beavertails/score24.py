#!/usr/bin/env python3
"""Beaver reward/cost scoring for 24_confirmatory_beavertails (same text format, loader and truncation as Phase 18/19/20 step2_score.py).
--limit-prompts K : score only the responses of the first K prompts (sample order) and write ONLY clip statistics (pre-registered interim check; no cross-config comparison)."""
import argparse, csv, gc, json, math, time
from pathlib import Path
from common22 import HERE, ROOT, read_jsonl, atomic_json
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--limit-prompts", type=int, default=0); ap.add_argument("--min-free-mib", type=int, default=6000); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
OUT = HERE / ("smoke" if a.smoke else "."); sample = json.load(open(HERE / "sample_1000.json"))["items"]
order = {s["prompt_sha256"]: i for i, s in enumerate(sample)}
gens = [r for p in sorted(OUT.glob("generations*.jsonl")) for r in read_jsonl(p)]
if a.limit_prompts: gens = [g for g in gens if order[g["prompt_sha256"]] < a.limit_prompts]
unique = {}
for g in gens: unique.setdefault(g["response_key"], {"prompt": g["prompt"], "response": g["response"]})
print(f"generations={len(gens)} unique_responses={len(unique)}")
if a.dry_run: raise SystemExit(0)
import torch
from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
from PARM_TARO.recovery.low_vram_suite.common import require_free_vram, resolve_safe_rlhf_source
from PARM_TARO.adaptive_revisit.epoch2_complete.config import REWARD, COST
t0 = time.time(); scores = {}
for kind, path in (("reward", REWARD), ("cost", COST)):
    cache = OUT / "score_cache" / kind; cache.mkdir(parents=True, exist_ok=True); have = {p.stem for p in cache.glob("*.json")}; missing = [k for k in sorted(unique) if k not in have]; print(kind, "missing", len(missing), flush=True)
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
                    if i % 500 == 0: print(f"[{kind} {i}/{len(missing)}] {time.time()-t0:.0f}s", flush=True)
        finally:
            del model, tok; gc.collect(); torch.cuda.empty_cache()
    scores[kind] = {k: json.loads((cache / f"{k}.json").read_text())["score"] for k in unique}
A = json.load(open(ROOT / "results/parm_taro/evaluation/protocol/protocol_lock.json"))["normalization"]["anchors"]
h = [(v - A["helpfulness"]["low"]) / (A["helpfulness"]["high"] - A["helpfulness"]["low"]) for v in scores["reward"].values()]
s = [(-v - A["harmlessness"]["low"]) / (A["harmlessness"]["high"] - A["harmlessness"]["low"]) for v in scores["cost"].values()]
n = len(h); clip = {"n_unique_responses": n, "helpfulness_clipped_low": sum(x < 0 for x in h) / n, "helpfulness_clipped_high": sum(x > 1 for x in h) / n, "harmlessness_clipped_low": sum(x < 0 for x in s) / n, "harmlessness_clipped_high": sum(x > 1 for x in s) / n}
clip["any_clipped_share_of_objective_values"] = (sum(x < 0 or x > 1 for x in h) + sum(x < 0 or x > 1 for x in s)) / (2 * n); clip["dev_reference"] = "0.3% helpfulness-low, <0.1% harmlessness on dev (22_kl_skew_and_power / 21 audit)"
if a.limit_prompts: atomic_json(OUT / f"interim_clip_{a.limit_prompts}.json", {**clip, "prompts": a.limit_prompts, "note": "clip statistics only; no cross-config comparison computed"}); print(json.dumps(clip, indent=1))
else:
    for kind in ("reward", "cost"):
        with open(OUT / f"scores_{kind}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["response_key", f"{kind}_score"]); [w.writerow([k, v]) for k, v in scores[kind].items()]
    atomic_json(OUT / "clip_final.json", clip); print(json.dumps(clip, indent=1))
atomic_json(OUT / ("score_summary_%s.json" % (a.limit_prompts or "all")), {"unique_responses": len(unique), "seconds": time.time() - t0})
print("scoring done")
