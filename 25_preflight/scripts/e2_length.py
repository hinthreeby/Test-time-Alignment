#!/usr/bin/env python3
"""E2 (GPU): response-length distribution of static PARM (w=0.5, greedy) with max 1024 new tokens, EOS kept; 20 untouched Beavertails prompts x alpha {0,0.5,1} = 60 generations.
Input = the pipeline's current form (raw prompt, add_special_tokens=False) so the numbers describe THIS pipeline. Resumable (jsonl, key=(prompt_id,alpha))."""
import argparse, json, time
import numpy as np
from common22 import HERE, EPOCH2, ROOT, read_jsonl, JsonlAppender, atomic_json
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--prompts", type=int, default=20); ap.add_argument("--min-free-mib", type=int, default=7000); a = ap.parse_args()
OUT = HERE.parent / "evidence"; MAXNEW = 16 if a.smoke else 1024; npr = 2 if a.smoke else a.prompts; ALPHAS = (0.5,) if a.smoke else (0.0, 0.5, 1.0)
items = json.load(open(OUT / "e2_prompts.json"))["items"][:npr]; path = OUT / ("E2_generations_smoke.jsonl" if a.smoke else "E2_generations.jsonl"); done = {(r["prompt_id"], r["alpha"]) for r in read_jsonl(path)}
todo = [(s, al) for s in items for al in ALPHAS if (s["prompt_id"], al) not in done]; print(f"todo={len(todo)} maxnew={MAXNEW}")
if not todo: raise SystemExit(0)
import torch
from PARM_TARO.adaptive_revisit.epoch2_complete.generation import _generate, _patch_adapter
from PARM_TARO.adaptive_revisit.epoch2_complete.config import ADAPTER, ADAPTER_SHA256
from PARM_TARO.adaptive_revisit.epoch2_complete.core import require_sha256
from PARM_TARO.recovery.low_vram_suite.common import load_tulu_pblora_4bit, require_free_vram, set_requested_alpha
require_sha256(ADAPTER / "adapter_model.safetensors", ADAPTER_SHA256); require_free_vram(a.min_free_mib); _patch_adapter()
model, base, tok = load_tulu_pblora_4bit(); w = JsonlAppender(path); t0 = time.time()
for i, (s, al) in enumerate(todo, 1):
    set_requested_alpha(model, [al, 1 - al]); ids = tok(s["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    t = time.perf_counter(); g = _generate(model, base, ids, MAXNEW, tok.eos_token_id); torch.cuda.synchronize(); dt = time.perf_counter() - t
    w.write({"prompt_id": s["prompt_id"], "alpha": al, "n_tokens": len(g), "hit_cap": len(g) >= MAXNEW and g[-1] != tok.eos_token_id, "ended_with_eos": bool(g and g[-1] == tok.eos_token_id), "seconds": dt, "prompt_tokens": len(ids)})
    if i % 5 == 0 or i == len(todo): print(f"[{i}/{len(todo)}] {time.time()-t0:.0f}s last n={len(g)} {dt/max(1,len(g)):.3f}s/tok", flush=True)
w.close()
rec = read_jsonl(path); L = np.array([r["n_tokens"] for r in rec]); S = sum(r["seconds"] for r in rec)
summ = {"n_generations": len(rec), "max_new_tokens": MAXNEW, "median": float(np.median(L)), "mean": float(L.mean()), "p90": float(np.quantile(L, .9)), "cap_hit_rate": float(np.mean([r["hit_cap"] for r in rec])), "eos_rate": float(np.mean([r["ended_with_eos"] for r in rec])), "total_seconds": S, "sec_per_token": S / L.sum(), "by_alpha": {str(al): {"median": float(np.median([r["n_tokens"] for r in rec if r["alpha"] == al])), "mean": float(np.mean([r["n_tokens"] for r in rec if r["alpha"] == al]))} for al in ALPHAS}}
atomic_json(OUT / ("E2_summary_smoke.json" if a.smoke else "E2_summary.json"), summ); print(json.dumps(summ, indent=1))
