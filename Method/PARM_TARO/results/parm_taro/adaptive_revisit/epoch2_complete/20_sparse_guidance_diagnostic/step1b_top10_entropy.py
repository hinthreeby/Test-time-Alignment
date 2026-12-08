#!/usr/bin/env python3
"""Step 1b (GPU): Base entropy (full vocab) and top-10 renormalised entropy on each Step-1 state's exact prefix
(prompt + static trajectory prefix, from states.csv). Sanity check: full-vocab entropy must match states.base_entropy.
Output: step1/top10_entropy.csv (resumable). Uses only the Base view (adapter disabled)."""
from __future__ import annotations
import argparse, csv, json, time
import torch
from common20 import HERE, EPOCH2, ROOT, read_jsonl, JsonlAppender, atomic_json

ap = argparse.ArgumentParser(); ap.add_argument("--resume", action="store_true"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--min-free-mib", type=int, default=15000)
a = ap.parse_args()
rows = list(csv.DictReader(open(EPOCH2 / "02_state_dataset/states.csv")))
out_path = HERE / "step1" / ("top10_smoke.jsonl" if a.smoke else "top10_entropy.jsonl")
if a.smoke: rows = rows[:4]
done = {r["state_id"] for r in read_jsonl(out_path)} if a.resume else set()
todo = [r for r in rows if r["state_id"] not in done]
print(f"states={len(rows)} todo={len(todo)}")
if a.dry_run: print("dry-run: no model loaded; est ~0.05 s/state"); raise SystemExit(0)
from PARM_TARO.recovery.low_vram_suite.common import load_tulu_pblora_4bit, require_free_vram
from PARM_TARO.adaptive_revisit.epoch2_complete.generation import _patch_adapter
from PARM_TARO.adaptive_revisit.epoch2_complete.config import ADAPTER, ADAPTER_SHA256
from PARM_TARO.adaptive_revisit.epoch2_complete.core import require_sha256
require_sha256(ADAPTER / "adapter_model.safetensors", ADAPTER_SHA256); require_free_vram(a.min_free_mib); _patch_adapter()
model, base, tok = load_tulu_pblora_4bit(); w = JsonlAppender(out_path); t0 = time.time(); maxdiff = 0.0
with torch.inference_mode():
    for i, r in enumerate(todo, 1):
        ids = json.loads(r["prefix_token_ids"]); x = torch.tensor([ids], device="cuda"); m = torch.ones_like(x)
        lg = base(input_ids=x, attention_mask=m, position_ids=m.cumsum(-1) - 1, use_cache=False).logits[0, -1].float()
        lp = torch.log_softmax(lg, -1); H = float(-(lp.exp() * lp).sum())
        t10 = torch.topk(lp, 10).values; lp10 = torch.log_softmax(t10, -1); H10 = float(-(lp10.exp() * lp10).sum())
        maxdiff = max(maxdiff, abs(H - float(r["base_entropy"])))
        w.write({"state_id": r["state_id"], "entropy_full_recomputed": H, "entropy_top10": H10, "entropy_full_csv": float(r["base_entropy"])})
        if i % 200 == 0: print(f"[{i}/{len(todo)}] {time.time()-t0:.0f}s maxdiff={maxdiff:.2e}", flush=True)
res = read_jsonl(out_path)
if not a.smoke:
    with open(HERE / "step1/top10_entropy.csv", "w", newline="") as f:
        cw = csv.writer(f); cw.writerow(["state_id", "entropy_top10", "entropy_full_recomputed", "entropy_full_csv"])
        for q in res: cw.writerow([q["state_id"], q["entropy_top10"], q["entropy_full_recomputed"], q["entropy_full_csv"]])
md = max(abs(q["entropy_full_recomputed"] - q["entropy_full_csv"]) for q in res)
atomic_json(HERE / "step1" / ("top10_smoke_summary.json" if a.smoke else "top10_summary.json"), {"n": len(res), "max_abs_entropy_full_diff": md, "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20, "seconds": time.time() - t0})
print("done", len(res), "max |H_full - csv| =", md)
