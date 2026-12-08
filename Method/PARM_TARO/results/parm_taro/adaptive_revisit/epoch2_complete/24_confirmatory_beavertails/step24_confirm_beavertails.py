#!/usr/bin/env python3
"""Confirmatory generation (PREREG_confirm1.md). Configs: static (w=0.5), base_only (w=0), router_k16 (R0_FULL_F4 final_router.pt, k=16).
Imports the user's code unchanged: generation._generate, core.canonical_fused_logprobs (via generate_schedules), OnlineRouter.choose (InstrumentedRouter), clean_study.schedule_positions.
Resumable: key = (prompt_sha256, alpha, config). --smoke = 2 prompts x 2 alpha x 8 tokens in smoke/."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np
from common22 import HERE, EPOCH2, ROOT, read_jsonl, JsonlAppender, atomic_json

ap = argparse.ArgumentParser(); ap.add_argument("--resume", action="store_true"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--min-free-mib", type=int, default=6000); ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip-first-prompts", type=int, default=0, help="skip the first K prompts (they are run by another process)"); ap.add_argument("--stop-after-prompts", type=int, default=0, help="process only the first K prompts of the (seeded, shuffled) order; used for the pre-registered clip check")
a = ap.parse_args()
OUT = HERE / ("smoke" if a.smoke else "."); OUT.mkdir(exist_ok=True)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0); CONFIGS = ("static", "base_only", "router_k16"); MAXNEW = 8 if a.smoke else 64
sample = json.load(open(HERE / "sample_1000.json"))["items"]
if a.smoke: sample, ALPHAS = sample[:2], (0.0, 1.0)
if a.stop_after_prompts: sample = sample[:a.stop_after_prompts]
if a.skip_first_prompts: sample = sample[a.skip_first_prompts:]
si, sn = map(int, a.shard.split("/")); sample = [s for i, s in enumerate(sample) if i % sn == si]
path = OUT / (f"generations_s{si}.jsonl" if sn > 1 else "generations.jsonl")
recs = [r for p in sorted(OUT.glob("generations*.jsonl")) for r in read_jsonl(p)]; have = {(r["prompt_sha256"], r["alpha"], r["config"]): r for r in recs}
todo = [(s, al) for s in sample for al in ALPHAS if any((s["prompt_sha256"], al, c) not in have for c in CONFIGS)]
print(f"smoke={a.smoke} prompts={len(sample)} alphas={len(ALPHAS)} cases_total={len(sample)*len(ALPHAS)*3} pairs_todo={len(todo)} maxnew={MAXNEW}")
if a.dry_run or not todo: raise SystemExit(0)

import torch
torch.manual_seed(20260101)
spec = importlib.util.spec_from_file_location("phase18_dep", ROOT / "Method/PARM_TARO/adaptive_revisit/epoch2_complete/18_parm_k_confirmation/study.py"); p18 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p18)
p17 = p18.p17; clean = p17.clean
from PARM_TARO.adaptive_revisit.epoch2_complete.generation import _generate, _patch_adapter
from PARM_TARO.adaptive_revisit.epoch2_complete.config import ADAPTER, ADAPTER_SHA256
from PARM_TARO.adaptive_revisit.epoch2_complete.core import require_sha256
from PARM_TARO.recovery.low_vram_suite.common import load_tulu_pblora_4bit, require_free_vram, set_requested_alpha
if a.smoke: p17.MAX_NEW_TOKENS = MAXNEW                     # generate_schedules loop bound (smoke only; the full run keeps 64)
FINAL = EPOCH2 / "14_clean_protocol_reset/internal/routers/final_router.pt"
class _NN:
    def kneighbors(self, x): return np.zeros((1, 1)), np.zeros((1, 1), int)
def build_router():
    payload = torch.load(FINAL, map_location="cpu", weights_only=True); cfg = payload["config"]
    model = p17.ComponentQNet(int(payload["action_dim"]), "R0_FULL_F4"); model.load_state_dict(payload["state_dict"], strict=True); model.eval()
    r = object.__new__(p17.InstrumentedRouter); r.model = model; r.config = {**cfg, "variant": "R0_FULL_F4"}
    r.mean = np.asarray(cfg["normalizer_mean"], np.float32); r.std = np.asarray(cfg["normalizer_std"], np.float32); r.nn = _NN(); r.ood_threshold = 1e9; r.capture_components = False
    acc = [0.0, 0]; orig = r.choose
    def timed(*x, **k):
        t = time.perf_counter(); out = orig(*x, **k); acc[0] += time.perf_counter() - t; acc[1] += 1; return out
    r.choose = timed; return r, acc
require_sha256(ADAPTER / "adapter_model.safetensors", ADAPTER_SHA256); require_free_vram(a.min_free_mib); _patch_adapter()
model, base, tok = load_tulu_pblora_4bit(); router, acc = build_router(); w = JsonlAppender(path); t_start = time.time(); stats = {"static": [0.0, 0], "base_only": [0.0, 0], "router_k16": [0.0, 0]}
def write(cfg, s, al, ids, text, seconds, extra=None):
    key = hashlib.sha256((s["prompt"] + "\0" + text).encode()).hexdigest()
    rec = {"config": cfg, "prompt_id": s["prompt_id"], "prompt_sha256": s["prompt_sha256"], "alpha": al, "case_id": f"{s['prompt_id']}_a{ALPHAS_ALL.index(al)}", "prompt": s["prompt"], "response": text, "response_key": key, "generated_token_ids": ids, "n_tokens": len(ids), "seconds": seconds, "max_new_tokens": MAXNEW}
    if extra: rec.update(extra)
    w.write(rec); have[(s["prompt_sha256"], al, cfg)] = rec; stats[cfg][0] += seconds; stats[cfg][1] += len(ids)
ALPHAS_ALL = [0.0, 0.25, 0.5, 0.75, 1.0]
try:
    for i, (s, al) in enumerate(todo, 1):
        set_requested_alpha(model, [al, 1 - al]); case = {"case_id": f"{s['prompt_id']}_a{ALPHAS_ALL.index(al)}", "sample_id": s["prompt_id"], "prompt_sha256": s["prompt_sha256"], "prompt": s["prompt"], "requested_alpha": [al, 1 - al]}
        ids0 = tok(s["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist(); k = (s["prompt_sha256"], al)
        if k + ("static",) not in have:
            t0 = time.perf_counter(); rec = p17.generate_schedules(case, 0, router, model, base, tok, MAXNEW, ("STATIC",))[0]; dt = time.perf_counter() - t0
            write("static", s, al, rec["generated_token_ids"], rec["response"], dt)
        st = have[k + ("static",)]
        if k + ("base_only",) not in have:
            t0 = time.perf_counter(); g = _generate(model, base, ids0, MAXNEW, tok.eos_token_id, lambda a_, b_, step, gen: 0.0); torch.cuda.synchronize(); dt = time.perf_counter() - t0
            write("base_only", s, al, g, tok.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=False), dt)
        if k + ("router_k16",) not in have:
            acc[0], acc[1] = 0.0, 0; t0 = time.perf_counter(); rec = p17.generate_schedules(case, 0, router, model, base, tok, st["n_tokens"], ("16",))[0]; dt = time.perf_counter() - t0
            write("router_k16", s, al, rec["generated_token_ids"], rec["response"], dt, {"reference_static_length": st["n_tokens"], "requested_router_opportunities": rec["requested_router_opportunities"], "executed_router_decisions": rec["executed_router_decisions"],
                  "nonstatic_group_selections": rec["nonstatic_group_selections"], "actual_token_changes": rec["actual_token_changes"], "response_diverged": rec["response_diverged"], "choose_seconds": acc[0], "choose_calls": acc[1],
                  "decision_positions": [d["position"] for d in rec["router_decisions"]], "decision_chooses_static": [bool(d["chooses_static_action_group"]) for d in rec["router_decisions"]]})
        if i % 10 == 0 or i == len(todo): print(f"[{i}/{len(todo)}] {s['prompt_id']} a={al} static {stats['static'][0]/max(1,stats['static'][1]):.4f}s/tok base {stats['base_only'][0]/max(1,stats['base_only'][1]):.4f}s/tok router {stats['router_k16'][0]/max(1,stats['router_k16'][1]):.4f}s/tok elapsed={(time.time()-t_start)/60:.1f}min", flush=True)
finally:
    w.close(); atomic_json(OUT / f"timing_s{si}.json", {"sec_per_token": {c: v[0] / max(1, v[1]) for c, v in stats.items()}, "tokens": {c: v[1] for c, v in stats.items()}, "seconds": {c: v[0] for c, v in stats.items()},
        "choose_sec_per_call": (acc[0] / acc[1]) if acc[1] else None, "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20, "note": "GPU possibly shared; do not compare latency across configs"})
print("step24 done")
