#!/usr/bin/env python3
"""Task 1 (GPU, forward only): effect of the symmetric_kl train/serve skew on router decisions.
For each state: forward Base+PARM once on prompt+prefix, build the REAL router feature vector twice
(infer_form = current code; train_form = symmetric_kl replaced by KL(Base||static)+KL(PARM||static) through a monkeypatch of
compute_prompt_features only), run the frozen checkpoint (weights_only=True) and log Q per candidate group.
No training, no generation, no FINAL_HOLDOUT."""
from __future__ import annotations
import argparse, gc, importlib.util, json, math, random, time
from pathlib import Path
import numpy as np
from common22 import HERE, EPOCH2, ROOT, read_jsonl, JsonlAppender, atomic_json, dev_prompts, dev_fold

ap = argparse.ArgumentParser(); ap.add_argument("--sample", choices=["p19", "p18pos"], default="p19"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--min-free-mib", type=int, default=6000); ap.add_argument("--per-position", type=int, default=100)
a = ap.parse_args()
OUT = HERE / "task1_kl_skew"; OUT.mkdir(exist_ok=True)
outfile = OUT / (f"states_{a.sample}" + ("_smoke" if a.smoke else "") + ".jsonl")
P19 = EPOCH2 / "19_guidance_decision_diagnostic"; P18 = EPOCH2 / "18_parm_k_confirmation/exploratory_phase17_reuse"; P17 = EPOCH2 / "17_component_k_interaction/internal/full"

def states_p19():
    rows = read_jsonl(P19 / "internal/full_decision_states.jsonl")
    return [{"key": f"p19|{r['case_id']}|s{r['seed']}", "prompt_sha256": r["prompt_sha256"], "alpha": float(r["alpha_helpfulness"]), "seed": int(r["seed"]), "position": int(r["position"]),
             "prefix": r["prefix_response_token_ids"], "log": {k: r["decision"].get(k) for k in ("actionable", "apply_index", "chosen_index", "predicted_q_keep", "predicted_q_apply", "candidate_token_ids", "prompt_token_count")}} for r in rows]

def states_p18pos():
    rng = random.Random(20260101); positions = (0, 1, 2, 4, 8, 24, 32, 48, 63)
    recs = [r for r in read_jsonl(P18 / "internal/generations.jsonl") if r.get("architecture") == "R0_FULL_F4" and r.get("k") == "FULL"]
    out = []
    for pos in positions:
        ok = [r for r in recs if len(r["generated_token_ids"]) > pos]; rng.shuffle(ok)
        for r in ok[:a.per_position]:
            out.append({"key": f"p18|{r['case_id']}|s{r['seed']}|t{pos}", "prompt_sha256": r["prompt_sha256"], "alpha": float(r["alpha_helpfulness"]), "seed": int(r["seed"]), "position": pos, "prefix": r["generated_token_ids"][:pos], "log": None})
    return out

states = states_p19() if a.sample == "p19" else states_p18pos()
if a.smoke: states = states[:40]
done = {r["key"] for r in read_jsonl(outfile)}; todo = [s for s in states if s["key"] not in done]
print(f"sample={a.sample} states={len(states)} todo={len(todo)} out={outfile.name}")
print("estimate: ~0.7-1.5 s/state (2 forwards + 4 router calls on CPU) => %.0f-%.0f min" % (len(todo) * 0.7 / 60, len(todo) * 1.5 / 60))
if a.dry_run or not todo: raise SystemExit(0)

import torch
spec = importlib.util.spec_from_file_location("phase19_dep", ROOT / "Method/PARM_TARO/adaptive_revisit/epoch2_complete/19_guidance_decision_diagnostic/study.py"); p19 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p19)
p17 = p19.p17; oldonline = p17.oldonline
from PARM_TARO.adaptive_revisit.epoch2_complete.core import canonical_fused_logprobs, distribution_statistics
from PARM_TARO.adaptive_revisit.epoch2_complete.generation import _patch_adapter
from PARM_TARO.adaptive_revisit.epoch2_complete.config import ADAPTER, ADAPTER_SHA256, STATIC_WEIGHT
from PARM_TARO.adaptive_revisit.epoch2_complete.core import require_sha256
from PARM_TARO.recovery.low_vram_suite.common import load_tulu_pblora_4bit, require_free_vram, set_requested_alpha

# ---- monkeypatch: only symmetric_kl, only inside the router's namespace --------------------------------------------------
_orig = oldonline.compute_prompt_features; FORM = {"v": "infer"}; LAST = {}
def _train_form_symkl(a_, b_):
    static = canonical_fused_logprobs(a_, b_, STATIC_WEIGHT)
    return float(distribution_statistics(static, a_)["kl_w_to_static"]) + float(distribution_statistics(static, b_)["kl_w_to_static"])
def _patched(a_, b_, **kw):
    s = _orig(a_, b_, **kw); LAST["infer_symkl"] = s["symmetric_kl"]; LAST["base_entropy"] = s["base_entropy"]; LAST["parm_entropy"] = s["parm_entropy"]
    if FORM["v"] == "train":
        s = dict(s); s["symmetric_kl"] = _train_form_symkl(a_, b_); LAST["train_symkl"] = s["symmetric_kl"]
    return s
oldonline.compute_prompt_features = _patched

class _NN:   # OOD diagnostic is not needed; keep choose() runnable without loading the training set
    def kneighbors(self, x): return np.zeros((1, 1)), np.zeros((1, 1), int)

def build_router(path):
    payload = torch.load(path, map_location="cpu", weights_only=True); cfg = payload["config"]
    model = p17.ComponentQNet(int(payload["action_dim"]), cfg["variant"]); model.load_state_dict(payload["state_dict"]); model.eval()
    r = object.__new__(p17.InstrumentedRouter); r.model, r.config = model, cfg
    r.mean = np.asarray(cfg["normalizer_mean"], np.float32); r.std = np.asarray(cfg["normalizer_std"], np.float32)
    r.nn = _NN(); r.ood_threshold = 1e9; r.capture_components = True; return r

def ckpt(variant, fold, seed):
    return (P18 / f"internal/models/R0_FULL_F4_fold{fold}_seed{seed}.pt") if variant == "R0" else (P17 / f"models/R6_ACTION_ONLY_fold{fold}_seed{seed}.pt")

prompts = dev_prompts(); fold_of = dev_fold(); W = p17.WEIGHTS
require_sha256(ADAPTER / "adapter_model.safetensors", ADAPTER_SHA256); require_free_vram(a.min_free_mib); _patch_adapter()
model, base, tok = load_tulu_pblora_4bit()
writer = JsonlAppender(outfile); t0 = time.time(); routers = {}
def run_choice(router, form, a_, b_, alpha, step, n_prompt, bh, ph, prefix_ids, case_key):
    FORM["v"] = form; router.capture_components = True; router.current_case_id = case_key; router.current_prefix_token_ids = prefix_ids; router.current_prompt_token_count = n_prompt
    with torch.inference_mode():
        sel = router.choose(a_, b_, alpha, step, n_prompt, bh, ph)
    pred = router.model.last["pred"][0].cpu().numpy().astype(float); x = router.model.last["x"][0].cpu().numpy() * router.std + router.mean
    dec = p19.decision_from_scores(pred, sel["candidate_token_ids"])
    return {"scores": pred.tolist(), "candidate_token_ids": sel["candidate_token_ids"], "chosen_index": dec["chosen_index"], "chosen_token_id": int(sel["candidate_token_ids"][dec["chosen_index"]]),
            "chosen_weight": float(W[dec["chosen_index"]]), "apply_index": dec["apply_index"], "q_keep": dec["predicted_q_keep"], "q_apply": dec["predicted_q_apply"],
            "advantage": dec["predicted_advantage"], "actionable": dec["actionable"], "n_groups": int(sel["action_group_count"]), "raw_x": x}, x
try:
    for i, s in enumerate(todo, 1):
        h = s["prompt_sha256"]; fold = fold_of[h]; alpha = s["alpha"]
        set_requested_alpha(model, [alpha, 1 - alpha]); start = tok(prompts[h], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
        prefix = start + list(s["prefix"]); xin = torch.tensor([prefix], dtype=torch.long, device="cuda"); mask = torch.ones_like(xin)
        with torch.inference_mode():
            ao = base(input_ids=xin, attention_mask=mask, position_ids=mask.cumsum(-1) - 1, use_cache=False, output_hidden_states=True)
            bo = model(input_ids=xin, attention_mask=mask, position_ids=mask.cumsum(-1) - 1, use_cache=False, output_hidden_states=True)
            a_ = torch.log_softmax(ao.logits[0, -1].float(), -1); b_ = torch.log_softmax(bo.logits[0, -1].float(), -1); bh = ao.hidden_states[-1][0, -1]; ph = bo.hidden_states[-1][0, -1]
        rec = {"key": s["key"], "sample": a.sample, "prompt_sha256": h, "alpha": alpha, "seed": s["seed"], "fold": fold, "position": s["position"], "n_prompt_tokens": len(start), "n_prefix": len(s["prefix"])}
        if s["log"] and s["log"].get("prompt_token_count") is not None: rec["prompt_token_count_matches_log"] = int(s["log"]["prompt_token_count"]) == len(start)
        for variant in ("R0", "R6"):
            k = (variant, fold, s["seed"])
            if k not in routers: routers[k] = build_router(ckpt(variant, fold, s["seed"]))
            r = routers[k]
            for form in ("infer", "train"):
                res, x = run_choice(r, form, a_, b_, alpha, s["position"], len(start), bh, ph, prefix, s["key"])
                rec[f"{variant}_{form}"] = {kk: vv for kk, vv in res.items() if kk != "raw_x"}
                if variant == "R0":
                    rec[f"x16_{form}"] = float(x[0, 16]); rec[f"symkl_{form}"] = LAST["infer_symkl"] if form == "infer" else LAST["train_symkl"]
                    if form == "infer":
                        rec["base_entropy"] = LAST["base_entropy"]; rec["parm_entropy"] = LAST["parm_entropy"]
                        if i <= 20:   # determinism check: repeat the identical call
                            res2, x2 = run_choice(r, "infer", a_, b_, alpha, s["position"], len(start), bh, ph, prefix, s["key"]); rec["rerun_max_abs_x_diff"] = float(np.abs(x - x2).max()); rec["rerun_max_abs_q_diff"] = float(np.abs(np.asarray(res["scores"]) - np.asarray(res2["scores"])).max())
                    # all other 928 features must be identical between forms
                    if form == "train": rec["x_diff_other_dims_max"] = float(np.delete(np.abs(x - np.asarray(rec["_x_infer"])), 16, axis=1).max()); 
                    if form == "infer": rec["_x_infer"] = x.tolist()
        rec.pop("_x_infer", None)
        rec["log19"] = s["log"]; writer.write(rec)
        if i % 25 == 0 or i == len(todo): print(f"[{i}/{len(todo)}] {s['key']} {(time.time()-t0)/i:.2f}s/state elapsed={(time.time()-t0)/60:.1f}min", flush=True)
finally:
    writer.close(); atomic_json(OUT / f"memory_{a.sample}{'_smoke' if a.smoke else ''}.json", {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20})
print("task1 measure done")
