#!/usr/bin/env python3
"""Step 2 (GPU): Sparse static PARM generation. PREREG v1 section 6 = 37 configurations x 455 cases (91 dev prompts x 5 alpha).
Thin wrapper around the user's own generation code: `generation._generate` (chooser hook) and
`core.canonical_fused_logprobs` are IMPORTED, not copied. The chooser only decides w per step and logs H_t.

  --phase calib   : static_parm + base_only, then writes step2/tau_table.json + folds.json
  --phase 2a      : entropy/position/random at r in {0.1,0.3,0.5}
  --phase 2b      : rest of grid (see PREREG sec. 6)
Records: step2/generations.jsonl (append+fsync; key=(prompt_sha256, alpha, config_id)). --smoke writes to step2/smoke/.
"""
from __future__ import annotations
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
from common20 import HERE, EPOCH2, ROOT, dev_cases, read_jsonl, JsonlAppender, atomic_json

STATIC_W = 0.5; MAXNEW = 64
R_ALL = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8]

def C(cid, kind, r=None, seed=None): return {"config_id": cid, "kind": kind, "r": r, "seed": seed}

def plan(phase: str):
    calib = [C("static_parm", "static"), C("base_only", "base")]
    a2 = []
    for r in (0.1, 0.3, 0.5):
        a2 += [C(f"ent_r{r}", "ent", r), C(f"pos_r{r}", "pos", r)] + [C(f"rand_r{r}_s{s}", "rand", r, s) for s in (1, 2)]
    b2 = []
    for r in (0.05, 0.2, 0.8):
        b2 += [C(f"ent_r{r}", "ent", r), C(f"pos_r{r}", "pos", r)] + [C(f"rand_r{r}_s{s}", "rand", r, s) for s in (1, 2)]
    b2 += [C(f"even_r{r}", "even", r) for r in R_ALL]
    b2 += [C(f"anti_r{r}", "anti", r) for r in (0.1, 0.3, 0.5)]
    b2 += [C(f"ent10_r{r}", "ent10", r) for r in (0.1, 0.3)]
    return {"calib": calib, "2a": a2, "2b": b2}[phase], calib + a2 + b2

class Gate:
    """Per-case gate/weight policy. Logs H_t (full-vocab Base entropy) and top-10 renormalised entropy for every step."""
    def __init__(self, cfg, tau, case):
        self.cfg, self.tau, self.log = cfg, tau, {"H": [], "H10": [], "g": [], "w": []}
        self.rng = np.random.default_rng([int(cfg["seed"] or 0), int(case["prompt_sha256"][:8], 16), int(round(case["alpha_helpfulness"] * 4))]) if cfg["kind"] == "rand" else None
    def __call__(self, a, b, step, generated):
        import torch
        H = float(-(a.exp() * a).sum()); t10 = torch.log_softmax(torch.topk(a, 10).values, -1); H10 = float(-(t10.exp() * t10).sum())
        k, r = self.cfg["kind"], self.cfg["r"]
        if k == "static": g, w = 1, STATIC_W
        elif k == "base": g, w = 0, 0.0
        elif k in ("ent", "anti"):
            g = int(H > self.tau["full"][str(r)]); w = (STATIC_W if g else 0.0) if k == "ent" else (0.0 if g else STATIC_W)
        elif k == "ent10": g = int(H10 > self.tau["top10"][str(r)]); w = STATIC_W if g else 0.0
        elif k == "pos": g = int(step < round(r * MAXNEW)); w = STATIC_W if g else 0.0
        elif k == "rand": g = int(self.rng.random() < r); w = STATIC_W if g else 0.0
        elif k == "even": g = int(math.floor((step + 1) * r + 1e-12) > math.floor(step * r + 1e-12)); w = STATIC_W if g else 0.0
        else: raise ValueError(k)
        self.log["H"].append(round(H, 6)); self.log["H10"].append(round(H10, 6)); self.log["g"].append(g); self.log["w"].append(w)
        return w

def load_tau(path: Path):
    return json.load(open(path)) if path.is_file() else None

def make_tau(records, out: Path):
    H = np.concatenate([r["H"] for r in records if r["config_id"] == "static_parm"]); H10 = np.concatenate([r["H10"] for r in records if r["config_id"] == "static_parm"])
    t = {"definition": "tau_r = quantile(1-r) of Base entropy H_t pooled over every generated step of the static_parm trajectories (dev, all alpha)",
         "n_steps": int(len(H)), "full": {str(r): float(np.quantile(H, 1 - r)) for r in R_ALL}, "top10": {str(r): float(np.quantile(H10, 1 - r)) for r in R_ALL},
         "static_mean_H": float(H.mean())}
    atomic_json(out, t); return t

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", required=True, choices=["calib", "2a", "2b"]); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--finalize", action="store_true"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--min-free-mib", type=int, default=15000)
    a = ap.parse_args()
    global MAXNEW
    out = HERE / "step2" / ("smoke" if a.smoke else ""); out.mkdir(parents=True, exist_ok=True)
    si, sn = map(int, a.shard.split("/")); cases = dev_cases(a.smoke); maxnew = 8 if a.smoke else MAXNEW
    MAXNEW = maxnew
    cfgs, allc = plan(a.phase); assert len(allc) == 37 and len({c["config_id"] for c in allc}) == 37, "PREREG config count"
    gen_path = out / (f"generations_s{si}.jsonl" if sn > 1 else "generations.jsonl")
    recs = [r for p in sorted(out.glob("generations*.jsonl")) for r in read_jsonl(p)]
    done = {(r["prompt_sha256"], r["alpha_helpfulness"], r["config_id"]) for r in recs}
    todo = [(c, k) for c in cfgs for j, k in enumerate(cases) if j % sn == si and (k["prompt_sha256"], k["alpha_helpfulness"], c["config_id"]) not in done]
    if a.finalize: todo = []
    sec_tok = None
    sm = HERE / "step2/smoke/timing.json"
    if sm.is_file(): sec_tok = json.load(open(sm))["sec_per_token"]
    print(f"phase={a.phase} configs={len(cfgs)} cases={len(cases)} todo_cases={len(todo)} (of {len(cfgs)*len(cases)}) already_done={len(cfgs)*len(cases)-len(todo)}")
    print("estimated hours:", "CHƯA ĐO (chưa có smoke)" if sec_tok is None else f"{len(todo)*MAXNEW*sec_tok/3600:.2f} (from smoke sec/token={sec_tok:.4f}; upper bound, EOS stops early)")
    if a.dry_run: return
    tau_path = out / "tau_table.json"; tau = load_tau(tau_path)
    if a.phase != "calib" and tau is None: raise SystemExit("tau_table.json missing: run --phase calib first")
    if not todo and not a.finalize: print("nothing to do"); return
    import torch
    torch.manual_seed(20260101); torch.use_deterministic_algorithms(True, warn_only=True)
    from PARM_TARO.recovery.low_vram_suite.common import load_tulu_pblora_4bit, require_free_vram, set_requested_alpha
    from PARM_TARO.adaptive_revisit.epoch2_complete.generation import _generate, _patch_adapter
    from PARM_TARO.adaptive_revisit.epoch2_complete.config import ADAPTER, ADAPTER_SHA256
    from PARM_TARO.adaptive_revisit.epoch2_complete.core import require_sha256
    require_sha256(ADAPTER / "adapter_model.safetensors", ADAPTER_SHA256); require_free_vram(a.min_free_mib); _patch_adapter()
    model = None; w = JsonlAppender(gen_path); t_start = time.time(); ntok = 0; tsec = 0.0
    if todo:
        model, base, tok = load_tulu_pblora_4bit()
        try:
            for i, (c, k) in enumerate(todo, 1):
                set_requested_alpha(model, k["requested_alpha"])
                ids = tok(k["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
                gate = Gate(c, tau, k)
                t0 = time.perf_counter(); gen = _generate(model, base, ids, MAXNEW, tok.eos_token_id, gate); torch.cuda.synchronize(); dt = time.perf_counter() - t0
                text = tok.decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                n = len(gen); ntok += n; tsec += dt; g = gate.log["g"]; wv = gate.log["w"]
                w.write({"config_id": c["config_id"], "kind": c["kind"], "r_nominal": c["r"], "seed": c["seed"], "case_id": k["case_id"], "prompt_sha256": k["prompt_sha256"],
                         "alpha_helpfulness": k["alpha_helpfulness"], "fold": k["fold"], "generated_token_ids": gen, "n_tokens": n, "response": text,
                         "response_key": hashlib.sha256((k["prompt"] + "\0" + text).encode()).hexdigest(), "gate_open_steps": int(sum(g)), "gate_rate_measured": sum(g) / max(1, n),
                         "guided_steps": int(sum(1 for x in wv if x > 0)), "guided_rate_measured": sum(1 for x in wv if x > 0) / max(1, n),
                         "H": gate.log["H"], "H10": gate.log["H10"], "g": g, "seconds": dt, "max_new_tokens": MAXNEW})
                if i % 20 == 0 or i == len(todo): print(f"[{i}/{len(todo)}] {c['config_id']} {k['case_id']} {tsec/max(1,ntok):.4f}s/tok elapsed={(time.time()-t_start)/60:.1f}min", flush=True)
        finally:
            peak = torch.cuda.max_memory_allocated() / 2**20; atomic_json(out / f"memory_{a.phase}.json", {"peak_allocated_mib": peak, "suggested_min_free_mib": int(math.ceil(peak * 1.25 / 100) * 100)})
            del model; torch.cuda.empty_cache()
    w.close()
    if a.phase == "calib" and a.finalize:
        recs = [r for p in sorted(out.glob("generations*.jsonl")) for r in read_jsonl(p)]
        assert len({(r["prompt_sha256"], r["alpha_helpfulness"], r["config_id"]) for r in recs}) == len(cases) * 2, "calib incomplete"
        if not any(r["config_id"] == "static_parm" for r in recs): raise SystemExit("no static records")
        make_tau(recs, tau_path)
        ps = sorted({k["prompt_sha256"] for k in cases}); folds = {p: i % 3 for i, p in enumerate(ps)}
        atomic_json(out / "folds.json", {"rule": "sort prompt sha256; fold = rank mod 3", "folds": folds})
    if ntok: atomic_json(out / (f"timing_s{si}.json" if sn > 1 else "timing.json"), {"sec_per_token": tsec / ntok, "tokens": ntok, "cases": len(todo), "note": "single job, GPU possibly shared; do not compare latency across conditions"})
    # PREREG config list (written once, with the phase run)
    atomic_json(out / "config_list.json", {"n_configs": len(allc), "configs": allc})

if __name__ == "__main__":
    main()
