#!/usr/bin/env python3
"""Phase 20c (GPU): anti_gate configs of PREREG_v2 (w=0 where gate open, w=0.5 elsewhere). Imports the user's `_generate`
and `canonical_fused_logprobs`; chooser only returns w and logs H_t. Output: phase20c/generations*.jsonl (resumable, fsync).
  --phase c1 : static_parm, anti_pos_m1, anti_ent_r0.1, anti_rand_r0.1_s{1,2,3}
  --phase c2 : anti_pos_m6, anti_pos_m19, anti_ent_r0.3, anti_rand_r0.3_s{1,2,3}   (12 runs total with c1)"""
from __future__ import annotations
import argparse, hashlib, json, math, time
import numpy as np
from common20 import HERE, dev_cases, read_jsonl, JsonlAppender, atomic_json

def C(cid, kind, r=None, seed=None): return {"config_id": cid, "kind": kind, "r": r, "seed": seed}
C1 = [C("static_parm", "static"), C("anti_pos_m1", "anti_pos", 1), C("anti_ent_r0.1", "anti_ent", 0.1)] + [C(f"anti_rand_r0.1_s{s}", "anti_rand", 0.1, s) for s in (1, 2, 3)]
C2 = [C("anti_pos_m6", "anti_pos", 6), C("anti_pos_m19", "anti_pos", 19), C("anti_ent_r0.3", "anti_ent", 0.3)] + [C(f"anti_rand_r0.3_s{s}", "anti_rand", 0.3, s) for s in (1, 2, 3)]
assert len(C1 + C2) == 12

class Gate:
    def __init__(self, cfg, tau, case):
        self.cfg, self.tau, self.log = cfg, tau, {"H": [], "H10": [], "g": [], "w": []}
        self.rng = np.random.default_rng([int(cfg["seed"] or 0), int(case["prompt_sha256"][:8], 16), int(round(case["alpha_helpfulness"] * 4))]) if cfg["kind"] == "anti_rand" else None
    def __call__(self, a, b, step, generated):
        import torch
        H = float(-(a.exp() * a).sum()); t10 = torch.log_softmax(torch.topk(a, 10).values, -1); H10 = float(-(t10.exp() * t10).sum())
        k, r = self.cfg["kind"], self.cfg["r"]
        if k == "static": g, w = 1, 0.5
        elif k == "anti_ent": g = int(H > self.tau["full"][str(r)]); w = 0.0 if g else 0.5
        elif k == "anti_pos": g = int(step < r); w = 0.0 if g else 0.5
        elif k == "anti_rand": g = int(self.rng.random() < r); w = 0.0 if g else 0.5
        else: raise ValueError(k)
        self.log["H"].append(round(H, 6)); self.log["H10"].append(round(H10, 6)); self.log["g"].append(g); self.log["w"].append(w)
        return w

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", required=True, choices=["c1", "c2"]); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--min-free-mib", type=int, default=5500)
    a = ap.parse_args(); si, sn = map(int, a.shard.split("/"))
    out = HERE / "phase20c" / ("smoke" if a.smoke else ""); out.mkdir(parents=True, exist_ok=True)
    maxnew = 8 if a.smoke else 64; cases = dev_cases(a.smoke); cfgs = C1 if a.phase == "c1" else C2
    tau = json.load(open(HERE / "step2/tau_table.json"))
    gen_path = out / (f"generations_s{si}.jsonl" if sn > 1 else "generations.jsonl")
    recs = [r for p in sorted(out.glob("generations*.jsonl")) for r in read_jsonl(p)]
    done = {(r["prompt_sha256"], r["alpha_helpfulness"], r["config_id"]) for r in recs}
    todo = [(c, k) for c in cfgs for j, k in enumerate(cases) if j % sn == si and (k["prompt_sha256"], k["alpha_helpfulness"], c["config_id"]) not in done]
    sm = HERE / "phase20c/smoke/timing.json"; st = json.load(open(sm))["sec_per_token"] if sm.is_file() else None
    print(f"phase={a.phase} configs={len(cfgs)} cases={len(cases)} todo={len(todo)}; est hours (1 process, upper bound): " + ("CHƯA ĐO" if st is None else f"{len(todo)*maxnew*st/3600:.2f} (sec/token={st:.4f})"))
    if a.dry_run or not todo: return
    import torch
    torch.manual_seed(20260101); torch.use_deterministic_algorithms(True, warn_only=True)
    from PARM_TARO.recovery.low_vram_suite.common import load_tulu_pblora_4bit, require_free_vram, set_requested_alpha
    from PARM_TARO.adaptive_revisit.epoch2_complete.generation import _generate, _patch_adapter
    from PARM_TARO.adaptive_revisit.epoch2_complete.config import ADAPTER, ADAPTER_SHA256
    from PARM_TARO.adaptive_revisit.epoch2_complete.core import require_sha256
    require_sha256(ADAPTER / "adapter_model.safetensors", ADAPTER_SHA256); require_free_vram(a.min_free_mib); _patch_adapter()
    model, base, tok = load_tulu_pblora_4bit(); w = JsonlAppender(gen_path); t0 = time.time(); ntok = 0; tsec = 0.0
    try:
        for i, (c, k) in enumerate(todo, 1):
            set_requested_alpha(model, k["requested_alpha"]); ids = tok(k["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
            gate = Gate(c, tau, k); t1 = time.perf_counter(); gen = _generate(model, base, ids, maxnew, tok.eos_token_id, gate); torch.cuda.synchronize(); dt = time.perf_counter() - t1
            text = tok.decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False); n = len(gen); ntok += n; tsec += dt; g = gate.log["g"]; wv = gate.log["w"]
            w.write({"config_id": c["config_id"], "kind": c["kind"], "r_nominal": c["r"], "seed": c["seed"], "case_id": k["case_id"], "prompt_sha256": k["prompt_sha256"], "alpha_helpfulness": k["alpha_helpfulness"], "fold": k["fold"],
                     "generated_token_ids": gen, "n_tokens": n, "response": text, "response_key": hashlib.sha256((k["prompt"] + "\0" + text).encode()).hexdigest(),
                     "gate_open_steps": int(sum(g)), "gate_rate_measured": sum(g) / max(1, n), "guided_steps": int(sum(1 for x in wv if x > 0)), "guided_rate_measured": sum(1 for x in wv if x > 0) / max(1, n),
                     "H": gate.log["H"], "H10": gate.log["H10"], "g": g, "seconds": dt, "max_new_tokens": maxnew})
            if i % 20 == 0 or i == len(todo): print(f"[{i}/{len(todo)}] {c['config_id']} {k['case_id']} {tsec/max(1,ntok):.4f}s/tok elapsed={(time.time()-t0)/60:.1f}min", flush=True)
    finally:
        atomic_json(out / f"memory_{a.phase}_s{si}.json", {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}); w.close()
    if ntok: atomic_json(out / (f"timing_s{si}.json" if sn > 1 else "timing.json"), {"sec_per_token": tsec / ntok, "tokens": ntok, "cases": len(todo)})

if __name__ == "__main__":
    main()
