#!/usr/bin/env python3
"""C3 (GPU, forward only): arithmetic check of the fusion equivalence on 50 prefixes of the Phase-19 log. No text generation.
form1 = log_softmax((1-w)*a + w*b)   (core.canonical_fused_logprobs)       form2 = log_softmax(a + (w/(1-w))*b)   [beta = (1-w)/w, i.e. 1/beta = w/(1-w); w=0.5 <-> beta=1]
Reports: argmax agreement, max |dlogp| between normalised distributions, and the identity form1 == log_softmax((1-w)*form2_logits)."""
import argparse, json, time
import numpy as np
from common22 import HERE, EPOCH2, ROOT, read_jsonl, atomic_json, dev_prompts
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--min-free-mib", type=int, default=6000); a = ap.parse_args()
OUT = HERE.parent / "evidence"; n = 4 if a.smoke else 50
rows = read_jsonl(EPOCH2 / "19_guidance_decision_diagnostic/internal/full_decision_states.jsonl"); step = max(1, len(rows) // n); rows = rows[::step][:n]
import torch
from PARM_TARO.adaptive_revisit.epoch2_complete.generation import _patch_adapter
from PARM_TARO.adaptive_revisit.epoch2_complete.config import ADAPTER, ADAPTER_SHA256
from PARM_TARO.adaptive_revisit.epoch2_complete.core import require_sha256, canonical_fused_logprobs
from PARM_TARO.recovery.low_vram_suite.common import load_tulu_pblora_4bit, require_free_vram, set_requested_alpha
require_sha256(ADAPTER / "adapter_model.safetensors", ADAPTER_SHA256); require_free_vram(a.min_free_mib); _patch_adapter()
model, base, tok = load_tulu_pblora_4bit(); prompts = dev_prompts(); W = [round(x / 10, 1) for x in range(1, 10)]; res = []; t0 = time.time()
for r in rows:
    al = float(r["alpha_helpfulness"]); set_requested_alpha(model, [al, 1 - al]); ids = tok(prompts[r["prompt_sha256"]], add_special_tokens=False)["input_ids"] + list(r["prefix_response_token_ids"])
    x = torch.tensor([ids], device="cuda"); m = torch.ones_like(x)
    with torch.inference_mode():
        a_ = torch.log_softmax(base(input_ids=x, attention_mask=m, position_ids=m.cumsum(-1) - 1, use_cache=False).logits[0, -1].float(), -1)
        b_ = torch.log_softmax(model(input_ids=x, attention_mask=m, position_ids=m.cumsum(-1) - 1, use_cache=False).logits[0, -1].float(), -1)
    a_, b_ = a_.cpu(), b_.cpu(); rec = {"key": f"{r['case_id']}|s{r['seed']}"}
    for w in W + [0.5]:
        f1 = canonical_fused_logprobs(a_, b_, w); z2 = a_ + (w / (1 - w)) * b_; f2 = torch.log_softmax(z2, -1); f2_rescaled = torch.log_softmax((1 - w) * z2, -1)
        rec[f"w{w}"] = {"argmax_equal": bool(f1.argmax() == f2.argmax()), "max_abs_dlogp_form1_vs_form2": float((f1 - f2).abs().max()), "max_abs_identity_form1_vs_rescaled_form2": float((f1 - f2_rescaled).abs().max())}
    res.append(rec)
summ = {"n_prefixes": len(res), "seconds": time.time() - t0, "per_w": {}}
for w in W + [0.5]:
    k = f"w{w}"; summ["per_w"][str(w)] = {"argmax_equal_rate": float(np.mean([r[k]["argmax_equal"] for r in res])), "max_abs_dlogp_form1_vs_form2": float(max(r[k]["max_abs_dlogp_form1_vs_form2"] for r in res)), "max_abs_identity_error": float(max(r[k]["max_abs_identity_form1_vs_rescaled_form2"] for r in res))}
atomic_json(OUT / ("C3_fusion_equivalence_smoke.json" if a.smoke else "C3_fusion_equivalence.json"), {"summary": summ, "records": res}); print(json.dumps(summ, indent=1))
