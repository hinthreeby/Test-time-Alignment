#!/usr/bin/env python3
"""Task 2 (CPU): CI that includes training-seed variance, for the numbers actually used (Phase 19 K16/FULL, Phase 18 R0/R2 x k interaction, Phase 17 R0 by k).
(a) prompt-only bootstrap on the seed-averaged statistic (what Phase 18 'MEAN' does); (b) two-tier: resample prompts AND seeds (with replacement); (c) between-seed SD and range.
5000 replicates, seed 20260101. Data are the existing scored generations; nothing is generated or retrained."""
import csv, json, sys
from collections import defaultdict
import numpy as np
from common22 import HERE, EPOCH2, ROOT, read_jsonl, atomic_json
from PARM_TARO.adaptive_revisit.epoch2_complete.core import hypervolume_2d
OUT = HERE / "task2_ci_seed"; OUT.mkdir(exist_ok=True)
A = json.load(open(ROOT / "results/parm_taro/evaluation/protocol/protocol_lock.json"))["normalization"]["anchors"]
def nz(v, o): lo, hi = A[o]["low"], A[o]["high"]; return max(0.0, min(1.0, (v - lo) / (hi - lo)))
ALPHAS = np.array([0.0, 0.25, 0.5, 0.75, 1.0]); REPS = 5000; RNG = np.random.default_rng(20260101)
def csvrows(p): return list(csv.DictReader(open(p)))

# ---------- Phase 18/19 data (exploratory_phase17_reuse) ----------
D18 = EPOCH2 / "18_parm_k_confirmation/exploratory_phase17_reuse/internal"
rew = {r["response_key"]: float(r["reward_score"]) for r in csvrows(D18 / "reward_scores.csv")}; cos = {r["response_key"]: float(r["cost_score"]) for r in csvrows(D18 / "cost_scores.csv")}
rows = read_jsonl(D18 / "generations.jsonl")
prompts = sorted({r["prompt_sha256"] for r in rows if r["k"] == "STATIC"}); pidx = {p: i for i, p in enumerate(prompts)}; aidx = {float(a): i for i, a in enumerate(ALPHAS)}
cells = defaultdict(lambda: {"h": np.full((len(prompts), 5), np.nan), "s": np.full((len(prompts), 5), np.nan)})
for r in rows:
    key = (r["architecture"], r["k"], str(r["seed"])); c = cells[key]; i, j = pidx[r["prompt_sha256"]], aidx[float(r["alpha_helpfulness"])]
    c["h"][i, j] = nz(rew[r["response_key"]], "helpfulness"); c["s"][i, j] = nz(-cos[r["response_key"]], "harmlessness")
for k, c in cells.items(): assert not np.isnan(c["h"]).any(), k
print("prompts", len(prompts), "cells", len(cells))
def stat(cell, idx):
    h = cell["h"][idx].mean(0); s = cell["s"][idx].mean(0)           # per-alpha means (each resampled prompt contributes all 5 alphas)
    mip = float(np.mean(ALPHAS * h + (1 - ALPHAS) * s)); hv = float(hypervolume_2d(list(zip(h, s))))
    return mip, hv
SEEDS = ["42", "43", "44"]; ALL = np.arange(len(prompts))
used19 = {r["prompt_sha256"] for r in read_jsonl(EPOCH2 / "19_guidance_decision_diagnostic/internal/full_decision_states.jsonl")}
POOL19 = np.array(sorted(pidx[p] for p in used19)); print("Phase 19 end-to-end prompt set:", len(POOL19), "of", len(prompts))
STATIC = cells[("STATIC", "STATIC", "STATIC")]
def r0(k, s): return cells[("R0_FULL_F4", k, s)]
def r2(k, s): return cells[("R2_NO_PARM", k, s)]
# quantity definitions: function(idx, seed) -> (mip, hv) scalar pair
def q19(k):
    def f(idx, s):
        m, h = stat(r0(k, s), idx); m0, h0 = stat(STATIC, idx); return m - m0, h - h0
    return f
def q18(effect):
    def f(idx, s):
        v = {}
        for arch, cellf in (("R0", r0), ("R2", r2)):
            for k in ("16", "FULL"): v[(arch, k)] = stat(cellf(k, s), idx)
        out = []
        for m in (0, 1):
            d16 = v[("R0", "16")][m] - v[("R2", "16")][m]; dfull = v[("R0", "FULL")][m] - v[("R2", "FULL")][m]
            out.append({"d16": d16, "dfull": dfull, "interaction": dfull - d16}[effect])
        return tuple(out)
    return f
QUANT = {"P19_R0_K16_vs_STATIC": q19("16"), "P19_R0_FULL_vs_STATIC": q19("FULL"), "P19alt91_R0_K16_vs_STATIC": q19("16"), "P19alt91_R0_FULL_vs_STATIC": q19("FULL"), "P18_R0minusR2_d16": q18("d16"), "P18_R0minusR2_dfull": q18("dfull"), "P18_interaction(FULL-16)": q18("interaction")}
POOL = {k: (POOL19 if k.startswith("P19_") else ALL) for k in QUANT}
res = []
for name, f in QUANT.items():
    pool = POOL[name]; rng = np.random.default_rng(20260101); idxs = [pool[rng.integers(0, len(pool), len(pool))] for _ in range(REPS)]; seed_draws = [rng.integers(0, 3, 3) for _ in range(REPS)]
    obs = np.array([f(pool, s) for s in SEEDS])            # (3 seeds, 2 metrics)
    boot = np.empty((REPS, 3, 2))
    for b in range(REPS):
        for si, s in enumerate(SEEDS): boot[b, si] = f(idxs[b], s)
    for mi, mname in enumerate(("MIP", "HV")):
        pa = boot[:, :, mi].mean(1)                                              # (a) prompt-only, seed-averaged
        pb = np.array([boot[b, seed_draws[b], mi].mean() for b in range(REPS)])  # (b) prompts + seeds
        est = float(obs[:, mi].mean()); lo = lambda x: float(np.quantile(x, .025)); hi = lambda x: float(np.quantile(x, .975))
        per = obs[:, mi]
        res.append({"quantity": name, "n_prompts": len(pool), "metric": mname, "mean_over_seeds": est, "a_ci_low": lo(pa), "a_ci_high": hi(pa), "a_width": hi(pa) - lo(pa), "b_ci_low": lo(pb), "b_ci_high": hi(pb), "b_width": hi(pb) - lo(pb),
                    "width_ratio_b_over_a": (hi(pb) - lo(pb)) / (hi(pa) - lo(pa)), "seed42": float(per[0]), "seed43": float(per[1]), "seed44": float(per[2]), "seed_SD": float(per.std(ddof=1)), "seed_min": float(per.min()), "seed_max": float(per.max()),
                    "a_excludes_0": not (lo(pa) <= 0 <= hi(pa)), "b_excludes_0": not (lo(pb) <= 0 <= hi(pb)), "sign_consistent_3_seeds": bool((per > 0).all() or (per < 0).all()),
                    "frac_prompt_only_single_seed_ci_excludes_0": float(np.mean([not (np.quantile(boot[:, si, mi], .025) <= 0 <= np.quantile(boot[:, si, mi], .975)) for si in range(3)]))})
with open(OUT / "ci_seed_variance.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
for r in res: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("quantity", "n_prompts", "metric", "mean_over_seeds", "a_ci_low", "a_ci_high", "b_ci_low", "b_ci_high", "width_ratio_b_over_a", "seed_SD", "seed_min", "seed_max", "sign_consistent_3_seeds")})
# ---------- reproduction checks against the files the reports cite ----------
ref19 = {(r["seed"], r["method"]): r for r in csvrows(EPOCH2 / "19_guidance_decision_diagnostic/end_to_end_metrics.csv")}
chk = []
for s in SEEDS:
    for k, meth in (("16", "F4_K16"), ("FULL", "F4_FULL")):
        m, h = QUANT[f"P19_R0_{'K16' if k=='16' else 'FULL'}_vs_STATIC"](POOL19, s)
        chk.append({"seed": s, "method": meth, "dMIP_mine": m, "dMIP_phase19": float(ref19[(s, meth)]["delta_mip_vs_static"]), "dHV_mine": h, "dHV_phase19": float(ref19[(s, meth)]["delta_hv_vs_static"])})
ref18 = {(r["seed"], r["metric"]): r for r in csvrows(EPOCH2 / "18_parm_k_confirmation/exploratory_phase17_reuse/component_k_interaction.csv")}
for s in SEEDS:
    m, h = QUANT["P18_interaction(FULL-16)"](ALL, s); chk.append({"seed": s, "method": "P18_interaction", "dMIP_mine": m, "dMIP_phase19": float(ref18[(s, "MIP")]["interaction"]), "dHV_mine": h, "dHV_phase19": float(ref18[(s, "HV")]["interaction"])})
mx = max(max(abs(c["dMIP_mine"] - c["dMIP_phase19"]), abs(c["dHV_mine"] - c["dHV_phase19"])) for c in chk)
atomic_json(OUT / "reproduction_check.json", {"max_abs_diff": mx, "rows": chk}); print("reproduction max abs diff vs Phase18/19 files:", mx)
ci18 = [r for r in csvrows(EPOCH2 / "18_parm_k_confirmation/exploratory_phase17_reuse/paired_bootstrap_ci.csv") if r["seed_scope"] == "MEAN"]
atomic_json(OUT / "phase18_published_MEAN_ci.json", ci18)
