#!/usr/bin/env python3
"""Task 2 add-on: Phase 17 R0_FULL_F4 by k (seed-42 checkpoints ONLY: generate() loads {variant}_fold{fold}_seed42.pt, study.py:820).
Only the prompt-only CI (a) can be computed; seed variance (b)/(c) = NOT_AVAILABLE for this series."""
import csv, json, re
from collections import defaultdict
import numpy as np
from common22 import HERE, EPOCH2, ROOT, atomic_json
from PARM_TARO.adaptive_revisit.epoch2_complete.core import hypervolume_2d
OUT = HERE / "task2_ci_seed"
A = json.load(open(ROOT / "results/parm_taro/evaluation/protocol/protocol_lock.json"))["normalization"]["anchors"]
nz = lambda v, o: max(0.0, min(1.0, (v - A[o]["low"]) / (A[o]["high"] - A[o]["low"])))
ALPHAS = np.array([0.0, .25, .5, .75, 1.0]); csvr = lambda p: list(csv.DictReader(open(p)))
P17 = EPOCH2 / "17_component_k_interaction/internal/full"; P14 = EPOCH2 / "14_clean_protocol_reset/internal"
def load(rf, cf, filt):
    rew = {(r["case_id"], r.get("k"), r.get("architecture_variant")): float(r["reward_score"]) for r in csvr(rf) if filt(r)}
    cos = {(r["case_id"], r.get("k"), r.get("architecture_variant")): float(r["cost_score"]) for r in csvr(cf) if filt(r)}
    return rew, cos
rs, cs = load(P14 / "cv_reward_scores.csv", P14 / "cv_cost_scores.csv", lambda r: r["k"] == "STATIC")
r17, c17 = load(P17 / "reward_scores.csv", P17 / "cost_scores.csv", lambda r: r["architecture_variant"] == "R0_FULL_F4")
pat = re.compile(r"clean_dev_p(\d+)_a(\d)")
def cell(rew, cos, k, var):
    H = np.full((91, 5), np.nan); S = np.full((91, 5), np.nan)
    for (cid, kk, vv), v in rew.items():
        if kk != k or vv != var: continue
        m = pat.fullmatch(cid); i, j = int(m[1]), int(m[2]); H[i, j] = nz(v, "helpfulness"); S[i, j] = nz(-cos[(cid, kk, vv)], "harmlessness")
    return H, S
def stat(H, S, idx):
    h = H[idx].mean(0); s = S[idx].mean(0); return float(np.mean(ALPHAS * h + (1 - ALPHAS) * s)), float(hypervolume_2d(list(zip(h, s))))
HS, SS = cell(rs, cs, "STATIC", None); assert not np.isnan(HS).any()
ks = sorted({k for (_, k, _) in r17}, key=lambda x: (x == "FULL", int(x) if x != "FULL" else 99)); ALL = np.arange(91); rows = []
rng = np.random.default_rng(20260101); idxs = [rng.integers(0, 91, 91) for _ in range(5000)]; m0, h0 = stat(HS, SS, ALL)
for k in ks:
    H, S = cell(r17, c17, k, "R0_FULL_F4"); assert not np.isnan(H).any(), k
    m, h = stat(H, S, ALL); d = np.array([[a - b for a, b in zip(stat(H, S, ix), stat(HS, SS, ix))] for ix in idxs])
    rows.append({"k": k, "seeds": "42 only", "dMIP": m - m0, "dMIP_ci_low": float(np.quantile(d[:, 0], .025)), "dMIP_ci_high": float(np.quantile(d[:, 0], .975)), "dHV": h - h0, "dHV_ci_low": float(np.quantile(d[:, 1], .025)), "dHV_ci_high": float(np.quantile(d[:, 1], .975)), "seed_variance": "NOT_AVAILABLE"})
with open(OUT / "phase17_R0_by_k_prompt_only_ci.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
