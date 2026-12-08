#!/usr/bin/env python3
"""Pre-registered analysis (PREREG_confirm1.md section 3). Run ONCE after all 15,000 cases are generated and scored."""
import csv, json, hashlib
from math import erf, sqrt
from collections import defaultdict
import numpy as np
from common22 import HERE, ROOT, read_jsonl, atomic_json
from PARM_TARO.adaptive_revisit.epoch2_complete.core import hypervolume_2d
assert hashlib.sha256((HERE / "PREREG_confirm1.md").read_bytes()).hexdigest() == open(HERE / "PREREG_confirm1.sha256").read().split()[0], "PREREG changed after freezing"
ALPHAS = np.array([0.0, .25, .5, .75, 1.0]); CONF = ("static", "base_only", "router_k16")
sample = json.load(open(HERE / "sample_1000.json"))["items"]; pidx = {s["prompt_sha256"]: i for i, s in enumerate(sample)}; N = len(sample)
A = json.load(open(ROOT / "results/parm_taro/evaluation/protocol/protocol_lock.json"))["normalization"]["anchors"]
nz = lambda v, o: max(0.0, min(1.0, (v - A[o]["low"]) / (A[o]["high"] - A[o]["low"])))
rew = {r["response_key"]: float(r["reward_score"]) for r in csv.DictReader(open(HERE / "scores_reward.csv"))}; cos = {r["response_key"]: float(r["cost_score"]) for r in csv.DictReader(open(HERE / "scores_cost.csv"))}
gens = [r for p in sorted(HERE.glob("generations*.jsonl")) for r in read_jsonl(p)]
H = {c: np.full((N, 5), np.nan) for c in CONF}; S = {c: np.full((N, 5), np.nan) for c in CONF}; R = {c: {} for c in CONF}
for g in gens:
    i, j = pidx[g["prompt_sha256"]], ALPHAS.tolist().index(g["alpha"]); H[g["config"]][i, j] = nz(rew[g["response_key"]], "helpfulness"); S[g["config"]][i, j] = nz(-cos[g["response_key"]], "harmlessness"); R[g["config"]][(i, j)] = g
for c in CONF: assert not np.isnan(H[c]).any(), f"incomplete {c}"
def stat(c, idx):
    h = H[c][idx].mean(0); s = S[c][idx].mean(0); return float(np.mean(ALPHAS * h + (1 - ALPHAS) * s)), float(hypervolume_2d(list(zip(h, s)))), float(h.mean()), float(s.mean())
ALL = np.arange(N); obs = {c: stat(c, ALL) for c in CONF}
d = lambda a, b, idx: np.array(stat(a, idx)) - np.array(stat(b, idx))
rng = np.random.default_rng(20260101); B = np.array([d("router_k16", "static", rng.integers(0, N, N)) for _ in range(5000)])
est = d("router_k16", "static", ALL); ci = {k: [float(np.quantile(B[:, m], .025)), float(np.quantile(B[:, m], .975))] for m, k in enumerate(("MIP", "HV", "helpfulness", "harmlessness"))}
label = "CONFIRMED_POSITIVE" if ci["MIP"][0] > 0 else ("CONFIRMED_NEGATIVE" if ci["MIP"][1] < 0 else "INCONCLUSIVE")
# per-prompt paired differences (for SD / power)
u = lambda c: (ALPHAS * H[c] + (1 - ALPHAS) * S[c]).mean(1); dp = u("router_k16") - u("static"); sd = float(dp.std(ddof=1)); se = sd / sqrt(N)
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
power = {f"effect_{e}": float(Phi(e / se - 1.96) + Phi(-e / se - 1.96)) for e in (0.005, 0.0113)}; power.update(prompt_level_SD=sd, SE=se, MDE_80pct_power=float(2.8 * se))
per_alpha = []
for j, al in enumerate(ALPHAS):
    for c in CONF: per_alpha.append({"config": c, "alpha": float(al), "helpfulness": float(H[c][:, j].mean()), "harmlessness": float(S[c][:, j].mean()), "utility": float((al * H[c][:, j] + (1 - al) * S[c][:, j]).mean())})
    per_alpha.append({"config": "router_k16 - static", "alpha": float(al), "utility": float(((al * H["router_k16"][:, j] + (1 - al) * S["router_k16"][:, j]) - (al * H["static"][:, j] + (1 - al) * S["static"][:, j])).mean())})
with open(HERE / "per_alpha.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=["config", "alpha", "helpfulness", "harmlessness", "utility"]); w.writeheader(); w.writerows(per_alpha)
# intervention level
diff_tok = []; resp_div = []; nonstatic = 0; dec = 0; ch = []
for (i, j), g in R["router_k16"].items():
    s = R["static"][(i, j)]["generated_token_ids"]; r = g["generated_token_ids"]; m = min(len(s), len(r)); diff_tok.append((sum(x != y for x, y in zip(s[:m], r[:m])) + abs(len(s) - len(r))) / max(1, max(len(s), len(r)))); resp_div.append(s != r)
    nonstatic += g["nonstatic_group_selections"]; dec += g["executed_router_decisions"]; ch.append(g["actual_token_changes"])
inter = {"mean_share_of_positions_differing_from_static": float(np.mean(diff_tok)), "share_of_responses_differing_from_static": float(np.mean(resp_div)), "router_decisions_total": dec, "share_decisions_nonstatic_group": nonstatic / max(1, dec), "mean_token_changes_per_response": float(np.mean(ch))}
clip = json.load(open(HERE / "clip_final.json"))
res = {"LABEL": label, "decision_quantity": "delta_MIP(router_k16 - static)", "delta_MIP": float(est[0]), "delta_MIP_ci95": ci["MIP"], "delta_HV": float(est[1]), "delta_HV_ci95": ci["HV"], "delta_helpfulness": float(est[2]), "delta_helpfulness_ci95": ci["helpfulness"], "delta_harmlessness": float(est[3]), "delta_harmlessness_ci95": ci["harmlessness"],
       "configs": {c: dict(zip(("MIP", "HV", "helpfulness", "harmlessness"), obs[c])) for c in CONF}, "base_only_minus_static_MIP": obs["base_only"][0] - obs["static"][0], "n_prompts": N, "n_cases_per_config": N * 5, "intervention": inter, "power_post_hoc_for_interpretation_only": power, "clip": clip}
atomic_json(HERE / "RESULT_numbers.json", res); print(json.dumps(res, indent=1))
