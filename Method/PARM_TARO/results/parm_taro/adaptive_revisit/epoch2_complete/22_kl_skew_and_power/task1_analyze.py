#!/usr/bin/env python3
"""Task 1 analysis (CPU). Reads task1_kl_skew/states_*.jsonl, applies the FROZEN thresholds (THRESHOLDS.md)."""
import csv, json, sys, hashlib
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
from common22 import HERE, EPOCH2, ROOT, read_jsonl, atomic_json
OUT = HERE / "task1_kl_skew"; W = np.round(np.arange(11) / 10, 1)
assert hashlib.sha256((HERE / "THRESHOLDS.md").read_bytes()).hexdigest() == open(HERE / "THRESHOLDS.sha256").read().split()[0], "THRESHOLDS.md changed after freezing"
P = [r for r in read_jsonl(OUT / "states_p19.jsonl")]; Q = read_jsonl(OUT / "states_p18pos.jsonl")
print("p19 states", len(P), "p18pos states", len(Q))
def groups(tokens):
    g = defaultdict(list)
    for i, t in enumerate(tokens): g[int(t)].append(i)
    return g
def reps(tokens): return [min(v, key=lambda i: (abs(W[i] - .5), W[i])) for v in groups(tokens).values()]
def cmp(r, v):
    a, b = r[f"{v}_infer"], r[f"{v}_train"]; sa, sb = np.array(a["scores"]), np.array(b["scores"]); R = reps(a["candidate_token_ids"])
    return {"changed": a["chosen_token_id"] != b["chosen_token_id"], "actionable": a["n_groups"] >= 2, "w_infer": a["chosen_weight"], "w_train": b["chosen_weight"], "idx_i": a["chosen_index"], "idx_t": b["chosen_index"],
            "spearman": float(spearmanr(sa[R], sb[R]).statistic) if len(R) > 2 else (1.0 if len(R) == 2 and (sa[R[0]] > sa[R[1]]) == (sb[R[0]] > sb[R[1]]) else (0.0 if len(R) == 2 else np.nan)),
            "mean_abs_dq": float(np.abs(sa[R] - sb[R]).mean()), "order_changed": bool(np.argsort(-sa[R]).tolist() != np.argsort(-sb[R]).tolist()), "nreps": len(R)}
# ---------- parity vs Phase 19 log (frozen criterion) ----------
par = {"n": len(P), "cand_tokens_equal": 0, "apply_index_equal": 0, "chosen_index_equal": 0, "actionable_equal": 0, "dq": []}
for r in P:
    L, I = r["log19"], r["R0_infer"]
    par["cand_tokens_equal"] += I["candidate_token_ids"] == L["candidate_token_ids"]; par["apply_index_equal"] += I["apply_index"] == L["apply_index"]; par["chosen_index_equal"] += I["chosen_index"] == L["chosen_index"]
    par["actionable_equal"] += I["actionable"] == L["actionable"]; par["dq"].append(abs(I["q_keep"] - L["predicted_q_keep"]))
par.update(frac_all_equal=min(par["cand_tokens_equal"], par["apply_index_equal"], par["chosen_index_equal"]) / len(P), dq_median=float(np.median(par["dq"])), dq_max=float(np.max(par["dq"]))); par.pop("dq")
par["other_dims_max_diff"] = max(r["x_diff_other_dims_max"] for r in P); par["rerun_max_abs_x_diff"] = max(r.get("rerun_max_abs_x_diff", 0) for r in P); par["rerun_max_abs_q_diff"] = max(r.get("rerun_max_abs_q_diff", 0) for r in P)
par["PASS"] = bool(par["frac_all_equal"] >= .99 and par["dq_median"] < 1e-4 and par["dq_max"] < 1e-3); atomic_json(OUT / "parity_check.json", par); print("PARITY", par)
# ---------- 1.1 normalizer z-scores ----------
import torch
norm = {}
for var, pat in (("R0", EPOCH2 / "18_parm_k_confirmation/exploratory_phase17_reuse/internal/models/R0_FULL_F4_fold{f}_seed{s}.pt"), ("R6", EPOCH2 / "17_component_k_interaction/internal/full/models/R6_ACTION_ONLY_fold{f}_seed{s}.pt")):
    for f in range(3):
        for s in (42, 43, 44):
            c = torch.load(str(pat).format(f=f, s=s), map_location="cpu", weights_only=True)["config"]; norm[(var, f, s)] = (c["normalizer_mean"][16], c["normalizer_std"][16])
zrows = []
for r in P:
    m, sd = norm[("R0", r["fold"], r["seed"])]; zrows.append((r["x16_infer"], r["x16_train"], (r["x16_infer"] - m) / sd, (r["x16_train"] - m) / sd, m, sd, r["alpha"], r["seed"]))
Z = np.array([z[:6] for z in zrows])
zsum = {"train_mean_of_feature(min..max over ckpts)": [min(v[0] for v in norm.values()), max(v[0] for v in norm.values())], "train_std_of_feature": [min(v[1] for v in norm.values()), max(v[1] for v in norm.values())],
        "serve_feature_infer_form": {"mean": float(Z[:, 0].mean()), "median": float(np.median(Z[:, 0]))}, "serve_feature_train_form": {"mean": float(Z[:, 1].mean()), "median": float(np.median(Z[:, 1]))},
        "ratio_infer_over_train": {"mean_of_ratios": float(np.mean(Z[:, 0] / Z[:, 1])), "median": float(np.median(Z[:, 0] / Z[:, 1])), "ratio_of_means": float(Z[:, 0].mean() / Z[:, 1].mean())},
        "z_infer": {"mean": float(Z[:, 2].mean()), "median": float(np.median(Z[:, 2])), "share_abs_gt_2": float((np.abs(Z[:, 2]) > 2).mean()), "share_gt_1": float((Z[:, 2] > 1).mean())},
        "z_train": {"mean": float(Z[:, 3].mean()), "median": float(np.median(Z[:, 3])), "share_abs_gt_2": float((np.abs(Z[:, 3]) > 2).mean()), "share_gt_1": float((Z[:, 3] > 1).mean())},
        "mean_shift_in_std_units(z_infer - z_train)": float((Z[:, 2] - Z[:, 3]).mean())}
atomic_json(OUT / "normalizer_zscore.json", zsum); print(json.dumps(zsum, indent=1))
# ---------- decision change ----------
def summarize(states, var):
    C = [cmp(r, var) for r in states]; act = [c for c in C if c["actionable"]]
    return C, {"n_states": len(C), "n_actionable": len(act), "changed_all": float(np.mean([c["changed"] for c in C])), "changed_actionable": float(np.mean([c["changed"] for c in act])) if act else float("nan"),
               "order_changed_actionable": float(np.mean([c["order_changed"] for c in act])) if act else float("nan"), "mean_abs_dQ_actionable": float(np.mean([c["mean_abs_dq"] for c in act])) if act else float("nan"),
               "mean_spearman_actionable": float(np.nanmean([c["spearman"] for c in act])) if act else float("nan")}
res = {}
for var in ("R0", "R6"):
    C, s = summarize(P, var); res[var] = s; res[f"_C_{var}"] = C
# bootstrap by prompt for R0 pooled actionable rate
rng = np.random.default_rng(20260101); byp = defaultdict(list)
for r, c in zip(P, res["_C_R0"]): byp[r["prompt_sha256"]].append(c)
ps = sorted(byp); chg = {p: (sum(c["changed"] for c in byp[p] if c["actionable"]), sum(c["actionable"] for c in byp[p]), sum(c["changed"] for c in byp[p]), len(byp[p])) for p in ps}
bs = []; ba = []
for _ in range(5000):
    sm = rng.choice(len(ps), len(ps)); x = np.array([chg[ps[i]] for i in sm]); bs.append(x[:, 0].sum() / max(1, x[:, 1].sum())); ba.append(x[:, 2].sum() / x[:, 3].sum())
res["R0"]["changed_actionable_ci95"] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]; res["R0"]["changed_all_ci95"] = [float(np.quantile(ba, .025)), float(np.quantile(ba, .975))]
r0 = res["R0"]["changed_actionable"]; label = "SKEW_COSMETIC" if r0 < .05 else ("SKEW_MODERATE" if r0 <= .20 else "SKEW_MATERIAL")
res["LABEL"] = label; res["label_basis"] = "R0_FULL_F4, pooled 3 seeds, point estimate of changed_actionable (frozen THRESHOLDS.md)"
ci = res["R0"]["changed_actionable_ci95"]; res["ci_crosses_threshold"] = [t for t in (.05, .20) if ci[0] < t < ci[1]]
# breakdowns (R0)
CR = res["_C_R0"]
def brk(keyf, name):
    d = defaultdict(list)
    for r, c in zip(P, CR): d[keyf(r)].append(c)
    return [{"by": name, "key": k, "n": len(v), "n_actionable": sum(x["actionable"] for x in v), "changed_all": float(np.mean([x["changed"] for x in v])), "changed_actionable": float(np.mean([x["changed"] for x in v if x["actionable"]])) if any(x["actionable"] for x in v) else None} for k, v in sorted(d.items())]
ent = np.array([r["base_entropy"] for r in P]); q1, q2 = np.quantile(ent, [1 / 3, 2 / 3])
rows = brk(lambda r: r["alpha"], "alpha") + brk(lambda r: r["seed"], "seed") + brk(lambda r: r["fold"], "fold") + brk(lambda r: "H<=%.2f" % q1 if r["base_entropy"] <= q1 else ("H<=%.2f" % q2 if r["base_entropy"] <= q2 else "H>%.2f" % q2), "base_entropy_tertile") + brk(lambda r: r["position"], "position(p19)")
if Q:
    CQ = [cmp(r, "R0") for r in Q]; d = defaultdict(list)
    for r, c in zip(Q, CQ): d[r["position"]].append(c)
    rows += [{"by": "position(p18 sample, not in label)", "key": k, "n": len(v), "n_actionable": sum(x["actionable"] for x in v), "changed_all": float(np.mean([x["changed"] for x in v])), "changed_actionable": float(np.mean([x["changed"] for x in v if x["actionable"]])) if any(x["actionable"] for x in v) else None} for k, v in sorted(d.items())]
    res["R0_p18pos"] = summarize(Q, "R0")[1]
with open(OUT / "decision_change_breakdown.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["by", "key", "n", "n_actionable", "changed_all", "changed_actionable"]); w.writeheader(); w.writerows(rows)
# direction + crosstab among actionable R0
act = [c for c in CR if c["actionable"]]; ch = [c for c in act if c["changed"]]
res["direction_R0"] = {"n_changed": len(ch), "mean_w_infer": float(np.mean([c["w_infer"] for c in ch])) if ch else None, "mean_w_train": float(np.mean([c["w_train"] for c in ch])) if ch else None,
                       "train_higher_w": int(sum(c["w_train"] > c["w_infer"] for c in ch)), "train_lower_w": int(sum(c["w_train"] < c["w_infer"] for c in ch)),
                       "infer_chooses_static_group": float(np.mean([c["idx_i"] == 5 for c in ch])) if ch else None, "train_chooses_static_group": float(np.mean([c["idx_t"] == 5 for c in ch])) if ch else None,
                       "train_chooses_w0": float(np.mean([c["w_train"] == 0 for c in ch])) if ch else None, "infer_chooses_w0": float(np.mean([c["w_infer"] == 0 for c in ch])) if ch else None,
                       "static_group_rate_all_actionable_infer": float(np.mean([c["idx_i"] == 5 for c in act])), "static_group_rate_all_actionable_train": float(np.mean([c["idx_t"] == 5 for c in act]))}
X = np.zeros((11, 11), int)
for c in act: X[int(round(c["w_infer"] * 10)), int(round(c["w_train"] * 10))] += 1
with open(OUT / "crosstab_w_infer_by_w_train_actionable.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["w_infer \\ w_train"] + list(W)); [w.writerow([W[i]] + X[i].tolist()) for i in range(11)]
# overlap with Phase 19 sign agreement
sa = {(r["case_id"], int(r["seed"])): r for r in csv.DictReader(open(EPOCH2 / "19_guidance_decision_diagnostic/counterfactual_q_diagnostic.csv"))}
j = []
for r, c in zip(P, CR):
    k = (r["key"].split("|")[1], r["seed"])
    if k in sa and c["actionable"]: j.append((c["changed"], float(sa[k]["sign_agreement_static"]), float(sa[k]["sign_agreement_adaptive"])))
J = np.array(j, float) if j else np.zeros((0, 3))
res["sign_agreement_overlap"] = {"joined_states": len(J), "changed": int(J[:, 0].sum()) if len(J) else 0,
    "sign_agreement_static_changed": float(J[J[:, 0] == 1, 1].mean()) if (J[:, 0] == 1).any() else None, "sign_agreement_static_unchanged": float(J[J[:, 0] == 0, 1].mean()) if (J[:, 0] == 0).any() else None,
    "sign_agreement_adaptive_changed": float(J[J[:, 0] == 1, 2].mean()) if (J[:, 0] == 1).any() else None, "sign_agreement_adaptive_unchanged": float(J[J[:, 0] == 0, 2].mean()) if (J[:, 0] == 0).any() else None,
    "note": "counterfactual_q_diagnostic.csv exists only for actionable states with an APPLY group (Phase 19)"}
out = {k: v for k, v in res.items() if not k.startswith("_C_")}; atomic_json(OUT / "task1_summary.json", out); print(json.dumps(out, indent=1))
