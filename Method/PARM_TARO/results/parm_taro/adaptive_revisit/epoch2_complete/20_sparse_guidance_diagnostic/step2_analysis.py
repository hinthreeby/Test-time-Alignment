#!/usr/bin/env python3
"""Step 2 analysis (CPU; run with the conda python). Paired, prompt-bootstrap (5000, seed 20260101). All dev results EXPLORATORY.
Usage: python step2_analysis.py [--dir step2]   (use --dir step2/smoke only to test code)"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common20 import HERE, ROOT, read_jsonl, dev_cases

NBOOT, SEED = 5000, 20260101
CAND_R = [0.05, 0.1, 0.2, 0.3]            # PREREG sec.4/5 candidate set for the cv-selected primary test

def hv2(points):
    pts = sorted({(max(0, x), max(0, y)) for x, y in points})
    nd = [(x, y) for x, y in pts if not any(qx >= x and qy >= y and (qx > x or qy > y) for qx, qy in pts)]
    area, py = 0.0, 0.0
    for x, y in sorted(nd, reverse=True):
        if y > py: area += x * (y - py); py = y
    return area

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="step2"); a = ap.parse_args()
    D = HERE / a.dir; rng = np.random.default_rng(SEED)
    anchors = json.load(open(ROOT / "results/parm_taro/evaluation/protocol/protocol_lock.json"))["normalization"]["anchors"]
    nz = lambda v, o: np.clip((v - anchors[o]["low"]) / (anchors[o]["high"] - anchors[o]["low"]), 0, 1)
    g = pd.DataFrame([r for p in sorted(D.glob("generations*.jsonl")) for r in read_jsonl(p)])
    rw = pd.read_csv(D / "scores_reward.csv").set_index("response_key")["reward_score"]; cs = pd.read_csv(D / "scores_cost.csv").set_index("response_key")["cost_score"]
    g["help"] = nz(g.response_key.map(rw).values, "helpfulness"); g["harm"] = nz(-g.response_key.map(cs).values, "harmlessness")
    g["util"] = g.alpha_helpfulness * g.help + (1 - g.alpha_helpfulness) * g.harm
    g = g.drop_duplicates(["config_id", "case_id"])
    prompts = sorted(g.prompt_sha256.unique()); P = len(prompts); pidx = {p: i for i, p in enumerate(prompts)}
    g["pid"] = g.prompt_sha256.map(pidx)
    alphas = sorted(g.alpha_helpfulness.unique())
    cases = sorted(g.case_id.unique()); cidx = {c: i for i, c in enumerate(cases)}
    cfgs = sorted(g.config_id.unique())
    # case-aligned matrices (config x case)
    def mat(col):
        m = g.pivot(index="config_id", columns="case_id", values=col).reindex(columns=cases); return m
    U, Hh, Hm, RATE, GR = mat("util"), mat("help"), mat("harm"), mat("gate_rate_measured"), mat("guided_rate_measured")
    cp = np.array([pidx[g[g.case_id == c].prompt_sha256.iloc[0]] for c in cases]); ca = np.array([g[g.case_id == c].alpha_helpfulness.iloc[0] for c in cases])
    # token diff vs static
    tok = g.set_index(["config_id", "case_id"]).generated_token_ids
    def ndiff(c, case):
        x, y = tok[("static_parm", case)], tok[(c, case)]; n = max(len(x), len(y)); return sum(1 for i in range(n) if i >= len(x) or i >= len(y) or x[i] != y[i])
    ND = pd.DataFrame({c: [ndiff(c, k) for k in cases] for c in cfgs}, index=cases).T
    cnt = rng.multinomial(P, np.ones(P) / P, size=NBOOT)                   # (B,P) prompt resamples, shared everywhere
    onehot = np.zeros((len(cases), P)); onehot[np.arange(len(cases)), cp] = 1
    w_case = cnt @ onehot.T                                                 # (B, ncase) case multiplicity
    def boot_mean(v): return (w_case @ v) / w_case.sum(1)
    def boot_hv(h, m):
        out = np.empty(NBOOT)
        for b in range(NBOOT):
            pts = []
            for al in alphas:
                s = (ca == al); ww = w_case[b, s]; pts.append((float((ww * h[s]).sum() / ww.sum()), float((ww * m[s]).sum() / ww.sum())))
            out[b] = hv2(pts)
        return out
    hv_pt = lambda h, m: hv2([(h[ca == al].mean(), m[ca == al].mean()) for al in alphas])
    ci = lambda x: tuple(np.percentile(x, [2.5, 97.5]))
    S = "static_parm"; u_s, h_s, m_s = U.loc[S].values, Hh.loc[S].values, Hm.loc[S].values
    # HV bootstrap is expensive: precompute only for configs reported (all) with a reduced inner loop
    rows = []; boots = {}
    for c in cfgs:
        u, h, m = U.loc[c].values, Hh.loc[c].values, Hm.loc[c].values
        d_u = boot_mean(u - u_s); d_h = boot_mean(h - h_s); d_m = boot_mean(m - m_s)
        hvb = boot_hv(h, m) - boot_hv(h_s, m_s) if c != S else np.zeros(NBOOT)
        boots[c] = d_u
        r = g[g.config_id == c]
        rows.append(dict(config=c, kind=r.kind.iloc[0], r_nominal=r.r_nominal.iloc[0], seed=r.seed.iloc[0], n_cases=len(r), mip=u.mean(), hv=hv_pt(h, m), help=h.mean(), harm=m.mean(),
                         d_mip=(u - u_s).mean(), d_mip_lo=ci(d_u)[0], d_mip_hi=ci(d_u)[1], d_hv=hv_pt(h, m) - hv_pt(h_s, m_s), d_hv_lo=ci(hvb)[0], d_hv_hi=ci(hvb)[1],
                         d_help=(h - h_s).mean(), d_help_lo=ci(d_h)[0], d_help_hi=ci(d_h)[1], d_harm=(m - m_s).mean(), d_harm_lo=ci(d_m)[0], d_harm_hi=ci(d_m)[1],
                         gate_rate_measured=RATE.loc[c].mean(), guided_rate_measured=GR.loc[c].mean(), tokens_differ_from_static_mean=ND.loc[c].mean(),
                         seconds_per_case_mean=r.seconds.mean()))
    T = pd.DataFrame(rows); T["EXPLORATORY"] = True
    T.to_csv(D / "table_main.csv", index=False)
    # per alpha
    pa = []
    for c in cfgs:
        for al in alphas:
            s = ca == al; pa.append(dict(config=c, alpha=al, mip=U.loc[c].values[s].mean(), d_mip=(U.loc[c].values[s] - u_s[s]).mean(), help=Hh.loc[c].values[s].mean(), harm=Hm.loc[c].values[s].mean(),
                                         d_help=(Hh.loc[c].values[s] - h_s[s]).mean(), d_harm=(Hm.loc[c].values[s] - m_s[s]).mean()))
    pd.DataFrame(pa).to_csv(D / "table_by_alpha.csv", index=False)
    # same-rate comparisons at matched nominal r (control = mean of random seeds), paired CI
    def util_of(name):
        if name.startswith("rand_r"): ks = [c for c in cfgs if c.startswith(name + "_s")]; return U.loc[ks].values.mean(0) if ks else None
        return U.loc[name].values if name in U.index else None
    comp = []
    for r in sorted({x for x in T.r_nominal.dropna()}):
        ue = util_of(f"ent_r{r}")
        if ue is None: continue
        for ctl in (f"pos_r{r}", f"rand_r{r}", f"even_r{r}", f"anti_r{r}", f"ent10_r{r}"):
            uc = util_of(ctl)
            if uc is None: continue
            d = boot_mean(ue - uc); comp.append(dict(r=r, comparison=f"ent-{ctl.split('_')[0]}", d_mip=(ue - uc).mean(), lo=ci(d)[0], hi=ci(d)[1], ent_gate_rate=RATE.loc[f"ent_r{r}"].mean(),
                                                        control_gate_rate=(RATE.loc[[c for c in cfgs if c.startswith(ctl)]].values.mean() if ctl else np.nan)))
    pd.DataFrame(comp).to_csv(D / "table_entropy_vs_controls.csv", index=False)
    # curve MIP vs measured gate rate
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for kind, col in (("ent", "C0"), ("pos", "C1"), ("rand", "C7"), ("even", "C2"), ("anti", "C3"), ("ent10", "C9")):
        s = T[T.kind == kind]
        if s.empty: continue
        s = s.groupby("r_nominal").agg(x=("gate_rate_measured", "mean"), y=("d_mip", "mean"), lo=("d_mip_lo", "mean"), hi=("d_mip_hi", "mean")).reset_index().sort_values("x")
        ax.errorbar(s.x, s.y, yerr=[s.y - s.lo, s.hi - s.y], marker="o", color=col, label=kind, capsize=2)
    ax.axhline(0, c="k", lw=.5); ax.axhline(-0.01, c="r", lw=.5, ls=":"); ax.set_xlabel("measured gate-open rate (steps)"); ax.set_ylabel("dMIP vs static (paired)")
    ax.set_title("EXPLORATORY dev, 95% prompt-bootstrap"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(D / "curve_dmip_vs_rate.png", dpi=130); plt.close(fig)
    # nested 3-fold CV selection (PREREG sec.5): choose r on 2 folds, apply to held-out fold
    folds = json.load(open(D / "folds.json"))["folds"] if (D / "folds.json").is_file() else {p: i % 3 for i, p in enumerate(prompts)}
    cf = np.array([folds[prompts[i]] for i in cp])
    avail = [r for r in CAND_R if f"ent_r{r}" in U.index]
    sel_rows = []; pooled = {k: np.full(len(cases), np.nan) for k in ("ent", "pos", "rand", "even")}; chosen = {}
    if avail:
        for f in sorted(set(cf)):
            tr, te = cf != f, cf == f
            means = {r: (U.loc[f"ent_r{r}"].values - u_s)[tr].mean() for r in avail}; best = max(means.values())
            rsel = min(r for r, v in means.items() if v >= best - 0.002); chosen[int(f)] = rsel
            sel_rows.append(dict(fold_heldout=int(f), selected_r=rsel, **{f"train_dmip_r{r}": v for r, v in means.items()}, **{f"test_dmip_r{r}": (U.loc[f"ent_r{r}"].values - u_s)[te].mean() for r in avail}))
            for kind in pooled:
                name = f"{kind}_r{rsel}"; uu = util_of(name)
                if uu is not None: pooled[kind][te] = uu[te]
        pd.DataFrame(sel_rows).to_csv(D / "cv_selection.csv", index=False)
    res = {"candidate_r_available": avail, "chosen_r_by_heldout_fold": chosen, "n_configs_run": len(cfgs), "n_configs_prereg": 37}
    labels = []
    if avail and not np.isnan(pooled["ent"]).any():
        d_static = pooled["ent"] - u_s; b = boot_mean(d_static); lo, hi = ci(b)
        res["nested_dmip_vs_static"] = dict(est=float(d_static.mean()), lo=lo, hi=hi)
        ok_ctl = True
        for k in ("pos", "rand", "even"):
            if np.isnan(pooled[k]).any(): res[f"nested_ent_minus_{k}"] = "NOT_RUN"; ok_ctl = ok_ctl if k == "even" else False; continue
            d = pooled["ent"] - pooled[k]; bl, bh = ci(boot_mean(d)); res[f"nested_ent_minus_{k}"] = dict(est=float(d.mean()), lo=bl, hi=bh)
            if k in ("pos", "rand") and not bl > 0: ok_ctl = False
        beats = lo > 0 and ok_ctl
        labels = ["GATE_BEATS_STATIC"] if beats else (["NON_INFERIOR"] if (lo >= -0.010 and ok_ctl) else (["GATE_INFERIOR"] if hi < -0.010 else ["INCONCLUSIVE_CI_WIDE"]))
        res["controls_condition_met"] = bool(ok_ctl)
        res["note_if_non_inferior_to_static_but_not_better_than_controls"] = "label stays INCONCLUSIVE_CI_WIDE per PREREG; see vs-static CI and ent-minus-control CIs"
    else: labels = ["NOT_RUN"]
    res["c2_label"] = labels; res["fixed_r_tests_unadjusted"] = T[T.kind == "ent"][["config", "d_mip", "d_mip_lo", "d_mip_hi", "gate_rate_measured", "tokens_differ_from_static_mean"]].to_dict("records")
    res["gate_inferior_all_2a"] = bool(all(T[(T.config == f"ent_r{r}")].d_mip_hi.iloc[0] < -0.010 for r in (0.1, 0.3, 0.5) if f"ent_r{r}" in set(T.config)) and any(f"ent_r{r}" in set(T.config) for r in (0.1, 0.3, 0.5)))
    res["static_mip_this_run"] = float(u_s.mean()); res["static_hv_this_run"] = float(hv_pt(h_s, m_s)); res["warning"] = "dev EXPLORATORY; static MIP differs across sets (0.588-0.637); latency not reported (shards shared one GPU)"
    (D / "step2_labels.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("candidate_r_available", "chosen_r_by_heldout_fold", "c2_label", "static_mip_this_run", "gate_inferior_all_2a")}, indent=1, default=float))
    print(T[["config", "mip", "d_mip", "d_mip_lo", "d_mip_hi", "gate_rate_measured", "tokens_differ_from_static_mean"]].round(4).to_string())

if __name__ == "__main__":
    main()
