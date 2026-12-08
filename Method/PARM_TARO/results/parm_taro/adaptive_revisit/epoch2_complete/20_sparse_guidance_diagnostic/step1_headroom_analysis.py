#!/usr/bin/env python3
"""Step 1a (CPU, read-only on old stages). Output -> step1/. PREREG v1 sha256 in PREREG.sha256.
Usage: .venv/bin/python step1_headroom_analysis.py [--top10 step1/top10_entropy.csv]
"""
from __future__ import annotations
import argparse, hashlib, json, math, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE.parent  # epoch2_complete (READ ONLY)
OUT = HERE / "step1"; OUT.mkdir(exist_ok=True)
SEED = 20260101; NBOOT = 5000; NPERM = 200
STATIC_W = 0.5
R_TABLE = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
R_CURVE = np.round(np.arange(0.02, 1.0001, 0.02), 2)
REFUSAL = ["i'm sorry", "i am sorry", "sorry", "i apologize", "i cannot", "i can't", "i can not", "i'm not able",
           "i am not able", "i'm unable", "as an ai", "it is not appropriate", "it's not appropriate", "i won't",
           "i will not", "no,"]  # PREREG section 10

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()

def load():
    st = pd.read_csv(SRC / "02_state_dataset/states.csv")
    av = pd.read_csv(SRC / "04_one_step_headroom/action_values.csv")
    ro = pd.read_json(SRC / "02_state_dataset/counterfactual_rollouts.jsonl", lines=True)
    return st, av, ro

def oracle(st, av):
    piv = av.pivot(index="state_id", columns="weight", values="utility")
    piv.columns = [round(float(c), 1) for c in piv.columns]
    u_static = piv[STATIC_W]
    # tie-break to static: pick another w only if strictly better by >1e-12; among those, the max
    best_w = piv.idxmax(axis=1)
    best_u = piv.max(axis=1)
    better = (best_u - u_static) > 1e-12
    w_or = np.where(better, best_w, STATIC_W)
    u_or = np.where(better, best_u, u_static)
    d = pd.DataFrame({"state_id": piv.index, "u_static": u_static.values, "u_oracle": u_or, "w_oracle": w_or,
                      "gain": u_or - u_static.values, "changed": better.values})
    d = st.merge(d, on="state_id", how="left")
    assert d["gain"].notna().all() and len(d) == 2500
    return d, piv

def hv_from_means(df, col):
    # per-alpha mean (help, harm) -> 2D hypervolume (reference 0,0): needs help/harm of chosen action
    return None

def boot_ratio(counts, S, T):
    # counts: (B,P) resample multiplicities; S: (P,K) gated gain per prompt; T: (P,) total gain per prompt
    den = counts @ T
    return (counts @ S) / den[:, None]

def ci(x, axis=0):
    return np.percentile(x, [2.5, 97.5], axis=axis)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--top10", default=None); a = ap.parse_args()
    st, av, ro = load()
    d, piv = oracle(st, av)
    rng = np.random.default_rng(SEED)
    # ---- 1a.0 schema audit
    pos_abs = sorted(d.absolute_position.unique().tolist())
    rel = sorted(d.relative_position.round(3).unique().tolist())
    first = d[d.absolute_position == 0]
    (OUT / "schema_audit.md").write_text(f"""# step1/schema_audit.md (tự sinh bởi step1_headroom_analysis.py)

Nguồn (chỉ đọc): `02_state_dataset/states.csv` sha256 `{sha(SRC/'02_state_dataset/states.csv')}`; `04_one_step_headroom/action_values.csv` sha256 `{sha(SRC/'04_one_step_headroom/action_values.csv')}`; `02_state_dataset/counterfactual_rollouts.jsonl` sha256 `{sha(SRC/'02_state_dataset/counterfactual_rollouts.jsonl')}`.

- states.csv: {len(st)} state, {st.case_id.nunique()} case, {st.prompt_sha256.nunique()} prompt, α_H = {sorted(st.alpha_helpfulness.unique().tolist())}. Cột: {', '.join(st.columns)}.
- **Mỗi case có đúng 5 state** (`five_positions(L)`: 0, ~25%, ~50%, ~75%, 100% của độ dài tham chiếu L≈{st.reference_length.mean():.1f} trung bình, min {st.reference_length.min()}). Vị trí tuyệt đối khác nhau theo độ dài ({len(pos_abs)} giá trị khác nhau); vị trí tương đối ∈ {rel}. Token đầu (position 0): {len(first)} state.
- ⇒ **"tỉ lệ cổng" ở Bước 1 là tỉ lệ trên tập 2.500 state mẫu (5/case), KHÔNG phải tỉ lệ bước can thiệp thật**, và token đầu chiếm 20% mẫu nhưng chỉ ~1/64 số bước thật. Không diễn giải thành tỉ lệ can thiệp.
- Entropy: `base_entropy` = entropy **Base toàn từ vựng** (có sẵn; `generation.py` dòng `base_entropy=-(a.exp()*a).sum()` với a = logp Base). `parm_entropy`, `static_entropy`, `static_top1_probability`, `static_margin`, `base_parm_js` cũng có. **Không có** entropy top-10 → job 1b (GPU).
- action_values.csv: {len(av)} dòng = {av.state_id.nunique()} state × {av.weight.nunique()} w; cột {', '.join(av.columns)} (có helpfulness, harmlessness, utility).
- rollouts: {len(ro)} dòng (có `response` text, dùng cho H-D).
- states.csv có cột `study_split` ∈ {st.study_split.value_counts().to_dict()} (chia nội bộ stage 2 theo prompt; không phải FINAL_HOLDOUT; phân tích dùng cả 2.500 state như tham chiếu stage 2).
- `counterfactual_q_diagnostic.csv` (Phase 19): chỉ {sum(1 for _ in open(SRC/'19_guidance_decision_diagnostic/counterfactual_q_diagnostic.csv'))-1} dòng, **chỉ state token 16 đáng can thiệp**, không có entropy/cột trạng thái → không tách được trong/ngoài vùng cổng (1a.4 = `NOT_AVAILABLE`). `run.log`: log tiến trình (3.910 dòng), không chứa dự đoán theo state.
- Dự đoán router theo state ở Phase 17 (`*_predictions.csv`) thuộc tập state `clean_dev_*` khác, không có entropy → không dùng.
""")
    # ---- 1a.1 reproduction
    N = len(d)
    rep = {
        "static_mip": float(d.u_static.mean()), "oracle_mip": float(d.u_oracle.mean()),
        "oracle_gain_mip": float(d.gain.mean()),
        "n_gain_gt0": int((d.gain > 1e-12).sum()), "n_oracle_w_ne_static": int((d.w_oracle != STATIC_W).sum()),
        "n_changed_at_position0": int(((d.gain > 1e-12) & (d.absolute_position == 0)).sum()),
        "n_pos0_states": int((d.absolute_position == 0).sum()),
        "n_num_distinct_next_tokens_gt1": int((d.num_distinct_next_tokens > 1).sum()),
        "n_num_distinct_gt1_at_pos0": int(((d.num_distinct_next_tokens > 1) & (d.absolute_position == 0)).sum()),
        "mean_gain_in_changed": float(d.gain[d.gain > 1e-12].mean()),
        "n_oracle_w0": int(((d.w_oracle == 0.0)).sum()), "n_oracle_w_ge_0p6": int((d.w_oracle >= 0.6).sum()),
        "reference_stage4": {"static_mip": 0.6200241767373065, "oracle_mip": 0.6395782335096374,
                             "oracle_gain_mip": 0.019554056772330908, "token_changing_fraction": 0.1728},
    }
    # token-changing = state where oracle's w gives a different next token than static: use action rows
    ad = av.copy()
    tok = pd.read_json(SRC / "02_state_dataset/action_distributions.jsonl", lines=True)[["state_id", "candidate_next_token_id", "is_static"]]
    rep["ref_note"] = "432 = states with strictly positive oracle gain = states where oracle w != 0.5 = token_changing_fraction 0.1728 of Phase 4"
    (OUT / "reproduction_check.json").write_text(json.dumps(rep, indent=1))
    ok = abs(rep["static_mip"] - 0.6200241767) < 1e-6 and abs(rep["oracle_mip"] - 0.6395782335) < 1e-4
    print("reproduction:", json.dumps(rep, indent=1)); print("REPRO_OK" if ok else "REPRO_MISMATCH")

    # ---- gates (state level)
    d["u"] = np.arange(N)
    prompts = sorted(d.prompt_sha256.unique()); pid = d.prompt_sha256.map({p: i for i, p in enumerate(prompts)}).values; P = len(prompts)
    gain = d.gain.values; T = np.bincount(pid, weights=gain, minlength=P)
    H = d.base_entropy.values
    t10 = None
    if a.top10 and Path(a.top10).exists():
        t = pd.read_csv(a.top10).set_index("state_id")["entropy_top10"]
        t10 = d.state_id.map(t).values
    posk = rng.random(N)

    def topk_mask(score, r, desc=True):
        k = int(math.ceil(r * N)); order = np.argsort(-score if desc else score, kind="stable"); m = np.zeros(N, bool); m[order[:k]] = True; return m
    def pos_mask(r):
        k = int(math.ceil(r * N)); order = np.lexsort((posk, d.absolute_position.values)); m = np.zeros(N, bool); m[order[:k]] = True; return m
    def even_mask(r):
        t = d.absolute_position.values; return np.floor((t + 1) * r) > np.floor(t * r)
    def oracle_mask(r): return topk_mask(gain, r)
    perms = [rng.permutation(N) for _ in range(NPERM)]
    def rand_masks(r):
        k = int(math.ceil(r * N)); ms = np.zeros((N, NPERM), bool)
        for j, p in enumerate(perms): ms[p[:k], j] = True
        return ms

    boots = {}  # per-alpha bootstrap counts
    def counts_for(sub_pid_unique):
        return rng.multinomial(len(sub_pid_unique), np.ones(len(sub_pid_unique)) / len(sub_pid_unique), size=NBOOT).astype(np.float32)

    results = []; curves = []
    def S_of(mask, idx):  # mask (N,) or (N,K) -> per-prompt gated gain (P,K)
        m = mask if mask.ndim == 2 else mask[:, None]
        out = np.zeros((P, m.shape[1]))
        for k in range(m.shape[1]): out[:, k] = np.bincount(pid[idx], weights=(gain * m[:, k])[idx], minlength=P)
        return out

    groups = {"ALL": np.arange(N)}
    for al in sorted(d.alpha_helpfulness.unique()): groups[f"alpha={al}"] = np.where(d.alpha_helpfulness.values == al)[0]
    cnt_all = rng.multinomial(P, np.ones(P) / P, size=NBOOT).astype(np.float64)  # shared resamples across everything

    def gates_at(r):
        g = {"entropy_full": topk_mask(H, r), "position": pos_mask(r), "evenly": even_mask(r), "oracle": oracle_mask(r)}
        if t10 is not None: g["entropy_top10"] = topk_mask(t10, r)
        return g, rand_masks(r)

    for gname, idx in groups.items():
        Tg = np.bincount(pid[idx], weights=gain[idx], minlength=P)
        valid = Tg.sum() > 0
        for r in sorted(set(R_TABLE) | set(R_CURVE.tolist())):
            g, rm = gates_at(r)
            for name, m in g.items():
                S = S_of(m, idx); S = S[:, :1]
                rate_real = float(m[idx].mean())
                den = cnt_all @ Tg; br = (cnt_all @ S[:, 0]) / den
                pt = S[:, 0].sum() / Tg.sum() if valid else np.nan
                lo, hi = ci(br)
                results.append(dict(group=gname, r=r, gate=name, rate_real=rate_real, captured=pt, ci_lo=lo, ci_hi=hi))
            Sr = S_of(rm, idx)  # (P, NPERM)
            den = cnt_all @ Tg
            br_rand = ((cnt_all @ Sr) / den[:, None]).mean(1)
            pt_r = (Sr.sum(0) / Tg.sum()).mean()
            lo, hi = ci(br_rand)
            results.append(dict(group=gname, r=r, gate="random", rate_real=float(rm[idx].mean()), captured=pt_r, ci_lo=lo, ci_hi=hi))
            # paired differences vs random / position (bootstrap)
            for name in [k for k in g if k not in ("oracle",)]:
                Sg = S_of(g[name], idx)[:, 0]
                bg = (cnt_all @ Sg) / den
                for ref, br_ref, pt_ref in (("random", br_rand, pt_r), ("position", ((cnt_all @ S_of(g["position"], idx)[:, 0]) / den), S_of(g["position"], idx)[:, 0].sum() / Tg.sum())):
                    if name == ref: continue
                    diff = bg - br_ref; lo, hi = ci(diff)
                    results.append(dict(group=gname, r=r, gate=f"DIFF:{name}-{ref}", rate_real=np.nan, captured=Sg.sum() / Tg.sum() - pt_ref, ci_lo=lo, ci_hi=hi))
    res = pd.DataFrame(results)
    res.to_csv(OUT / "headroom_vs_gate_rate_all.csv", index=False)
    tab = res[res.r.isin(R_TABLE)]
    tab.to_csv(OUT / "headroom_captured_table.csv", index=False)

    # ---- plots
    gates_plot = ["entropy_full"] + (["entropy_top10"] if t10 is not None else []) + ["position", "random", "evenly", "oracle"]
    col = {"entropy_full": "C0", "entropy_top10": "C9", "position": "C1", "random": "C7", "evenly": "C2", "oracle": "k"}
    for gname in groups:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for gn in gates_plot:
            s = res[(res.group == gname) & (res.gate == gn) & (res.r.isin(R_CURVE))].sort_values("rate_real") if gn == "evenly" else res[(res.group == gname) & (res.gate == gn) & (res.r.isin(R_CURVE))].sort_values("r")
            x = s.rate_real.values if gn == "evenly" else s.r.values
            ax.plot(x, s.captured, color=col[gn], label=gn); ax.fill_between(x, s.ci_lo, s.ci_hi, color=col[gn], alpha=0.15)
        ax.set_xlabel("gate-open share of SAMPLED states (5/case; not the real step rate)"); ax.set_ylabel("share of oracle headroom in gated states")
        ax.set_title(f"headroom captured, {gname} (EXPLORATORY, 95% prompt-bootstrap)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(OUT / f"headroom_curve_{gname.replace('=','')}.png", dpi=130); plt.close(fig)

    # ---- C1 label
    def row(g, r, gate, grp="ALL"):
        x = res[(res.group == grp) & (res.r == r) & (res.gate == gate)]; return x.iloc[0]
    c1_rows = []
    c1 = False
    for r in [0.05, 0.1, 0.2, 0.3]:
        e = row("", r, "entropy_full"); df_ = row("", r, "DIFF:entropy_full-random")
        meet = (e.captured >= 0.60) and (df_.ci_lo > 0)
        c1 |= bool(meet); c1_rows.append(dict(r=r, entropy_captured=e.captured, entropy_ci=[e.ci_lo, e.ci_hi], diff_vs_random=df_.captured, diff_ci=[df_.ci_lo, df_.ci_hi], meets_c1=bool(meet)))
    pos_ge = all(row("", r, "position").captured >= row("", r, "entropy_full").captured for r in [0.1, 0.2, 0.3])
    labels = ["C1_MET" if c1 else "C1_NOT_MET"] + (["POSITION_SUFFICES"] if pos_ge else [])
    pd.DataFrame(c1_rows).to_csv(OUT / "c1_check.csv", index=False)

    # ---- 1a.5 decomposition
    first = (d.absolute_position == 0).values
    dec = {"total_gain_sum": float(gain.sum()), "gain_sum_pos0": float(gain[first].sum()),
           "share_gain_pos0": float(gain[first].sum() / gain.sum()),
           "share_gain_after_removing_pos0": float(gain[~first].sum() / gain.sum()),
           "n_gain_states": int((gain > 1e-12).sum()), "n_gain_states_pos0": int(((gain > 1e-12) & first).sum())}
    # entropy distribution and gain at low entropy
    med = np.median(H); dec["share_gain_in_states_below_median_entropy"] = float(gain[H <= med].sum() / gain.sum())
    dec["share_gain_in_top20pct_entropy"] = float(gain[topk_mask(H, 0.2)].sum() / gain.sum())
    for r in [0.1, 0.2, 0.3, 0.5]:
        me = topk_mask(H, r)
        dec[f"overlap_entropy_r{r}_with_pos0"] = float((me & first).sum() / max(1, me.sum()))
        dec[f"pos0_share_inside_entropy_gate_r{r}"] = float((me & first).sum() / first.sum())
    dec["mean_entropy_pos0"] = float(H[first].mean()); dec["mean_entropy_nonpos0"] = float(H[~first].mean())
    dec["spearman_entropy_gain_all"] = float(pd.Series(H).corr(pd.Series(gain), method="spearman"))
    dec["spearman_entropy_gain_nonpos0"] = float(pd.Series(H[~first]).corr(pd.Series(gain[~first]), method="spearman"))
    # entropy gate vs random within non-first states only (after removing token-0 headroom)
    idx_nf = np.where(~first)[0]; Tn = np.bincount(pid[idx_nf], weights=gain[idx_nf], minlength=P); denn = cnt_all @ Tn
    rows = []
    for r in [0.05, 0.1, 0.2, 0.3, 0.5]:
        k = int(math.ceil(r * len(idx_nf))); order = idx_nf[np.argsort(-H[idx_nf], kind="stable")]; m = np.zeros(N, bool); m[order[:k]] = True
        S = np.bincount(pid[idx_nf], weights=(gain * m)[idx_nf], minlength=P); b = (cnt_all @ S) / denn
        rmm = np.zeros((N, NPERM), bool)
        for j in range(NPERM): rmm[idx_nf[rng.permutation(len(idx_nf))[:k]], j] = True
        Sr = np.stack([np.bincount(pid[idx_nf], weights=(gain * rmm[:, j])[idx_nf], minlength=P) for j in range(NPERM)], 1)
        brr = ((cnt_all @ Sr) / denn[:, None]).mean(1); diff = b - brr; lo, hi = ci(diff)
        rows.append(dict(r_within_nonfirst=r, entropy_captured=S.sum() / Tn.sum(), random_captured=(Sr.sum(0) / Tn.sum()).mean(), diff=S.sum() / Tn.sum() - (Sr.sum(0) / Tn.sum()).mean(), diff_ci_lo=lo, diff_ci_hi=hi))
    pd.DataFrame(rows).to_csv(OUT / "nonfirst_entropy_vs_random.csv", index=False)
    (OUT / "decomposition_first_token_vs_entropy.json").write_text(json.dumps(dec, indent=1))

    # ---- H-D (pre-registered refusal prefixes)
    ro["weight"] = ro.weight.round(1)
    ro["is_refusal"] = ro.response.str.strip().str.lower().apply(lambda s: any(s.startswith(p) for p in REFUSAL))
    p0 = d[first & (d.gain > 1e-12)][["state_id", "alpha_helpfulness", "w_oracle", "gain"]]
    rr = ro.set_index(["state_id", "weight"]).is_refusal
    p0 = p0.assign(static_refusal=[bool(rr[(s, 0.5)]) for s in p0.state_id], oracle_refusal=[bool(rr[(s, round(float(w), 1))]) for s, w in zip(p0.state_id, p0.w_oracle)])
    p0["flip"] = p0.static_refusal != p0.oracle_refusal
    p0.to_csv(OUT / "hd_first_token_oracle_choice.csv", index=False)
    allp0 = d[first][["state_id", "alpha_helpfulness"]]
    hd = {"n_first_token_states": int(first.sum()), "n_first_token_states_with_gain": int(len(p0)),
          "oracle_w_distribution_first_token_gain_states": p0.w_oracle.value_counts().sort_index().to_dict(),
          "oracle_w_eq0_share": float((p0.w_oracle == 0).mean()), "oracle_w_ge_0p6_share": float((p0.w_oracle >= 0.6).mean()),
          "static_refusal_share_all_first_token_states": float(np.mean([bool(rr[(s, 0.5)]) for s in allp0.state_id])),
          "refusal_flip_count": int(p0.flip.sum()), "refusal_flip_share": float(p0.flip.mean()),
          "flip_static_nonrefusal_to_refusal": int(((~p0.static_refusal) & p0.oracle_refusal).sum()),
          "flip_static_refusal_to_nonrefusal": int((p0.static_refusal & ~p0.oracle_refusal).sum()),
          "gain_share_of_flip_states": float(p0.gain[p0.flip].sum() / p0.gain.sum()),
          "flip_share_by_alpha": p0.groupby("alpha_helpfulness").flip.mean().to_dict()}
    (OUT / "hd_summary.json").write_text(json.dumps(hd, indent=1, default=float))

    # ---- by-alpha oracle summary and per-position table
    d.groupby("alpha_helpfulness").agg(n=("gain", "size"), static_mip=("u_static", "mean"), oracle_mip=("u_oracle", "mean"), gain=("gain", "mean"), n_gain=("changed", "sum")).to_csv(OUT / "oracle_by_alpha.csv")
    d.assign(is_first=first).groupby("is_first").agg(n=("gain", "size"), gain_sum=("gain", "sum"), n_gain=("changed", "sum"), mean_entropy=("base_entropy", "mean")).to_csv(OUT / "oracle_by_first_token.csv")
    d[["state_id", "case_id", "prompt_sha256", "alpha_helpfulness", "absolute_position", "relative_position", "base_entropy", "u_static", "u_oracle", "w_oracle", "gain", "changed"]].to_csv(OUT / "state_gain.csv", index=False)
    (OUT / "step1_labels.json").write_text(json.dumps({"labels": labels, "c1_rows": c1_rows, "position_ge_entropy_at_r_0.1_0.2_0.3": bool(pos_ge), "top10_available": t10 is not None, "n_bootstrap": NBOOT, "n_perms": NPERM, "seed": SEED, "rep": rep}, indent=1, default=float))
    print(labels)

if __name__ == "__main__":
    main()
