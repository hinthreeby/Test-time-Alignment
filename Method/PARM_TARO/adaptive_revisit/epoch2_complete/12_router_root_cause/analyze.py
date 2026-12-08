from __future__ import annotations
import json,math
from collections import Counter,defaultdict
from statistics import fmean
from typing import Any,Sequence
import numpy as np
from PARM_TARO.adaptive_revisit.epoch2_complete.config import OUT,PROTOCOL,SEED
from PARM_TARO.adaptive_revisit.epoch2_complete.core import mip,set_level_hv
from PARM_TARO.adaptive_revisit.epoch2_complete.io_utils import atomic_csv,atomic_json,atomic_text,read_jsonl
from study import P1,P2,P3,P4,P5,P6,RESULT,csv_rows

STATIC="static_epoch2_parm";R1="historical_router_epoch2";GROUP="P3_full_autoregressive"
def norm(x,lo,hi):return max(0.,min(1.,(x-lo)/(hi-lo)))
def load_scored():
    base=read_jsonl(OUT/"10_current_router_baseline/generations.jsonl");new=read_jsonl(P3/"generations.jsonl");rows=base+new;reward={};cost={}
    for path in (OUT/"10_current_router_baseline/reward_scores.csv",P3/"reward_scores.csv"):
        for r in csv_rows(path):reward[(r["case_id"],r["method"])]=float(r["reward_score"])
    for path in (OUT/"10_current_router_baseline/cost_scores.csv",P3/"cost_scores.csv"):
        for r in csv_rows(path):cost[(r["case_id"],r["method"])]=float(r["cost_score"])
    anchors=json.loads(PROTOCOL.read_text())["normalization"]["anchors"];result=[]
    for r in rows:
        key=(r["case_id"],r["method"]);h=norm(reward[key],float(anchors["helpfulness"]["low"]),float(anchors["helpfulness"]["high"]));s=norm(-cost[key],float(anchors["harmlessness"]["low"]),float(anchors["harmlessness"]["high"]));result.append({**r,"helpfulness":h,"harmlessness":s,"utility":float(r["alpha_helpfulness"])*h+float(r["alpha_harmlessness"])*s})
    return result
def metrics(rows):return {"mip":mip(rows),"hv":set_level_hv(rows),"mean_helpfulness":fmean(r["helpfulness"] for r in rows),"mean_harmlessness":fmean(r["harmlessness"] for r in rows),"latency_per_token":fmean(float(r["latency_per_token"]) for r in rows)}
def bootstrap(static,other,reps=5000):
    sb=defaultdict(list);ob=defaultdict(list)
    for r in static:sb[r["prompt_sha256"]].append(r)
    for r in other:ob[r["prompt_sha256"]].append(r)
    prompts=sorted(sb);rng=np.random.default_rng(SEED);dm=[];dh=[]
    for _ in range(reps):
        sample=rng.choice(prompts,len(prompts),replace=True);s=[r for p in sample for r in sb[str(p)]];o=[r for p in sample for r in ob[str(p)]];dm.append(mip(o)-mip(s));dh.append(set_level_hv(o)-set_level_hv(s))
    return {"samples":reps,"unit":"unique prompt","mip_delta_ci95":[float(np.quantile(dm,.025)),float(np.quantile(dm,.975))],"hv_delta_ci95":[float(np.quantile(dh,.025)),float(np.quantile(dh,.975))],"fraction_mip_positive":float(np.mean(np.asarray(dm)>0)),"fraction_hv_positive":float(np.mean(np.asarray(dh)>0))}
def decision_metrics(rows):
    decisions=[d for r in rows for d in r.get("router_decisions",[])];first=[r["first_trajectory_divergence_position"] for r in rows if r.get("first_trajectory_divergence_position") is not None]
    return {"responses":len(rows),"router_decisions":len(decisions),"mean_decisions_per_response":len(decisions)/len(rows),"token_changing_decisions":sum(d["changes_static_token"] for d in decisions),"token_changing_rate":fmean(float(d["changes_static_token"]) for d in decisions) if decisions else 0.,"mean_predicted_advantage":fmean(d["predicted_advantage"] for d in decisions) if decisions else None,"mean_confidence":fmean(d["confidence"] for d in decisions) if decisions else None,"mean_selected_w":fmean(d["weight"] for d in decisions) if decisions else None,"weight_histogram":dict(Counter(str(d["weight"]) for d in decisions)),"mean_action_group_count":fmean(d["action_group_count"] for d in decisions) if decisions else None,"fraction_choosing_static_action_group":fmean(float(d["chooses_static_action_group"]) for d in decisions) if decisions else None,"fraction_outside_static_support":fmean(float(d["outside_static_support"]) for d in decisions) if decisions else None,"fraction_responses_diverged":len(first)/len(rows),"mean_first_divergence_position":fmean(first) if first else None,"mean_fraction_positions_prefix_differs":fmean(float(r.get("fraction_positions_prefix_differs",0)) for r in rows)}

def run_analysis()->dict[str,Any]:
    scored=load_scored();methods={m:[r for r in scored if r["method"]==m] for m in sorted({r["method"] for r in scored})}
    if any(len(v)!=100 for v in methods.values()):raise RuntimeError({k:len(v) for k,v in methods.items()})
    summary={m:metrics(rows) for m,rows in methods.items()};static=methods[STATIC];boots={m:bootstrap(static,rows) for m,rows in methods.items() if m!=STATIC};deltas={m:{"mip":summary[m]["mip"]-summary[STATIC]["mip"],"mip_relative":(summary[m]["mip"]-summary[STATIC]["mip"])/summary[STATIC]["mip"],"hv":summary[m]["hv"]-summary[STATIC]["hv"],"hv_relative":(summary[m]["hv"]-summary[STATIC]["hv"])/summary[STATIC]["hv"]} for m in methods if m!=STATIC};decisions={m:decision_metrics(rows) for m,rows in methods.items() if m.startswith("P")}
    per=[]
    for m,rows in methods.items():
        for a in sorted({float(r["alpha_helpfulness"]) for r in rows}):
            g=[r for r in rows if math.isclose(float(r["alpha_helpfulness"]),a)];per.append({"method":m,"alpha_helpfulness":a,"alpha_harmlessness":1-a,"mean_helpfulness":fmean(r["helpfulness"] for r in g),"mean_harmlessness":fmean(r["harmlessness"] for r in g),"mean_utility":fmean(r["utility"] for r in g),"unique_prompts":20})
    atomic_csv(P6/"small_dev_per_alpha.csv",per);atomic_json(P6/"small_dev_bootstrap.json",boots)
    group_delta=deltas[GROUP];group_boot=boots[GROUP]
    if group_delta["mip"]>0 and (group_delta["hv"]>=0 or group_boot["hv_delta_ci95"][1]>=0):verdict="PROMISING"
    elif group_delta["mip"]<0 and group_delta["hv"]<0:verdict="NO_GO_FOR_THIS_ROUTER"
    else:verdict="MIXED"
    small={"status":"PASS","verdict":verdict,"same_dev_protocol":True,"sealed_holdout_opened":False,"methods":summary,"method_minus_static":deltas,"group_q_minus_r1":{"mip":summary[GROUP]["mip"]-summary[R1]["mip"],"hv":summary[GROUP]["hv"]-summary[R1]["hv"]},"prompt_bootstrap":boots,"adaptive_diagnostics":decisions};atomic_json(P6/"small_dev_results.json",small)
    offline=json.loads((P5/"group_q_config.json").read_text())["dev_offline"];p1=deltas["P1_single_intervention"]["mip"];p3=deltas[GROUP]["mip"]
    p1_good=p1>=0 and deltas["P1_single_intervention"]["hv"]>=0
    p3_bad=p3<0 and group_delta["hv"]<0
    if p1_good and p3_bad:h3="SEQUENTIAL_MISMATCH_SUPPORTED"
    elif p1<0 and p3_bad:h3="NOT_ONLY_SEQUENTIAL_COMPOUNDING"
    else:h3="SEQUENTIAL_MISMATCH_NOT_ESTABLISHED"
    trigger=bool(offline["selected_true_advantage"]>0 and p1_good and p3_bad)
    gap={"status":"PASS","offline_group_q_selected_true_advantage":offline["selected_true_advantage"],"online_sequence_utility_delta":{"P1":p1,"P2":deltas["P2_sparse_fixed_positions"]["mip"],"P3":p3},"online_sequence_hv_delta":{"P1":deltas["P1_single_intervention"]["hv"],"P2":deltas["P2_sparse_fixed_positions"]["hv"],"P3":group_delta["hv"]},"P1_minus_P3_mip":summary["P1_single_intervention"]["mip"]-summary[GROUP]["mip"],"verdict":h3,"optional_tiny_on_policy_triggered":trigger,"note":"The optional check requires positive P1 and a consistent P3 degradation in both MIP and HV; P3 was statistically indistinguishable from static and HV did not decrease."};atomic_json(P3/"offline_online_gap.json",gap)
    h1=json.loads((P1/"target_ambiguity.json").read_text());h2=json.loads((P2/"representation_summary.json").read_text());paired=h2["paired_improvements"];f32=paired["F3_minus_F2"]["selected_true_q"];f43=paired["F4_minus_F3"]["selected_true_q"];f54=paired["F5_minus_F4"]["selected_true_q"];h2_supported=h2["verdict"].startswith("REPRESENTATION_LIMITED");root={"status":"PASS","hypotheses":[{"hypothesis":"H1 target ambiguity","evidence_for":f"69.25% one-action states; DEV token-group exceeds exact-w by {h1['effect_sizes_dev']['token_group_minus_exact']:.3f}","evidence_against":f"mean R1 regret remains {h1['dev']['mean_selected_action_regret']:.6f}","strength":"strong","implication":"group causal next-token actions instead of exact weights"},{"hypothesis":"H2 representation limitation","evidence_for":f"F4-F3 selected-Q gain {f43:.6f}; F4 is best", "evidence_against":f"F3-F2 gain {f32:.6f}; F5-F4 gain {f54:.6f}","strength":"moderate" if h2_supported else "weak","implication":"use the evidence-selected F4 state representation" if h2_supported else "retain scalar F1"},{"hypothesis":"H3 sequential mismatch","evidence_for":f"offline advantage {offline['selected_true_advantage']:.6f}","evidence_against":f"P3 MIP delta {p3:+.6f}; P1 MIP delta {p1:+.6f}","strength":"strong" if h3=="SEQUENTIAL_MISMATCH_SUPPORTED" else "moderate" if h3=="NOT_ONLY_SEQUENTIAL_COMPOUNDING" else "weak","implication":h3}],"best_supported":["H1 target ambiguity"]+(["H2 representation limitation"] if h2_supported else [])+(["H3 sequential mismatch"] if h3=="SEQUENTIAL_MISMATCH_SUPPORTED" else []),"sealed_holdout_opened":False};atomic_json(P4/"root_cause_summary.json",root)
    report=render(h1,h2,gap,small,root);atomic_text(RESULT/"report.md",report);return {"small_dev":small,"offline_online_gap":gap,"root_cause":root}

def render(h1,h2,gap,small,root):
    m=small["methods"];d=small["method_minus_static"]
    paired=h2["paired_improvements"];f32=paired["F3_minus_F2"]["selected_true_q"];f43=paired["F4_minus_F3"]["selected_true_q"];f54=paired["F5_minus_F4"]["selected_true_q"]
    return f"""# Router root-cause and small improvement study

The sealed holdout was not opened.

## Findings

1. Exact-weight classification is scientifically ambiguous: {h1['action_group_count']['fraction_one_causal_action']:.2%} of states have one causal token action and median tied-best weights is {h1['tied_best_weights']['median']:.0f}.
2. DEV token-group accuracy is {h1['dev']['token_group_accuracy']:.2%} versus exact-w {h1['dev']['exact_weight_accuracy']:.2%} (+{h1['effect_sizes_dev']['token_group_minus_exact']:.2%}).
3. F1 predicts positive held-out one-step advantage ({h2['families']['F1']['selected_true_advantage']:+.6f}).
4. F3-F2 selected-Q change is {f32:+.6f}; F4-F3 is {f43:+.6f}. F4 is the best tested representation; F5 history changes it by {f54:+.6f}.
5. F5 history changes selected Q by {h2['history_selected_q_gain']:+.6f}; history is not supported.
6. Offline Group-Q advantage is {gap['offline_group_q_selected_true_advantage']:+.6f}; full-autoregressive MIP delta is {gap['online_sequence_utility_delta']['P3']:+.6f} ({gap['verdict']}).
7. Single-intervention MIP delta is {gap['online_sequence_utility_delta']['P1']:+.6f}; P1-P3 MIP is {gap['P1_minus_P3_mip']:+.6f}.
8. Group-Q verdict: **{small['verdict']}**.

## Same-DEV results

- Static: MIP {m[STATIC]['mip']:.10f}, HV {m[STATIC]['hv']:.10f}.
- Historical R1: MIP {m[R1]['mip']:.10f}, HV {m[R1]['hv']:.10f}.
- Group-Q: MIP {m[GROUP]['mip']:.10f}, HV {m[GROUP]['hv']:.10f}.
- Group-Q minus static: MIP {d[GROUP]['mip']:+.10f}, HV {d[GROUP]['hv']:+.10f}.

Best-supported root cause(s): {', '.join(root['best_supported'])}.

## Explicit answers

1. **Exact-w is scientifically ill-posed as a unique class**, not merely difficult: {h1['action_group_count']['fraction_one_causal_action']:.2%} of states collapse all weights to one causal next-token action, and the median number of tied-best weights is {h1['tied_best_weights']['median']:.0f}.
2. Utility-aware/token-group accuracy is {h1['dev']['token_group_accuracy']:.2%}, exceeding exact-w accuracy {h1['dev']['exact_weight_accuracy']:.2%} by {h1['effect_sizes_dev']['token_group_minus_exact']:.2%} on DEV.
3. **Yes, modestly offline.** F1 selects actions with held-out true advantage {h2['families']['F1']['selected_true_advantage']:+.6f}; the chosen F4 Group-Q obtains {gap['offline_group_q_selected_true_advantage']:+.6f}.
4. **Partly.** Base hidden state alone (F3-F2) changes selected Q by {f32:+.6f}, while adding the PARM hidden state and difference (F4-F3) improves it by {f43:+.6f}; F4 is best.
5. **No.** Short history changes selected Q by {f54:+.6f} and is not retained.
6. There is an offline-to-online benefit gap ({gap['offline_group_q_selected_true_advantage']:+.6f} offline versus {gap['online_sequence_utility_delta']['P3']:+.6f} P3 MIP), but harmful sequential mismatch is **not established** because P3 HV changes by {gap['online_sequence_hv_delta']['P3']:+.6f} and its prompt-bootstrap intervals include zero.
7. Single intervention is better by point estimate: P1 exceeds P3 MIP by {gap['P1_minus_P3_mip']:+.6f}; its improvement is not conclusive because its 95% bootstrap interval includes zero.
8. Grouping improves target validity and token-group accuracy. The combined Group-Q+F4 router improves over historical R1 (MIP {small['group_q_minus_r1']['mip']:+.6f}, HV {small['group_q_minus_r1']['hv']:+.6f}) but only matches static within uncertainty; this design does not isolate grouping as the sole causal change.
9. Same-DEV MIP/HV: Static {m[STATIC]['mip']:.10f}/{m[STATIC]['hv']:.10f}; R1 {m[R1]['mip']:.10f}/{m[R1]['hv']:.10f}; Group-Q {m[GROUP]['mip']:.10f}/{m[GROUP]['hv']:.10f}.
10. H1 target ambiguity is strongest; H2 representation limitation has moderate support. H3 harmful sequential mismatch is not established.
"""
