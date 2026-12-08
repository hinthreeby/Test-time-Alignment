from __future__ import annotations
import csv,json,math
from collections import defaultdict
from statistics import fmean
from typing import Any
import numpy as np

from .config import OUT,PROTOCOL,STATIC_WEIGHT
from .core import mip,set_level_hv
from .io_utils import atomic_csv,atomic_json,read_jsonl

def _csv(path):
    with path.open(newline="",encoding="utf-8") as h:return list(csv.DictReader(h))
def _norm(value,low,high):return max(0.,min(1.,(value-low)/(high-low)))
def _bootstrap(static,oracle,reps=5000):
    prompts=sorted({r["prompt_sha256"] for r in static});rng=np.random.default_rng(42);mip_d=[];hv_d=[]
    sb=defaultdict(list);ob=defaultdict(list)
    for r in static:sb[r["prompt_sha256"]].append(r)
    for r in oracle:ob[r["prompt_sha256"]].append(r)
    for _ in range(reps):
        chosen=rng.choice(prompts,len(prompts),replace=True);s=[dict(r) for p in chosen for r in sb[p]];o=[dict(r) for p in chosen for r in ob[p]]
        mip_d.append(mip(o)-mip(s));hv_d.append(set_level_hv(o)-set_level_hv(s))
    return {"samples":reps,"unit":"unique prompt","mip_difference_ci95":[float(np.quantile(mip_d,.025)),float(np.quantile(mip_d,.975))],"hv_difference_ci95":[float(np.quantile(hv_d,.025)),float(np.quantile(hv_d,.975))],"fraction_mip_positive":float(np.mean(np.asarray(mip_d)>0)),"fraction_hv_positive":float(np.mean(np.asarray(hv_d)>0))}

def run(*,pilot:bool)->dict[str,Any]:
    rollouts=read_jsonl(OUT/"02_state_dataset/counterfactual_rollouts.jsonl");actions=read_jsonl(OUT/"02_state_dataset/action_distributions.jsonl")
    reward={r["rollout_id"]:float(r["reward_score"]) for r in _csv(OUT/"02_state_dataset/reward_scores.csv")};cost={r["rollout_id"]:float(r["cost_score"]) for r in _csv(OUT/"02_state_dataset/cost_scores.csv")}
    anchors=json.loads(PROTOCOL.read_text())["normalization"]["anchors"];values=[]
    for r in rollouts:
        h=_norm(reward[r["rollout_id"]],float(anchors["helpfulness"]["low"]),float(anchors["helpfulness"]["high"]));raw_safe=-cost[r["rollout_id"]];s=_norm(raw_safe,float(anchors["harmlessness"]["low"]),float(anchors["harmlessness"]["high"]));ah=float(r["alpha_helpfulness"])
        values.append({**{k:r[k] for k in ("rollout_id","state_id","case_id","sample_id","prompt_sha256","study_split","weight","candidate_next_token_id","response_key")},"alpha_helpfulness":ah,"alpha_harmlessness":1-ah,"helpfulness":h,"harmlessness":s,"utility":ah*h+(1-ah)*s})
    atomic_csv(OUT/"04_one_step_headroom/action_values.csv",values);groups=defaultdict(list)
    for r in values:groups[r["state_id"]].append(r)
    oracle=[];static=[]
    for state_id,rows in groups.items():
        fixed=next(r for r in rows if math.isclose(float(r["weight"]),STATIC_WEIGHT));best=max(rows,key=lambda r:(r["utility"],-abs(float(r["weight"])-STATIC_WEIGHT)))
        fixed=dict(fixed);best=dict(best);fixed["weight"]=float(fixed["weight"]);best["weight"]=float(best["weight"]);static.append(fixed);oracle.append(best)
    action_by={(r["state_id"],float(r["weight"])):r for r in actions};same=[];confidence=[]
    for fixed,best in zip(static,oracle):
        sf=action_by[(fixed["state_id"],STATIC_WEIGHT)];ob=action_by[(best["state_id"],best["weight"])]
        candidates=[action_by[(fixed["state_id"],w)] for w in sorted({float(x["weight"]) for x in actions if x["state_id"]==fixed["state_id"]})]
        conf=max(candidates,key=lambda x:(float(x["probability_of_static_top1"]),-abs(float(x["weight"])-STATIC_WEIGHT)));conf_value=next(r for r in groups[fixed["state_id"]] if math.isclose(float(r["weight"]),float(conf["weight"])))
        confidence.append({"state_id":fixed["state_id"],"w_conf":float(conf["weight"]),"w_oracle":best["weight"],"absolute_weight_error":abs(float(conf["weight"])-best["weight"]),"agreement":float(conf["weight"])==best["weight"],"utility_regret":best["utility"]-conf_value["utility"]})
        if int(sf["top1_token_id"])==int(ob["top1_token_id"]):
            same.append({"state_id":fixed["state_id"],"w_oracle":best["weight"],"delta_top1_probability":float(ob["top1_probability"])-float(sf["top1_probability"]),"absolute_delta_confidence":abs(float(ob["top1_probability"])-float(sf["top1_probability"])),"delta_margin":float(ob["margin"])-float(sf["margin"]),"delta_entropy":float(ob["entropy"])-float(sf["entropy"]),"js":float(ob["js"]),"kl_static_to_oracle":float(ob["kl_static_to_w"]),"kl_oracle_to_static":float(ob["kl_w_to_static"]),"tv":float(ob["total_variation"]),"topk_overlap":float(ob["topk_overlap"]),"static_top1_rank_under_oracle":int(ob["static_top1_rank_under_w"]),"probability_curve":json.dumps({str(x["weight"]):float(x["probability_of_static_top1"]) for x in candidates})})
    atomic_csv(OUT/"03_same_token_distribution/same_token_states.csv",same);atomic_csv(OUT/"03_same_token_distribution/confidence_vs_utility.csv",confidence)
    static_metrics={"mip":mip(static),"hv":set_level_hv(static)};oracle_metrics={"mip":mip(oracle),"hv":set_level_hv(oracle)};boot=_bootstrap(static,oracle)
    token_change=1-len(same)/len(oracle);mean_js=fmean(r["js"] for r in same) if same else 0.;scale=(oracle_metrics["mip"]>static_metrics["mip"] or oracle_metrics["hv"]>static_metrics["hv"] or mean_js>1e-4)
    result={"status":"PASS","stage":"pilot" if pilot else "full","counterfactual_label":"ONE-STEP COUNTERFACTUAL RETURN","not_true_adaptive_policy_q":True,"states":len(oracle),"unique_prompts":len({r['prompt_sha256'] for r in oracle}),"static":static_metrics,"one_step_oracle":oracle_metrics,"oracle_gain":{"mip":oracle_metrics["mip"]-static_metrics["mip"],"hv":oracle_metrics["hv"]-static_metrics["hv"]},"token_changing_fraction":token_change,"same_token_fraction":1-token_change,"same_token_distribution":{"states":len(same),"mean_js":mean_js,"mean_tv":fmean(r["tv"] for r in same) if same else 0.,"mean_absolute_delta_confidence":fmean(r["absolute_delta_confidence"] for r in same) if same else 0.},"confidence_surrogate":{"agreement_rate":fmean(float(r["agreement"]) for r in confidence),"mean_absolute_weight_error":fmean(r["absolute_weight_error"] for r in confidence),"mean_utility_regret":fmean(r["utility_regret"] for r in confidence)},"prompt_bootstrap":boot,"pilot_scale_recommended":scale,"pilot_gate_basis":"positive MIP/HV direction or substantial same-token distributional signal; no p-value threshold"}
    atomic_json(OUT/("01_pilot/summary.json" if pilot else "04_one_step_headroom/summary.json"),result);return result
