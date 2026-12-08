"""Policy-consistent improvement control flow and sealed-holdout protocol."""
from __future__ import annotations
from typing import Any,Callable

def fitted_policy_iteration(initial_policy:Any,generate_labels:Callable[[Any,int],Any],train_policy:Callable[[Any,int],Any],evaluate_dev:Callable[[Any,int],dict],maximum_rounds:int=2)->dict:
    if maximum_rounds>2:raise ValueError("study permits at most two policy-improvement rounds")
    policies=[initial_policy];dev=[evaluate_dev(initial_policy,0)];rounds=[]
    for index in range(1,maximum_rounds+1):
        labels=generate_labels(policies[-1],index-1);candidate=train_policy(labels,index);metrics=evaluate_dev(candidate,index)
        improved=metrics["mip"]>dev[-1]["mip"] and metrics["hv"]>=dev[-1]["hv"]
        rounds.append({"round":index,"continuation_policy_round":index-1,"dev":metrics,"improved":improved})
        if not improved:break
        policies.append(candidate);dev.append(metrics)
    return {"selected_policy":policies[-1],"selected_round":len(policies)-1,"rounds":rounds,"maximum_rounds":maximum_rounds}

def root_cause_verdict(*,headroom:bool,learnable:bool,data_curve:bool,semantic_gain:bool,offline_gain:bool,e2e_gain:bool,policy_consistency_gain:bool)->list[str]:
    result=[]
    if not headroom:return ["OLD_HEADROOM_NOT_REPRODUCED"]
    if not learnable:result.append("STATE_TO_ACTION_INFORMATION_LIMITED")
    if data_curve:result.append("OLD_ROUTER_DATA_LIMITED")
    if semantic_gain:result.append("OLD_ROUTER_REPRESENTATION_LIMITED")
    if offline_gain and not e2e_gain:result.append("SEQUENTIAL_CREDIT_ASSIGNMENT_LIMITED")
    if policy_consistency_gain:result.append("POLICY_CONSISTENCY_SOLVES_ROUTING")
    if e2e_gain:result.append("ADAPTIVE_WEIGHTING_SUPPORTED")
    return result or ["STATE_TO_ACTION_INFORMATION_LIMITED"]
