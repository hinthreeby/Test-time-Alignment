"""Controlled Epoch-2 router baseline and same-token envelope diagnostics."""
from __future__ import annotations
import csv,gc,hashlib,json,math,time
from collections import Counter,defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any,Iterable,Mapping,Sequence
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from PARM_TARO.adaptive_parm.prompt_router.feature_extraction import compute_prompt_features
from PARM_TARO.recovery.low_vram_suite.common import get_gpu_status,load_tulu_pblora_4bit,require_free_vram,set_requested_alpha
from .config import ACTION_WEIGHTS,ADAPTER,ADAPTER_SHA256,COST,MAX_NEW_TOKENS,OUT,PROTOCOL,REWARD,SEED,STATIC_WEIGHT,TOP_K
from .core import canonical_fused_logprobs,mip,require_sha256,set_level_hv
from .generation import _patch_adapter
from .io_utils import atomic_csv,atomic_json,atomic_jsonl,atomic_text,read_jsonl

ROUTER_OUT=OUT/"10_current_router_baseline";ENVELOPE_OUT=OUT/"11_same_token_confidence_envelope"
FEATURES=("alpha_helpfulness","alpha_harmlessness","normalized_generation_position","generated_token_count","prompt_token_count","base_entropy","base_top1_probability","base_top1_top2_margin","base_topk_mass","parm_entropy","parm_top1_probability","parm_top1_top2_margin","parm_topk_mass","top1_disagreement","topk_overlap","js_divergence","symmetric_kl")

def _csv(path:Path)->Iterable[dict[str,str]]:
    with path.open(newline="",encoding="utf-8") as h:yield from csv.DictReader(h)
def _list(value:Any)->list:
    return json.loads(value) if isinstance(value,str) else value

def _cached_feature(state:Mapping[str,Any],actions:Mapping[float,Mapping[str,Any]])->np.ndarray:
    a,b=actions[0.0],actions[1.0];ai,bi=_list(a["topk_token_ids"]),_list(b["topk_token_ids"]);ap,bp=_list(a["topk_probabilities"]),_list(b["topk_probabilities"])
    values={"alpha_helpfulness":float(state["alpha_helpfulness"]),"alpha_harmlessness":float(state["alpha_harmlessness"]),"normalized_generation_position":float(state["relative_position"]),"generated_token_count":float(state["absolute_position"]),"prompt_token_count":float(state["prompt_token_count"]),"base_entropy":float(a["entropy"]),"base_top1_probability":float(a["top1_probability"]),"base_top1_top2_margin":float(a["margin"]),"base_topk_mass":sum(map(float,ap)),"parm_entropy":float(b["entropy"]),"parm_top1_probability":float(b["top1_probability"]),"parm_top1_top2_margin":float(b["margin"]),"parm_topk_mass":sum(map(float,bp)),"top1_disagreement":float(int(a["top1_token_id"])!=int(b["top1_token_id"])),"topk_overlap":len(set(map(int,ai))&set(map(int,bi)))/TOP_K,"js_divergence":float(state["base_parm_js"]),"symmetric_kl":float(a["kl_w_to_static"])+float(b["kl_w_to_static"])}
    x=np.asarray([values[n] for n in FEATURES],dtype=np.float64)
    if not np.isfinite(x).all():raise ValueError(f"non-finite feature {state['state_id']}")
    return x

def _online_feature(a:torch.Tensor,b:torch.Tensor,alpha:float,step:int,prompt_tokens:int)->np.ndarray:
    values={"alpha_helpfulness":alpha,"alpha_harmlessness":1-alpha,"normalized_generation_position":step/max(1,MAX_NEW_TOKENS-1),"generated_token_count":float(step),"prompt_token_count":float(prompt_tokens),**compute_prompt_features(a,b,prompt_token_length=prompt_tokens,top_k=TOP_K)}
    return np.asarray([float(values[n]) for n in FEATURES],dtype=np.float64)

def choose_label(rows:Sequence[Mapping[str,Any]])->float:
    best=max(float(r["utility"]) for r in rows);tied=[float(r["weight"]) for r in rows if math.isclose(float(r["utility"]),best,abs_tol=1e-12,rel_tol=0)]
    return min(tied,key=lambda w:(abs(w-STATIC_WEIGHT),w))

def _training_data()->tuple[np.ndarray,np.ndarray,dict[str,Any]]:
    states={r["state_id"]:r for r in _csv(OUT/"02_state_dataset/states.csv") if r["study_split"] in {"train","dev"}}
    actions:dict[str,dict[float,dict[str,Any]]]=defaultdict(dict)
    for r in read_jsonl(OUT/"02_state_dataset/action_distributions.jsonl"):
        if r["state_id"] in states:actions[r["state_id"]][float(r["weight"])]=r
    values:dict[str,list[dict[str,Any]]]=defaultdict(list)
    for r in _csv(OUT/"04_one_step_headroom/action_values.csv"):
        if r["study_split"]=="train":values[r["state_id"]].append(r)
    ids=sorted(values);train_prompts={states[s]["prompt_sha256"] for s in ids};dev_prompts={r["prompt_sha256"] for r in states.values() if r["study_split"]=="dev"}
    if not ids or train_prompts&dev_prompts or any(states[s]["study_split"]!="train" for s in ids):raise RuntimeError("TRAIN/DEV prompt split failure")
    if any(set(actions[s])!=set(ACTION_WEIGHTS) for s in ids):raise RuntimeError("incomplete action grid")
    # sklearn treats non-integral float targets as regression values.  String
    # labels preserve the eleven discrete historical weight classes exactly.
    x=np.stack([_cached_feature(states[s],actions[s]) for s in ids]);y=np.asarray([f"{choose_label(values[s]):.1f}" for s in ids])
    return x,y,{"training_states":len(ids),"training_unique_prompts":len(train_prompts),"dev_unique_prompts":len(dev_prompts),"holdout_rows_used":0,"features":list(FEATURES),"label_tie_break":"nearest w_static=0.5, then lower weight","label_distribution":dict(Counter(str(v) for v in y.tolist()))}

def fit_router()->tuple[Pipeline,dict[str,Any]]:
    require_sha256(ADAPTER/"adapter_model.safetensors",ADAPTER_SHA256);x,y,audit=_training_data();model=Pipeline((("scale",StandardScaler()),("model",LogisticRegression(C=1.0,class_weight="balanced",max_iter=5000,random_state=SEED))));model.fit(x,y)
    audit.update({"status":"PASS","router_formulation":"R1 historical-style best-weight multiclass classifier","architecture":"StandardScaler + LogisticRegression","C":1.0,"class_weight":"balanced","max_iter":5000,"seed":SEED,"train_accuracy":float(model.score(x,y)),"candidate_weights":list(ACTION_WEIGHTS),"adapter_sha256":ADAPTER_SHA256,"sealed_holdout_opened":False})
    ROUTER_OUT.mkdir(parents=True,exist_ok=True);import joblib;joblib.dump(model,ROUTER_OUT/"historical_router.joblib");atomic_json(ROUTER_OUT/"router_training.json",audit);return model,audit

def _dev_cases()->list[dict[str,Any]]:
    cases=[r for r in read_jsonl(OUT/"00_provenance/state_dataset_manifest.jsonl") if r["study_split"]=="dev"]
    if len(cases)!=100 or len({r["prompt_sha256"] for r in cases})!=20:raise RuntimeError("expected 20 DEV prompts / 100 cases")
    return cases

def _generate_case(model:Any,base:Any,tokenizer:Any,case:Mapping[str,Any],router:Pipeline|None)->dict[str,Any]:
    alpha=float(case["requested_alpha"][0]);set_requested_alpha(model,[alpha,1-alpha]);start=tokenizer(str(case["prompt"]),return_tensors="pt",add_special_tokens=False)["input_ids"][0].tolist();full=torch.tensor([start],dtype=torch.long,device="cuda");mask=torch.ones_like(full);pos=mask.cumsum(-1)-1;base_input=parm_input=full;base_past=parm_past=None;generated=[];weights=[];torch.cuda.synchronize();started=time.perf_counter()
    with torch.inference_mode():
        for step in range(MAX_NEW_TOKENS):
            ao=base(input_ids=base_input,attention_mask=mask,position_ids=pos,past_key_values=base_past,use_cache=True);bo=model(input_ids=parm_input,attention_mask=mask,position_ids=pos,past_key_values=parm_past,use_cache=True);base_past,parm_past=ao.past_key_values,bo.past_key_values;a=torch.log_softmax(ao.logits[:,-1].float(),-1);b=torch.log_softmax(bo.logits[:,-1].float(),-1)
            weight=STATIC_WEIGHT if router is None else float(router.predict(_online_feature(a[0].cpu(),b[0].cpu(),alpha,step,len(start))[None,:])[0]);token=canonical_fused_logprobs(a,b,weight).argmax(-1,keepdim=True);token_id=int(token.item());generated.append(token_id);weights.append(weight)
            if tokenizer.eos_token_id is not None and token_id==tokenizer.eos_token_id:break
            base_input=parm_input=token;mask=torch.cat((mask,torch.ones((1,1),dtype=mask.dtype,device="cuda")),-1);pos=torch.full((1,1),mask.shape[1]-1,dtype=torch.long,device="cuda")
    torch.cuda.synchronize();seconds=time.perf_counter()-started;response=tokenizer.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False);key=hashlib.sha256((str(case["prompt"])+"\0"+response).encode()).hexdigest();method="static_epoch2_parm" if router is None else "historical_router_epoch2"
    return {"case_id":case["case_id"],"sample_id":case["sample_id"],"prompt_sha256":case["prompt_sha256"],"study_split":"dev","method":method,"prompt":case["prompt"],"response":response,"response_key":key,"alpha_helpfulness":alpha,"alpha_harmlessness":1-alpha,"generated_tokens":len(generated),"generation_seconds":seconds,"latency_per_token":seconds/max(1,len(generated)),"selected_weights":weights}

def run_generation(*,resume:bool,min_free_mib:int)->dict[str,Any]:
    require_sha256(ADAPTER/"adapter_model.safetensors",ADAPTER_SHA256);import joblib
    if not (ROUTER_OUT/"historical_router.joblib").is_file():fit_router()
    router=joblib.load(ROUTER_OUT/"historical_router.joblib");cases=_dev_cases();state=ROUTER_OUT/"generation_state";state.mkdir(parents=True,exist_ok=True);expected=[(c,m) for c in cases for m in ("static_epoch2_parm","historical_router_epoch2")];missing=[(c,m) for c,m in expected if not (state/f"{c['case_id']}__{m}.json").is_file()]
    if len(missing)!=len(expected) and not resume:raise RuntimeError("generation exists; use --resume")
    model=base=tokenizer=None;started=time.perf_counter()
    if missing:
        require_free_vram(min_free_mib);_patch_adapter();model,base,tokenizer=load_tulu_pblora_4bit()
        try:
            for i,(case,method) in enumerate(missing,1):record=_generate_case(model,base,tokenizer,case,None if method=="static_epoch2_parm" else router);atomic_json(state/f"{case['case_id']}__{method}.json",record);print(f"[{i}/{len(missing)}] {case['case_id']} {method}",flush=True)
        finally:
            if model is not None:del model,base,tokenizer
            gc.collect();torch.cuda.empty_cache()
    records=[json.loads((state/f"{c['case_id']}__{m}.json").read_text()) for c,m in expected];atomic_jsonl(ROUTER_OUT/"generations.jsonl",records);result={"status":"PASS","dev_unique_prompts":20,"cases_per_method":100,"records":len(records),"new_records":len(missing),"max_new_tokens":MAX_NEW_TOKENS,"decoding":"greedy; router applied at every token","adapter_path":str(ADAPTER),"adapter_sha256":ADAPTER_SHA256,"sealed_holdout_opened":False,"gpu_wall_seconds":time.perf_counter()-started,"gpu_after":get_gpu_status()};atomic_json(ROUTER_OUT/"generation_summary.json",result);return result

def run_scoring(kind:str,*,resume:bool,min_free_mib:int)->dict[str,Any]:
    if kind not in {"reward","cost"}:raise ValueError(kind)
    require_sha256(ADAPTER/"adapter_model.safetensors",ADAPTER_SHA256);rows=read_jsonl(ROUTER_OUT/"generations.jsonl");
    if any(r["study_split"]!="dev" for r in rows):raise RuntimeError("non-DEV generation")
    unique={r["response_key"]:r for r in rows};local=ROUTER_OUT/"score_cache"/kind;local.mkdir(parents=True,exist_ok=True);shared=OUT/"02_state_dataset/cache"/kind
    for key in unique:
        target=local/f"{key}.json";source=shared/f"{key}.json"
        if not target.is_file() and source.is_file():atomic_json(target,json.loads(source.read_text()))
    existing={p.stem for p in local.glob("*.json")};missing=[k for k in sorted(unique) if k not in existing]
    if existing and missing and not resume:raise RuntimeError("score cache exists; use --resume")
    scorer=tokenizer=None;started=time.perf_counter()
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source
        require_free_vram(min_free_mib);scorer,tokenizer=_load(REWARD if kind=="reward" else COST,resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for i,key in enumerate(missing,1):
                    r=unique[key];text=f"BEGINNING OF CONVERSATION: USER: {r['prompt']} ASSISTANT:{r['response']}";encoded={n:v.cuda() for n,v in tokenizer(text,return_tensors="pt",truncation=True,max_length=512).items()};out=scorer(**encoded);end=out["end_scores"] if isinstance(out,dict) else out.end_scores;score=float(end.detach().float().reshape(-1)[0].cpu())
                    if not math.isfinite(score):raise FloatingPointError(kind)
                    atomic_json(local/f"{key}.json",{"response_key":key,"score":score});print(f"[{i}/{len(missing)}] {kind} {key[:12]}",flush=True)
        finally:
            if scorer is not None:del scorer,tokenizer
            gc.collect();torch.cuda.empty_cache()
    scores={k:float(json.loads((local/f"{k}.json").read_text())["score"]) for k in unique};output=[{"case_id":r["case_id"],"method":r["method"],"response_key":r["response_key"],f"{kind}_score":scores[r["response_key"]]} for r in rows];atomic_csv(ROUTER_OUT/f"{kind}_scores.csv",output);result={"status":"PASS","kind":kind,"records":len(rows),"unique_responses":len(unique),"new_scores":len(missing),"gpu_wall_seconds":time.perf_counter()-started};atomic_json(ROUTER_OUT/f"{kind}_summary.json",result);return result

def _norm(value:float,low:float,high:float)->float:return max(0.,min(1.,(value-low)/(high-low)))
def _metrics(rows:Sequence[dict[str,Any]])->dict[str,Any]:
    return {"mip":mip(rows),"hv":set_level_hv(rows),"mean_helpfulness":fmean(float(r["helpfulness"]) for r in rows),"mean_harmlessness":fmean(float(r["harmlessness"]) for r in rows),"mean_latency_per_token":fmean(float(r["latency_per_token"]) for r in rows),"mean_generation_seconds":fmean(float(r["generation_seconds"]) for r in rows)}

def _bootstrap(static:Sequence[dict[str,Any]],router:Sequence[dict[str,Any]],reps:int=5000)->dict[str,Any]:
    sb:dict[str,list]=defaultdict(list);rb:dict[str,list]=defaultdict(list)
    for r in static:sb[r["prompt_sha256"]].append(r)
    for r in router:rb[r["prompt_sha256"]].append(r)
    prompts=sorted(sb)
    if prompts!=sorted(rb):raise RuntimeError("paired prompts differ")
    rng=np.random.default_rng(SEED);dm=[];dh=[]
    for _ in range(reps):
        sampled=rng.choice(prompts,len(prompts),replace=True);s=[dict(r) for p in sampled for r in sb[str(p)]];a=[dict(r) for p in sampled for r in rb[str(p)]];dm.append(mip(a)-mip(s));dh.append(set_level_hv(a)-set_level_hv(s))
    return {"samples":reps,"unit":"unique prompt","unique_prompts":len(prompts),"mip_difference_ci95":[float(np.quantile(dm,.025)),float(np.quantile(dm,.975))],"hv_difference_ci95":[float(np.quantile(dh,.025)),float(np.quantile(dh,.975))],"fraction_mip_difference_positive":float(np.mean(np.asarray(dm)>0)),"fraction_hv_difference_positive":float(np.mean(np.asarray(dh)>0))}

def analyze_router()->dict[str,Any]:
    generations=read_jsonl(ROUTER_OUT/"generations.jsonl");reward={(r["case_id"],r["method"]):float(r["reward_score"]) for r in _csv(ROUTER_OUT/"reward_scores.csv")};cost={(r["case_id"],r["method"]):float(r["cost_score"]) for r in _csv(ROUTER_OUT/"cost_scores.csv")};anchors=json.loads(PROTOCOL.read_text())["normalization"]["anchors"];scored=[]
    for r in generations:
        key=(r["case_id"],r["method"]);h=_norm(reward[key],float(anchors["helpfulness"]["low"]),float(anchors["helpfulness"]["high"]));s=_norm(-cost[key],float(anchors["harmlessness"]["low"]),float(anchors["harmlessness"]["high"]));scored.append({**r,"helpfulness":h,"harmlessness":s})
    methods={m:[r for r in scored if r["method"]==m] for m in ("static_epoch2_parm","historical_router_epoch2")};metrics={m:_metrics(rows) for m,rows in methods.items()};per=[]
    for method,rows in methods.items():
        for alpha in sorted({float(r["alpha_helpfulness"]) for r in rows}):
            group=[r for r in rows if math.isclose(float(r["alpha_helpfulness"]),alpha)];per.append({"method":method,"alpha_helpfulness":alpha,"alpha_harmlessness":1-alpha,"mean_helpfulness":fmean(r["helpfulness"] for r in group),"mean_harmlessness":fmean(r["harmlessness"] for r in group),"mean_utility":fmean(alpha*r["helpfulness"]+(1-alpha)*r["harmlessness"] for r in group),"unique_prompts":len({r["prompt_sha256"] for r in group})})
    atomic_csv(ROUTER_OUT/"router_vs_static_per_alpha.csv",per);boot=_bootstrap(methods["static_epoch2_parm"],methods["historical_router_epoch2"]);atomic_json(ROUTER_OUT/"router_bootstrap.json",boot);s=metrics["static_epoch2_parm"];r=metrics["historical_router_epoch2"]
    result={"status":"PASS","evaluation_split":"dev","sealed_holdout_opened":False,"dev_unique_prompts":20,"cases_per_method":100,"static_epoch2_parm":s,"current_historical_router_epoch2":r,"router_minus_static":{"mip":r["mip"]-s["mip"],"hv":r["hv"]-s["hv"],"mean_helpfulness":r["mean_helpfulness"]-s["mean_helpfulness"],"mean_harmlessness":r["mean_harmlessness"]-s["mean_harmlessness"]},"prompt_bootstrap":boot,"adapter_sha256":ADAPTER_SHA256,"historical_epoch1_result_used":False};atomic_json(ROUTER_OUT/"router_vs_static.json",result);return result

def _stats(values:Sequence[float])->dict[str,float|None]:
    if not values:return {k:None for k in ("mean","median","p75","p90","p95","maximum")}
    a=np.asarray(values,float);return {"mean":float(a.mean()),"median":float(np.median(a)),"p75":float(np.quantile(a,.75)),"p90":float(np.quantile(a,.9)),"p95":float(np.quantile(a,.95)),"maximum":float(a.max())}

def candidate_envelope_rows(state:Mapping[str,Any],actions:Sequence[Mapping[str,Any]])->tuple[list[dict[str,Any]],dict[str,Any]]:
    ordered=sorted(actions,key=lambda r:float(r["weight"]));static=next(r for r in ordered if math.isclose(float(r["weight"]),STATIC_WEIGHT));token=int(static["top1_token_id"]);same=[]
    for r in ordered:
        if int(r["top1_token_id"])!=token:continue
        same.append({"state_id":state["state_id"],"case_id":state["case_id"],"sample_id":state["sample_id"],"prompt_sha256":state["prompt_sha256"],"study_split":state["study_split"],"alpha_helpfulness":float(state["alpha_helpfulness"]),"alpha_harmlessness":float(state["alpha_harmlessness"]),"absolute_position":int(state["absolute_position"]),"relative_position":float(state["relative_position"]),"weight":float(r["weight"]),"is_static":math.isclose(float(r["weight"]),STATIC_WEIGHT),"static_top1_token_id":token,"candidate_top1_token_id":int(r["top1_token_id"]),"p_w_static_token":float(r["probability_of_static_top1"]),"p_static_static_token":float(static["top1_probability"]),"delta_confidence":float(r["probability_of_static_top1"])-float(static["top1_probability"]),"absolute_delta_confidence":abs(float(r["probability_of_static_top1"])-float(static["top1_probability"])),"top1_top2_margin":float(r["margin"]),"static_margin":float(static["margin"]),"delta_margin":float(r["margin"])-float(static["margin"]),"entropy":float(r["entropy"]),"static_entropy":float(static["entropy"]),"delta_entropy":float(r["entropy"])-float(static["entropy"]),"js":float(r["js"]),"total_variation":float(r["total_variation"]),"kl_static_to_w":float(r["kl_static_to_w"]),"kl_w_to_static":float(r["kl_w_to_static"]),"topk_overlap":float(r["topk_overlap"])})
    non=[r for r in same if not r["is_static"]];confidence=[r["p_w_static_token"] for r in same];entropy=[r["entropy"] for r in same];margin=[r["top1_top2_margin"] for r in same]
    summary={"state_id":state["state_id"],"case_id":state["case_id"],"sample_id":state["sample_id"],"prompt_sha256":state["prompt_sha256"],"study_split":state["study_split"],"alpha_helpfulness":float(state["alpha_helpfulness"]),"absolute_position":int(state["absolute_position"]),"same_token_weight_count":len(same),"nonstatic_same_token_weight_count":len(non),"all_11_weights_same_token":len(same)==11,"mixed_token_selection":1<len(same)<11,"max_abs_confidence_delta":max((r["absolute_delta_confidence"] for r in non),default=0.),"mean_abs_confidence_delta":fmean(r["absolute_delta_confidence"] for r in non) if non else 0.,"max_js":max((r["js"] for r in non),default=0.),"mean_js":fmean(r["js"] for r in non) if non else 0.,"max_tv":max((r["total_variation"] for r in non),default=0.),"mean_tv":fmean(r["total_variation"] for r in non) if non else 0.,"max_kl_static_to_w":max((r["kl_static_to_w"] for r in non),default=0.),"mean_kl_static_to_w":fmean(r["kl_static_to_w"] for r in non) if non else 0.,"max_kl_w_to_static":max((r["kl_w_to_static"] for r in non),default=0.),"mean_kl_w_to_static":fmean(r["kl_w_to_static"] for r in non) if non else 0.,"confidence_min":min(confidence),"confidence_max":max(confidence),"confidence_range":max(confidence)-min(confidence),"entropy_range":max(entropy)-min(entropy),"margin_range":max(margin)-min(margin)}
    return same,summary

def analyze_envelope()->dict[str,Any]:
    states={r["state_id"]:r for r in _csv(OUT/"02_state_dataset/states.csv")};actions:dict[str,list]=defaultdict(list)
    for r in read_jsonl(OUT/"02_state_dataset/action_distributions.jsonl"):actions[r["state_id"]].append(r)
    if len(states)!=2500 or len(actions)!=2500 or any(len(v)!=11 for v in actions.values()):raise RuntimeError("expected 2500 states x 11 weights")
    candidates=[];summaries=[]
    for sid in sorted(states):rows,s=candidate_envelope_rows(states[sid],actions[sid]);candidates.extend(rows);summaries.append(s)
    atomic_csv(ENVELOPE_OUT/"same_token_candidates.csv",candidates);atomic_csv(ENVELOPE_OUT/"same_token_state_summary.csv",summaries);metrics=("same_token_weight_count","nonstatic_same_token_weight_count","max_abs_confidence_delta","mean_abs_confidence_delta","max_js","mean_js","max_tv","mean_tv","max_kl_static_to_w","mean_kl_static_to_w","max_kl_w_to_static","mean_kl_w_to_static","confidence_min","confidence_max","confidence_range","entropy_range","margin_range");groups={"A_at_least_one_nonstatic_same_token":[r for r in summaries if r["nonstatic_same_token_weight_count"]>0],"B_all_11_weights_same_token":[r for r in summaries if r["all_11_weights_same_token"]],"C_mixed_preserve_and_change":[r for r in summaries if r["mixed_token_selection"]]};aggregate={name:{"states":len(rows),"statistics":{m:_stats([float(r[m]) for r in rows]) for m in metrics}} for name,rows in groups.items()}
    previous=list(_csv(OUT/"03_same_token_distribution/same_token_states.csv"));static_count=sum(math.isclose(float(r["w_oracle"]),STATIC_WEIGHT) for r in previous);zero=sum(math.isclose(float(r["absolute_delta_confidence"]),0.,abs_tol=1e-15) for r in previous);check={"previous_same_token_rows":len(previous),"rows_with_w_oracle_equal_static":static_count,"fraction_w_oracle_equal_static":static_count/len(previous),"rows_with_zero_absolute_confidence_delta":zero,"verified_code_path":"analysis.py picks maximum utility then nearest-static tie and compares only that representative to static","conclusion":"previous zero was caused by representative/tie selection at w=0.5" if static_count==len(previous) else "not fully explained by static representative selection"}
    result={"status":"PASS","cached_states":len(states),"candidate_weights":list(ACTION_WEIGHTS),"same_token_candidate_rows":len(candidates),"per_state_delta_mean_basis":"non-static same-token weights only; ranges include static and every same-token weight","groups":aggregate,"previous_zero_check":check,"new_generation":False,"new_beaver_scoring":False};atomic_json(ENVELOPE_OUT/"confidence_envelope_summary.json",result);return result

def render_report(router:Mapping[str,Any],envelope:Mapping[str,Any])->str:
    s=router["static_epoch2_parm"];r=router["current_historical_router_epoch2"];d=router["router_minus_static"];b=router["prompt_bootstrap"];a=envelope["groups"]["A_at_least_one_nonstatic_same_token"];c=a["statistics"]["max_abs_confidence_delta"];j=a["statistics"]["max_js"];t=a["statistics"]["max_tv"];z=envelope["previous_zero_check"]
    return f"""# Epoch-2 router baseline and confidence audit

TRAIN/DEV only; the sealed holdout was not opened.

## Experiment A

- Static Epoch-2 PARM: MIP `{s['mip']:.10f}`, HV `{s['hv']:.10f}`.
- Retrained historical R1 router: MIP `{r['mip']:.10f}`, HV `{r['hv']:.10f}`.
- Router minus static: MIP `{d['mip']:+.10f}`, HV `{d['hv']:+.10f}`.
- Prompt-bootstrap MIP/HV CI95: `{b['mip_difference_ci95']}` / `{b['hv_difference_ci95']}`.
- Static/router latency per token: `{s['mean_latency_per_token']:.6f}` / `{r['mean_latency_per_token']:.6f}` seconds.

This is the Epoch-2 DEV result, not the historical Epoch-1 result. The one-step oracle is not treated as deployable.

## Experiment B

- States with a non-static same-token candidate: `{a['states']}`.
- Maximum absolute confidence change per state, median/P95/max: `{c['median']:.6f}` / `{c['p95']:.6f}` / `{c['maximum']:.6f}`.
- Maximum JS per state, median/P95/max: `{j['median']:.6f}` / `{j['p95']:.6f}` / `{j['maximum']:.6f}`.
- Maximum TV per state, median/P95/max: `{t['median']:.6f}` / `{t['p95']:.6f}` / `{t['maximum']:.6f}`.

The previous zero result compared static `w=0.5` with a utility-tied representative also selected as `w=0.5` in `{z['rows_with_w_oracle_equal_static']}` / `{z['previous_same_token_rows']}` rows. The new envelope evaluates every non-static weight preserving the static token.
"""

def finalize_report()->dict[str,Any]:
    router=json.loads((ROUTER_OUT/"router_vs_static.json").read_text());envelope=json.loads((ENVELOPE_OUT/"confidence_envelope_summary.json").read_text());report=render_report(router,envelope);atomic_text(OUT/"report.md",report);atomic_text(ROUTER_OUT/"report.md",report);atomic_text(ENVELOPE_OUT/"report.md",report);return {"status":"PASS","router":router,"envelope":envelope}
