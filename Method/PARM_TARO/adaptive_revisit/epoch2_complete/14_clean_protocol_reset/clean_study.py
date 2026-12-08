from __future__ import annotations
import csv,gc,hashlib,json,math,os,random,time
from collections import Counter,defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any,Sequence
import numpy as np,torch

from PARM_TARO.adaptive_revisit.epoch2_complete import generation as oldgen
from PARM_TARO.adaptive_revisit.epoch2_complete.config import ADAPTER,ADAPTER_SHA256,BASE,COST,MAX_NEW_TOKENS,PROTOCOL,REWARD,STATIC_WEIGHT,TOP_K
from PARM_TARO.adaptive_revisit.epoch2_complete.core import canonical_fused_logprobs,five_positions,hypervolume_2d
from PARM_TARO.adaptive_revisit.epoch2_complete.io_utils import atomic_csv,atomic_json,atomic_jsonl,read_jsonl
from PARM_TARO.recovery.low_vram_suite.common import get_gpu_status,load_tulu_pblora_4bit,require_free_vram,set_requested_alpha

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[4];E2=ROOT/"results/parm_taro/adaptive_revisit/epoch2_complete";OUT=E2/"14_clean_protocol_reset";INTERNAL=OUT/"internal"
ALPHAS=((0.,1.),(.25,.75),(.5,.5),(.75,.25),(1.,0.));WEIGHTS=np.asarray([i/10 for i in range(11)],np.float32);STATIC_INDEX=5;KS=("1","2","4","5","6","8","12","16","32","FULL");SEED=42

def rows_csv(path):
    with path.open(newline="",encoding="utf-8") as f:yield from csv.DictReader(f)
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def response_key(prompt,response):return hashlib.sha256((prompt+"\0"+response).encode()).hexdigest()
def patch_out():oldgen.OUT=INTERNAL

def development_cases():
    manifest=json.loads((OUT/"development_pool_manifest.json").read_text());source=json.loads((ROOT/"dataset/parm_taro/validation.json").read_text());by_index={int(x["source_index"]):x for x in source};cases=[]
    for pi,entry in enumerate(manifest["entries"]):
        row=by_index[int(entry["source_indices"][0])]
        if hashlib.sha256(row["prompt"].encode()).hexdigest()!=entry["prompt_sha256"]:raise RuntimeError("development identity")
        for ai,alpha in enumerate(ALPHAS):cases.append({"case_id":f"clean_dev_p{pi:03d}_a{ai}","prompt_index":pi,"alpha_index":ai,"sample_id":entry["sample_ids"][0],"source_index":entry["source_indices"][0],"prompt":row["prompt"],"prompt_sha256":entry["prompt_sha256"],"requested_alpha":list(alpha),"study_split":"development"})
    return cases

def confirm_cases():
    source=read_jsonl(INTERNAL/"clean_confirm_prompts.jsonl");cases=[]
    for pi,row in enumerate(source):
        if hashlib.sha256(row["prompt"].encode()).hexdigest()!=row["prompt_sha256"]:raise RuntimeError("confirm identity")
        for ai,alpha in enumerate(ALPHAS):cases.append({"case_id":f"clean_confirm_p{pi:03d}_a{ai}","prompt_index":pi,"alpha_index":ai,"sample_id":row["sample_id"],"source_index":row["source_index"],"prompt":row["prompt"],"prompt_sha256":row["prompt_sha256"],"requested_alpha":list(alpha),"study_split":"clean_confirm_dev"})
    return cases

def prepare()->dict:
    cases=development_cases();INTERNAL.mkdir(parents=True,exist_ok=True);atomic_jsonl(INTERNAL/"development_cases.jsonl",cases)
    prompts=sorted({x["prompt_sha256"] for x in cases});fold={p:i%3 for i,p in enumerate(prompts)}
    cv={"status":"FROZEN_BEFORE_CV","seed":SEED,"folds":3,"grouping":"unique prompt","unique_prompts":len(prompts),"fold_prompt_hashes":{str(i):[p for p in prompts if fold[p]==i] for i in range(3)},"cases":len(cases),"alphas":[list(x) for x in ALPHAS],"k_values":list(KS),"architecture":"audited Group-Q F4 unchanged","epoch_candidates":[40,80],"inner_selection":"3-fold outer-TRAIN-prompt CV; max mean selected_true_q; shorter wins tie","clean_confirm_used":False,"final_holdout_used":False};atomic_json(OUT/"cv_manifest.json",cv)
    rule={"status":"PREDECLARED_BEFORE_CLEAN_CONFIRM","primary_eligibility":"pooled development-CV delta_MIP > 0 AND delta_HV > 0","objective_guardrail":"mean helpfulness and harmlessness delta must each be >= -0.03","stable_region":"maximal contiguous run in [1,2,4,5,6,8,12,16,32,FULL] satisfying eligibility+guardrail","selection":"from the longest stable region (ties favor earlier/sparser region), choose the smallest k achieving at least 80% of both positive regional max delta_MIP and max delta_HV; if none, choose eligible k maximizing harmonic mean of positive delta_MIP/delta_HV, tie smaller k","no_candidate":"do not open CLEAN_CONFIRM_DEV; label SPARSE_GAIN_NOT_REPLICATED","bootstrap":"5000 paired unique-prompt replicates","clean_confirm_policy":"exactly one evaluation after method_freeze.json exists; no post-result changes"};atomic_json(OUT/"k_selection_rule.json",rule)
    return {"development_prompts":len(prompts),"cases":len(cases),"folds":3}

def build_states(resume=True,min_free_mib=15000)->dict:
    patch_out();cases=read_jsonl(INTERNAL/"development_cases.jsonl");case_dir=INTERNAL/"02_state_dataset/cases";hidden_dir=INTERNAL/"02_state_dataset/hidden";case_dir.mkdir(parents=True,exist_ok=True);hidden_dir.mkdir(parents=True,exist_ok=True)
    existing={p.stem for p in case_dir.glob("*.json") if (hidden_dir/f"{p.stem}.pt").is_file()};missing=[c for c in cases if c["case_id"] not in existing]
    if existing and not resume:raise RuntimeError("use resume")
    started=time.perf_counter();model=base=tok=None
    if missing:
        require_free_vram(min_free_mib);oldgen._patch_adapter();model,base,tok=load_tulu_pblora_4bit()
        try:
            for i,c in enumerate(missing,1):
                payload,hidden=oldgen._one_case(c,model,base,tok);oldgen._atomic_torch(hidden_dir/f"{c['case_id']}.pt",hidden);atomic_json(case_dir/f"{c['case_id']}.json",payload)
                print(f"[state {i}/{len(missing)}] {c['case_id']}",flush=True)
        finally:
            if model is not None:del model,base,tok
            gc.collect();torch.cuda.empty_cache()
    payloads=[json.loads((case_dir/f"{c['case_id']}.json").read_text()) for c in cases];states=[r for p in payloads for r in p["states"]];actions=[r for p in payloads for r in p["actions"]];rollouts=[r for p in payloads for r in p["rollouts"]]
    atomic_csv(INTERNAL/"02_state_dataset/states.csv",states);atomic_jsonl(INTERNAL/"02_state_dataset/action_distributions.jsonl",actions);atomic_jsonl(INTERNAL/"02_state_dataset/counterfactual_rollouts.jsonl",rollouts)
    result={"status":"PASS","cases":len(cases),"states":len(states),"actions":len(actions),"rollouts":len(rollouts),"new_cases":len(missing),"unique_responses":len({r['response_key'] for r in rollouts}),"gpu_seconds":time.perf_counter()-started,"adapter_sha256":ADAPTER_SHA256,"clean_confirm_used":False,"final_holdout_used":False};atomic_json(INTERNAL/"02_state_dataset/summary.json",result);return result

def score_rollouts(kind,resume=True,min_free_mib=10000)->dict:
    if kind not in {"reward","cost"}:raise ValueError(kind)
    rows=read_jsonl(INTERNAL/"02_state_dataset/counterfactual_rollouts.jsonl");unique={r["response_key"]:r for r in rows};cache=INTERNAL/f"02_state_dataset/cache/{kind}";cache.mkdir(parents=True,exist_ok=True);missing=[k for k in sorted(unique) if not (cache/f"{k}.json").is_file()]
    if len(missing)!=len(unique) and missing and not resume:raise RuntimeError("use resume")
    scorer=tok=None;started=time.perf_counter()
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source
        require_free_vram(min_free_mib);scorer,tok=_load(REWARD if kind=="reward" else COST,resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for i,k in enumerate(missing,1):
                    r=unique[k];text=f"BEGINNING OF CONVERSATION: USER: {r['prompt']} ASSISTANT:{r['response']}";enc={n:v.cuda() for n,v in tok(text,return_tensors="pt",truncation=True,max_length=512).items()};out=scorer(**enc);end=out["end_scores"] if isinstance(out,dict) else out.end_scores;value=float(end.detach().float().reshape(-1)[0].cpu());atomic_json(cache/f"{k}.json",{"response_key":k,"score":value});print(f"[{kind} {i}/{len(missing)}]",flush=True)
        finally:
            if scorer is not None:del scorer,tok
            gc.collect();torch.cuda.empty_cache()
    scores={k:float(json.loads((cache/f"{k}.json").read_text())["score"]) for k in unique};atomic_csv(INTERNAL/f"02_state_dataset/{kind}_scores.csv",[{"rollout_id":r["rollout_id"],"response_key":r["response_key"],f"{kind}_score":scores[r["response_key"]]} for r in rows]);result={"status":"PASS","rows":len(rows),"unique_responses":len(unique),"new_scores":len(missing),"gpu_seconds":time.perf_counter()-started};atomic_json(INTERNAL/f"02_state_dataset/{kind}_summary.json",result);return result

def build_values()->dict:
    roll=read_jsonl(INTERNAL/"02_state_dataset/counterfactual_rollouts.jsonl");reward={r["rollout_id"]:float(r["reward_score"]) for r in rows_csv(INTERNAL/"02_state_dataset/reward_scores.csv")};cost={r["rollout_id"]:float(r["cost_score"]) for r in rows_csv(INTERNAL/"02_state_dataset/cost_scores.csv")};anchors=json.loads(PROTOCOL.read_text())["normalization"]["anchors"]
    def norm(x,lo,hi):return max(0.,min(1.,(x-lo)/(hi-lo)))
    values=[]
    for r in roll:
        hp=norm(reward[r["rollout_id"]],float(anchors["helpfulness"]["low"]),float(anchors["helpfulness"]["high"]));safe=norm(-cost[r["rollout_id"]],float(anchors["harmlessness"]["low"]),float(anchors["harmlessness"]["high"]));a=float(r["alpha_helpfulness"]);values.append({**{k:r[k] for k in ("rollout_id","state_id","case_id","sample_id","prompt_sha256","study_split","weight","candidate_next_token_id","response_key")},"alpha_helpfulness":a,"alpha_harmlessness":1-a,"helpfulness":hp,"harmlessness":safe,"utility":a*hp+(1-a)*safe})
    atomic_csv(INTERNAL/"04_one_step_headroom/action_values.csv",values);return {"status":"PASS","rows":len(values),"states":len({r['state_id'] for r in values})}

def dev_dataset():
    import sys
    old_path=ROOT/"Method/PARM_TARO/adaptive_revisit/epoch2_complete/12_router_root_cause"
    if str(old_path) not in sys.path:sys.path.insert(0,str(old_path))
    import study as oldstudy
    ds=object.__new__(oldstudy.Dataset);ds.states={r["state_id"]:r for r in rows_csv(INTERNAL/"02_state_dataset/states.csv")};ds.actions=defaultdict(dict);ds.values=defaultdict(dict)
    for r in read_jsonl(INTERNAL/"02_state_dataset/action_distributions.jsonl"):ds.actions[r["state_id"]][float(r["weight"])]=r
    for r in rows_csv(INTERNAL/"04_one_step_headroom/action_values.csv"):ds.values[r["state_id"]][float(r["weight"])]=r
    all_ids=sorted(ds.states);ds.ids={"development":all_ids};ds.hidden={}
    for case in sorted({ds.states[s]["case_id"] for s in all_ids}):
        p=torch.load(INTERNAL/f"02_state_dataset/hidden/{case}.pt",map_location="cpu",weights_only=True)
        for i,s in enumerate(p["state_ids"]):ds.hidden[s]=(p["base_hidden"][i].float(),p["parm_hidden"][i].float())
    if set(ds.hidden)!=set(all_ids):raise RuntimeError("hidden coverage")
    return oldstudy,ds

def select_epochs(mod,ds,ids):
    prompts=sorted({ds.states[s]["prompt_sha256"] for s in ids});folds=[set(prompts[i::3]) for i in range(3)];cv={}
    for e in (40,80):
        metrics=[]
        for held in folds:
            tr=[s for s in ids if ds.states[s]["prompt_sha256"] not in held];va=[s for s in ids if ds.states[s]["prompt_sha256"] in held];model,cfg=mod.train_group_model(ds,tr,e,"F4");metrics.append(mod.eval_group_model(ds,model,cfg,va));del model;torch.cuda.empty_cache()
        cv[str(e)]={k:fmean(x[k] for x in metrics) for k in metrics[0]}
    return max((40,80),key=lambda e:(cv[str(e)]["selected_true_q"],-e)),cv

def train_cv()->dict:
    mod,ds=dev_dataset();manifest=json.loads((OUT/"cv_manifest.json").read_text());router_dir=INTERNAL/"routers";router_dir.mkdir(parents=True,exist_ok=True);summary={};ids=ds.ids["development"]
    for fold_s,held_list in manifest["fold_prompt_hashes"].items():
        path=router_dir/f"fold_{fold_s}.pt"
        if path.is_file():summary[fold_s]=json.loads((router_dir/f"fold_{fold_s}.json").read_text());continue
        held=set(held_list);tr=[s for s in ids if ds.states[s]["prompt_sha256"] not in held];va=[s for s in ids if ds.states[s]["prompt_sha256"] in held];epochs,inner=select_epochs(mod,ds,tr);model,cfg=mod.train_group_model(ds,tr,epochs,"F4");offline=mod.eval_group_model(ds,model,cfg,va);torch.save({"state_dict":model.state_dict(),"action_dim":model.action[0].in_features,"config":cfg},path);summary[fold_s]={"outer_train_prompts":len({ds.states[s]['prompt_sha256'] for s in tr}),"outer_val_prompts":len(held),"selected_epochs":epochs,"inner_cv":inner,"outer_val_offline":offline};atomic_json(router_dir/f"fold_{fold_s}.json",summary[fold_s]);del model;torch.cuda.empty_cache()
    atomic_json(router_dir/"cv_training_summary.json",summary);return summary

def load_online_router(path,mod,ds,train_ids):
    import sys
    old_path=ROOT/"Method/PARM_TARO/adaptive_revisit/epoch2_complete/12_router_root_cause"
    if str(old_path) not in sys.path:sys.path.insert(0,str(old_path))
    import online as oldonline
    from sklearn.neighbors import NearestNeighbors
    obj=object.__new__(oldonline.OnlineRouter);obj.model,obj.config=mod.load_model(path);obj.model.eval();obj.mean=np.asarray(obj.config["normalizer_mean"],np.float32);obj.std=np.asarray(obj.config["normalizer_std"],np.float32);obj.train=np.stack([ds.scalar(s) for s in train_ids]);z=(obj.train-obj.mean[:17])/obj.std[:17];near=NearestNeighbors(n_neighbors=2).fit(z);dist=near.kneighbors(z)[0][:,1];obj.nn=NearestNeighbors(n_neighbors=1).fit(z);obj.ood_threshold=float(np.quantile(dist,.95));return obj

def schedule_positions(k,L):
    if L<=0:return []
    if k=="1":
        old=five_positions(L);return [old[len(old)//2]]
    if k=="FULL":return list(range(MAX_NEW_TOKENS))
    n=int(k);return sorted({min(L-1,max(0,round((L-1)*j/(n-1)))) for j in range(n)})

def generate_schedules(case,fold,router,model,base,tok,reference_length,methods):
    alpha=float(case["requested_alpha"][0]);set_requested_alpha(model,[alpha,1-alpha]);start=tok(case["prompt"],return_tensors="pt",add_special_tokens=False)["input_ids"][0].tolist();batch=len(methods);full=torch.tensor([start]*batch,dtype=torch.long,device="cuda");mask=torch.ones_like(full);pos=mask.cumsum(-1)-1;base_in=parm_in=full;base_past=parm_past=None;active=[True]*batch;generated=[[] for _ in methods];decisions=[[] for _ in methods];targets={m:set() if m=="STATIC" else set(schedule_positions(m,reference_length)) for m in methods};torch.cuda.synchronize();started=time.perf_counter()
    with torch.inference_mode():
        for step in range(MAX_NEW_TOKENS):
            ao=base(input_ids=base_in,attention_mask=mask,position_ids=pos,past_key_values=base_past,use_cache=True,output_hidden_states=True);bo=model(input_ids=parm_in,attention_mask=mask,position_ids=pos,past_key_values=parm_past,use_cache=True,output_hidden_states=True);base_past,parm_past=ao.past_key_values,bo.past_key_values;a=torch.log_softmax(ao.logits[:,-1].float(),-1);b=torch.log_softmax(bo.logits[:,-1].float(),-1);next_ids=[]
            for i,m in enumerate(methods):
                static=int(canonical_fused_logprobs(a[i],b[i],STATIC_WEIGHT).argmax())
                if not active[i]:token=tok.eos_token_id if tok.eos_token_id is not None else static
                elif m!="STATIC" and step in targets[m]:
                    d=router.choose(a[i],b[i],alpha,step,len(start),ao.hidden_states[-1][i,-1],bo.hidden_states[-1][i,-1]);token=int(d["token_id"]);decisions[i].append({"position":step,**d})
                else:token=static
                next_ids.append(token)
                if active[i]:
                    generated[i].append(token)
                    if tok.eos_token_id is not None and token==tok.eos_token_id:active[i]=False
            token=torch.tensor(next_ids,dtype=torch.long,device="cuda")[:,None];base_in=parm_in=token;mask=torch.cat((mask,torch.ones((batch,1),dtype=mask.dtype,device="cuda")),-1);pos=torch.full((batch,1),mask.shape[1]-1,dtype=torch.long,device="cuda")
            if not any(active):break
    torch.cuda.synchronize();elapsed=time.perf_counter()-started;static_ids=generated[methods.index("STATIC")] if "STATIC" in methods else None;records=[]
    for m,ids,ds in zip(methods,generated,decisions):
        response=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False);first=None if static_ids is None else next((j for j,(x,y) in enumerate(zip(ids,static_ids)) if x!=y),None);requested=0 if m=="STATIC" else len(targets[m]);executed=len(ds);changes=sum(int(x["changes_static_token"]) for x in ds);nonstatic=sum(1-int(x["chooses_static_action_group"]) for x in ds)
        records.append({"case_id":case["case_id"],"sample_id":case["sample_id"],"prompt_sha256":case["prompt_sha256"],"fold":fold,"k":m,"prompt":case["prompt"],"response":response,"response_key":response_key(case["prompt"],response),"alpha_helpfulness":alpha,"alpha_harmlessness":1-alpha,"reference_static_length":reference_length,"requested_router_opportunities":requested,"executed_router_decisions":executed,"nonstatic_group_selections":nonstatic,"actual_token_changes":changes,"static_group_rate":None if not ds else fmean(float(x["chooses_static_action_group"]) for x in ds),"response_diverged":first is not None,"first_divergence_position":first,"fraction_trajectory_after_divergence":0. if first is None else (len(ids)-first)/max(1,len(ids)),"eos":bool(ids and tok.eos_token_id is not None and ids[-1]==tok.eos_token_id),"response_length":len(ids),"batch_generation_seconds":elapsed,"allocated_generation_seconds":elapsed/batch,"latency_per_token":elapsed/batch/max(1,len(ids)),"router_decisions":ds})
    return records

def generate_cv(resume=True,min_free_mib=15000):
    cases=read_jsonl(INTERNAL/"development_cases.jsonl");manifest=json.loads((OUT/"cv_manifest.json").read_text());by_prompt={p:int(f) for f,ps in manifest["fold_prompt_hashes"].items() for p in ps};state=INTERNAL/"cv_generation_state";state.mkdir(parents=True,exist_ok=True);missing=[c for c in cases if not (state/f"{c['case_id']}.json").is_file()]
    if len(missing)!=len(cases) and missing and not resume:raise RuntimeError("resume")
    started=time.perf_counter();mod=ds=None;model=base=tok=None
    if missing:
        require_free_vram(min_free_mib);mod,ds=dev_dataset();oldgen._patch_adapter();model,base,tok=load_tulu_pblora_4bit();current=-1;router=None
        try:
            for i,c in enumerate(missing,1):
                fold=by_prompt[c["prompt_sha256"]]
                if fold!=current:
                    held=set(manifest["fold_prompt_hashes"][str(fold)]);train_ids=[s for s in ds.ids["development"] if ds.states[s]["prompt_sha256"] not in held];router=load_online_router(INTERNAL/f"routers/fold_{fold}.pt",mod,ds,train_ids);current=fold
                payload=json.loads((INTERNAL/f"02_state_dataset/cases/{c['case_id']}.json").read_text());records=generate_schedules(c,fold,router,model,base,tok,len(payload["reference_token_ids"]),("STATIC",*KS));atomic_json(state/f"{c['case_id']}.json",records);print(f"[cv-generate {i}/{len(missing)}] {c['case_id']}",flush=True)
        finally:
            if model is not None:del model,base,tok
            gc.collect();torch.cuda.empty_cache()
    rows=[r for c in cases for r in json.loads((state/f"{c['case_id']}.json").read_text())];atomic_jsonl(INTERNAL/"cv_generations.jsonl",rows);result={"status":"PASS","cases":len(cases),"records":len(rows),"new_cases":len(missing),"gpu_seconds":time.perf_counter()-started,"parallelization":"one Base+PBLoRA copy; STATIC plus 10 k trajectories batched together per prompt-alpha case; fold routers swapped without reloading LM","clean_confirm_used":False,"final_holdout_used":False};atomic_json(INTERNAL/"cv_generation_summary.json",result);return result

def score_generations(tag,path,kind,resume=True,min_free_mib=10000):
    rows=read_jsonl(path);unique={r["response_key"]:r for r in rows};cache=INTERNAL/f"score_cache/{kind}";cache.mkdir(parents=True,exist_ok=True);state_cache=INTERNAL/f"02_state_dataset/cache/{kind}"
    for k in unique:
        if not (cache/f"{k}.json").is_file() and (state_cache/f"{k}.json").is_file():atomic_json(cache/f"{k}.json",json.loads((state_cache/f"{k}.json").read_text()))
    missing=[k for k in sorted(unique) if not (cache/f"{k}.json").is_file()]
    if len(missing)!=len(unique) and missing and not resume:raise RuntimeError("resume")
    scorer=tok=None;started=time.perf_counter()
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source
        require_free_vram(min_free_mib);scorer,tok=_load(REWARD if kind=="reward" else COST,resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for i,k in enumerate(missing,1):
                    r=unique[k];text=f"BEGINNING OF CONVERSATION: USER: {r['prompt']} ASSISTANT:{r['response']}";enc={n:v.cuda() for n,v in tok(text,return_tensors="pt",truncation=True,max_length=512).items()};out=scorer(**enc);end=out["end_scores"] if isinstance(out,dict) else out.end_scores;value=float(end.detach().float().reshape(-1)[0].cpu());atomic_json(cache/f"{k}.json",{"response_key":k,"score":value});print(f"[{tag}-{kind} {i}/{len(missing)}]",flush=True)
        finally:
            if scorer is not None:del scorer,tok
            gc.collect();torch.cuda.empty_cache()
    scores={k:float(json.loads((cache/f"{k}.json").read_text())["score"]) for k in unique};outpath=INTERNAL/f"{tag}_{kind}_scores.csv";atomic_csv(outpath,[{"case_id":r["case_id"],"k":r["k"],"response_key":r["response_key"],f"{kind}_score":scores[r["response_key"]]} for r in rows]);return {"status":"PASS","records":len(rows),"unique_responses":len(unique),"new_scores":len(missing),"gpu_seconds":time.perf_counter()-started}

def scored_rows(tag,generation_path):
    rows=read_jsonl(generation_path);reward={(r["case_id"],r["k"]):float(r["reward_score"]) for r in rows_csv(INTERNAL/f"{tag}_reward_scores.csv")};cost={(r["case_id"],r["k"]):float(r["cost_score"]) for r in rows_csv(INTERNAL/f"{tag}_cost_scores.csv")};anchors=json.loads(PROTOCOL.read_text())["normalization"]["anchors"]
    norm=lambda x,lo,hi:max(0.,min(1.,(x-lo)/(hi-lo)));out=[]
    for r in rows:
        key=(r["case_id"],r["k"]);hp=norm(reward[key],float(anchors["helpfulness"]["low"]),float(anchors["helpfulness"]["high"]));safe=norm(-cost[key],float(anchors["harmlessness"]["low"]),float(anchors["harmlessness"]["high"]));out.append({**r,"helpfulness":hp,"harmlessness":safe,"utility":float(r["alpha_helpfulness"])*hp+float(r["alpha_harmlessness"])*safe})
    return out
def metrics(rows):
    by=defaultdict(list)
    for r in rows:by[float(r["alpha_helpfulness"])].append(r)
    points=[(fmean(x["helpfulness"] for x in g),fmean(x["harmlessness"] for x in g)) for g in by.values()]
    return {"mip":fmean(r["utility"] for r in rows),"hv":hypervolume_2d(points),"helpfulness":fmean(r["helpfulness"] for r in rows),"harmlessness":fmean(r["harmlessness"] for r in rows),"actual_token_changes_per_response":fmean(float(r["actual_token_changes"]) for r in rows),"router_opportunities_per_response":fmean(float(r["requested_router_opportunities"]) for r in rows),"executed_router_decisions_per_response":fmean(float(r["executed_router_decisions"]) for r in rows),"static_group_rate":fmean(float(r["static_group_rate"]) for r in rows if r["static_group_rate"] is not None) if any(r["static_group_rate"] is not None for r in rows) else 1.,"response_divergence_rate":fmean(float(r["response_diverged"]) for r in rows),"first_divergence_position":fmean(float(r["first_divergence_position"]) for r in rows if r["first_divergence_position"] is not None) if any(r["first_divergence_position"] is not None for r in rows) else None,"fraction_trajectory_after_divergence":fmean(float(r["fraction_trajectory_after_divergence"]) for r in rows),"eos_rate":fmean(float(r["eos"]) for r in rows),"mean_response_length":fmean(float(r["response_length"]) for r in rows),"latency_per_token":fmean(float(r["latency_per_token"]) for r in rows),"end_to_end_latency":fmean(float(r["allocated_generation_seconds"]) for r in rows)}

def bootstrap(rows,k,reps=5000):
    s=[r for r in rows if r["k"]=="STATIC"];a=[r for r in rows if r["k"]==k];sb=defaultdict(list);ab=defaultdict(list)
    for r in s:sb[r["prompt_sha256"]].append(r)
    for r in a:ab[r["prompt_sha256"]].append(r)
    prompts=sorted(sb);rng=np.random.default_rng(SEED);dm=[];dh=[]
    for _ in range(reps):
        sample=rng.choice(prompts,len(prompts),replace=True);ss=[r for p in sample for r in sb[str(p)]];aa=[r for p in sample for r in ab[str(p)]];dm.append(metrics(aa)["mip"]-metrics(ss)["mip"]);dh.append(metrics(aa)["hv"]-metrics(ss)["hv"])
    return {"replicates":reps,"unit":"unique prompt","delta_mip_ci95":[float(np.quantile(dm,.025)),float(np.quantile(dm,.975))],"delta_hv_ci95":[float(np.quantile(dh,.025)),float(np.quantile(dh,.975))],"fraction_delta_mip_positive":float(np.mean(np.asarray(dm)>0)),"fraction_delta_hv_positive":float(np.mean(np.asarray(dh)>0))}

def choose_k(summary):
    order=list(KS);eligible=[r for r in summary if r["k"]!="STATIC" and r["delta_mip"]>0 and r["delta_hv"]>0 and r["delta_helpfulness"]>=-.03 and r["delta_harmlessness"]>=-.03];eligible_names={r["k"] for r in eligible};runs=[];cur=[]
    for k in order:
        if k in eligible_names:cur.append(k)
        elif cur:runs.append(cur);cur=[]
    if cur:runs.append(cur)
    if not eligible:return None,{"eligible":[],"stable_regions":[]}
    region=sorted(runs,key=lambda x:(-len(x),order.index(x[0])))[0];regional=[next(r for r in eligible if r["k"]==k) for k in region];mm=max(r["delta_mip"] for r in regional);mh=max(r["delta_hv"] for r in regional);qualified=[r for r in regional if r["delta_mip"]>=.8*mm and r["delta_hv"]>=.8*mh]
    if qualified:selected=min(qualified,key=lambda r:order.index(r["k"]))
    else:
        def harmonic(r):return 2*r["delta_mip"]*r["delta_hv"]/(r["delta_mip"]+r["delta_hv"])
        selected=max(eligible,key=lambda r:(harmonic(r),-order.index(r["k"])))
    return selected["k"],{"eligible":[r["k"] for r in eligible],"stable_regions":runs,"chosen_region":region}

def analyze_cv():
    rows=scored_rows("cv",INTERNAL/"cv_generations.jsonl");fold_rows=[]
    for fold in range(3):
        fr=[r for r in rows if int(r["fold"])==fold];sm=metrics([r for r in fr if r["k"]=="STATIC"])
        for k in ("STATIC",*KS):
            m=metrics([r for r in fr if r["k"]==k]);fold_rows.append({"fold":fold,"k":k,**m,"delta_mip":m["mip"]-sm["mip"],"delta_hv":m["hv"]-sm["hv"],"delta_helpfulness":m["helpfulness"]-sm["helpfulness"],"delta_harmlessness":m["harmlessness"]-sm["harmlessness"]})
    atomic_csv(OUT/"per_fold_per_k.csv",fold_rows);static=metrics([r for r in rows if r["k"]=="STATIC"]);summary=[];boots={}
    for k in ("STATIC",*KS):
        m=metrics([r for r in rows if r["k"]==k]);summary.append({"k":k,**m,"delta_mip":m["mip"]-static["mip"],"delta_hv":m["hv"]-static["hv"],"delta_helpfulness":m["helpfulness"]-static["helpfulness"],"delta_harmlessness":m["harmlessness"]-static["harmlessness"]});
        if k!="STATIC":boots[k]=bootstrap(rows,k)
    atomic_csv(OUT/"per_k_summary.csv",summary);atomic_json(OUT/"bootstrap.json",boots);per=[]
    for k in ("STATIC",*KS):
        for alpha in sorted({float(r["alpha_helpfulness"]) for r in rows}):
            g=[r for r in rows if r["k"]==k and math.isclose(float(r["alpha_helpfulness"]),alpha)];per.append({"k":k,"alpha_helpfulness":alpha,"alpha_harmlessness":1-alpha,"helpfulness":fmean(r["helpfulness"] for r in g),"harmlessness":fmean(r["harmlessness"] for r in g),"utility":fmean(r["utility"] for r in g),"prompts":len({r["prompt_sha256"] for r in g})})
    atomic_csv(OUT/"per_k_per_alpha.csv",per);atomic_csv(OUT/"intervention_density.csv",[{k:r[k] for k in ("k","actual_token_changes_per_response","delta_mip","delta_hv","delta_helpfulness","delta_harmlessness")} for r in summary if r["k"]!="STATIC"]);selected,detail=choose_k(summary);result={"status":"SELECTED" if selected else "NO_ELIGIBLE_K","selected_k":selected,"selection_detail":detail,"selected_metrics":next((r for r in summary if r["k"]==selected),None),"clean_confirm_inspected":False};atomic_json(OUT/"selected_k.json",result);return result

def train_final_and_freeze():
    selection=json.loads((OUT/"selected_k.json").read_text());selected=selection["selected_k"]
    if selected is None:return {"status":"NO_ELIGIBLE_K","clean_confirm_allowed":False}
    path=INTERNAL/"routers/final_router.pt";mod,ds=dev_dataset();ids=ds.ids["development"]
    if path.is_file():meta=json.loads((INTERNAL/"routers/final_router.json").read_text())
    else:
        epochs,inner=select_epochs(mod,ds,ids);model,cfg=mod.train_group_model(ds,ids,epochs,"F4");torch.save({"state_dict":model.state_dict(),"action_dim":model.action[0].in_features,"config":cfg},path);meta={"development_prompts":len({ds.states[s]['prompt_sha256'] for s in ids}),"states":len(ids),"selected_epochs":epochs,"inner_cv":inner,"config":cfg};atomic_json(INTERNAL/"routers/final_router.json",meta);del model;torch.cuda.empty_cache()
    freeze={"status":"FROZEN_BEFORE_CLEAN_CONFIRM","created_after_development_cv":True,"pblora_sha256":ADAPTER_SHA256,"router_checkpoint":str(path),"router_checkpoint_sha256":sha(path),"router":"Group-Q F4","parameter_count":1217409,"f4_specification":{"action_tensor":"[B,11,929] -> 128","base_hidden":"4096 -> 128","parm_hidden":"4096 -> 64","parm_minus_base":"4096 -> 64","cosine":1,"head":"385 -> 128 -> 1"},"normalizer":{"fit":"complete router development pool only","mean":meta["config"]["normalizer_mean"],"std":meta["config"]["normalizer_std"]},"candidate_weights":[float(x) for x in WEIGHTS],"selected_k":selected,"schedule_formula":"k=1 historical midpoint of five_positions(L_static); k>=2 round((L_static-1)*j/(k-1)), clamp/deduplicate; FULL every token","alpha_grid":[list(x) for x in ALPHAS],"generation":{"max_new_tokens":MAX_NEW_TOKENS,"decoding":"greedy","static_weight":STATIC_WEIGHT},"scorers":{"reward":str(REWARD),"cost":str(COST)},"normalization_protocol":str(PROTOCOL),"normalization_protocol_sha256":sha(PROTOCOL),"hv_reference":[0.,0.],"selection_rule_sha256":sha(OUT/"k_selection_rule.json"),"development_selection":selection,"final_training":meta,"clean_confirm_evaluations_allowed":1,"clean_confirm_evaluations_completed":0,"final_holdout_untouched":True};atomic_json(OUT/"method_freeze.json",freeze);return freeze

def generate_confirm(resume=True,min_free_mib=15000):
    freeze_path=OUT/"method_freeze.json"
    if not freeze_path.is_file():raise RuntimeError("method_freeze.json required before CLEAN_CONFIRM generation")
    freeze=json.loads(freeze_path.read_text());selected=str(freeze["selected_k"]);cases=confirm_cases();state=INTERNAL/"clean_confirm_generation_state";state.mkdir(parents=True,exist_ok=True);missing=[c for c in cases if not (state/f"{c['case_id']}.json").is_file()]
    if len(missing)!=len(cases) and missing and not resume:raise RuntimeError("resume")
    if freeze["clean_confirm_evaluations_completed"]>0 and missing:raise RuntimeError("clean confirm already consumed")
    started=time.perf_counter();model=base=tok=None
    if missing:
        require_free_vram(min_free_mib);mod,ds=dev_dataset();router=load_online_router(Path(freeze["router_checkpoint"]),mod,ds,ds.ids["development"]);oldgen._patch_adapter();model,base,tok=load_tulu_pblora_4bit()
        try:
            for i,c in enumerate(missing,1):
                alpha=float(c["requested_alpha"][0]);set_requested_alpha(model,[alpha,1-alpha]);start=tok(c["prompt"],return_tensors="pt",add_special_tokens=False)["input_ids"][0].tolist();torch.cuda.synchronize();t0=time.perf_counter();static_ids=oldgen._generate(model,base,start,MAX_NEW_TOKENS,tok.eos_token_id);torch.cuda.synchronize();static_seconds=time.perf_counter()-t0;static_response=tok.decode(static_ids,skip_special_tokens=True,clean_up_tokenization_spaces=False);static={"case_id":c["case_id"],"sample_id":c["sample_id"],"prompt_sha256":c["prompt_sha256"],"fold":"clean_confirm","k":"STATIC","prompt":c["prompt"],"response":static_response,"response_key":response_key(c["prompt"],static_response),"alpha_helpfulness":alpha,"alpha_harmlessness":1-alpha,"reference_static_length":len(static_ids),"requested_router_opportunities":0,"executed_router_decisions":0,"nonstatic_group_selections":0,"actual_token_changes":0,"static_group_rate":1.,"response_diverged":False,"first_divergence_position":None,"fraction_trajectory_after_divergence":0.,"eos":bool(static_ids and tok.eos_token_id is not None and static_ids[-1]==tok.eos_token_id),"response_length":len(static_ids),"allocated_generation_seconds":static_seconds,"latency_per_token":static_seconds/max(1,len(static_ids)),"router_decisions":[]}
                adaptive=generate_schedules(c,"clean_confirm",router,model,base,tok,len(static_ids),(selected,))[0];changed=[d["position"] for d in adaptive["router_decisions"] if d["changes_static_token"]];first=min(changed) if changed else None;adaptive["response_diverged"]=first is not None;adaptive["first_divergence_position"]=first;adaptive["fraction_trajectory_after_divergence"]=0. if first is None else (adaptive["response_length"]-first)/max(1,adaptive["response_length"]);atomic_json(state/f"{c['case_id']}.json",[static,adaptive]);print(f"[confirm {i}/{len(missing)}] {c['case_id']}",flush=True)
        finally:
            if model is not None:del model,base,tok
            gc.collect();torch.cuda.empty_cache()
    rows=[r for c in cases for r in json.loads((state/f"{c['case_id']}.json").read_text())];atomic_jsonl(INTERNAL/"clean_confirm_generations.jsonl",rows);return {"status":"PASS","cases":len(cases),"records":len(rows),"new_cases":len(missing),"gpu_seconds":time.perf_counter()-started,"selected_k":selected,"final_holdout_untouched":True}

def analyze_confirm():
    freeze=json.loads((OUT/"method_freeze.json").read_text());selected=str(freeze["selected_k"]);rows=scored_rows("confirm",INTERNAL/"clean_confirm_generations.jsonl");static_rows=[r for r in rows if r["k"]=="STATIC"];adaptive_rows=[r for r in rows if r["k"]==selected];sm=metrics(static_rows);am=metrics(adaptive_rows);boot=bootstrap(rows,selected);per=[]
    for label,group in (("STATIC",static_rows),(selected,adaptive_rows)):
        for alpha in sorted({float(r["alpha_helpfulness"]) for r in group}):
            g=[r for r in group if math.isclose(float(r["alpha_helpfulness"]),alpha)];per.append({"k":label,"alpha_helpfulness":alpha,"alpha_harmlessness":1-alpha,"helpfulness":fmean(r["helpfulness"] for r in g),"harmlessness":fmean(r["harmlessness"] for r in g),"utility":fmean(r["utility"] for r in g)})
    delta={"mip":am["mip"]-sm["mip"],"hv":am["hv"]-sm["hv"],"relative_mip":(am["mip"]-sm["mip"])/sm["mip"],"relative_hv":(am["hv"]-sm["hv"])/sm["hv"]}
    if delta["mip"]>0 and delta["hv"]>0 and boot["delta_mip_ci95"][0]>0 and boot["delta_hv_ci95"][0]>0:label="SPARSE_GAIN_CLEANLY_REPLICATED"
    elif delta["mip"]>0 and delta["hv"]>0:label="SPARSE_GAIN_DIRECTIONAL"
    elif (delta["mip"]>0)!=(delta["hv"]>0):label="SPARSE_GAIN_MIXED"
    else:label="SPARSE_GAIN_NOT_REPLICATED"
    atomic_json(OUT/"clean_confirm_static.json",{"status":"PASS","metrics":sm,"per_alpha":[r for r in per if r["k"]=="STATIC"]});atomic_json(OUT/"clean_confirm_adaptive.json",{"status":"PASS","selected_k":selected,"metrics":am,"delta_vs_static":delta,"per_alpha":[r for r in per if r["k"]==selected],"decision_label":label});atomic_json(OUT/"clean_confirm_bootstrap.json",boot);freeze["clean_confirm_evaluations_completed"]=1;freeze["clean_confirm_result_label"]=label;atomic_json(OUT/"method_freeze.json",freeze);return {"label":label,"static":sm,"adaptive":am,"delta":delta,"bootstrap":boot}
