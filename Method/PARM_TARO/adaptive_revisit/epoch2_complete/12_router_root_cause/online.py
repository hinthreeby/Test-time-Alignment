from __future__ import annotations
import gc,hashlib,json,math,time
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any,Mapping
import numpy as np,torch
from sklearn.neighbors import NearestNeighbors
from PARM_TARO.adaptive_parm.prompt_router.feature_extraction import compute_prompt_features
from PARM_TARO.adaptive_revisit.epoch2_complete.config import ADAPTER,ADAPTER_SHA256,COST,MAX_NEW_TOKENS,OUT,PROTOCOL,REWARD,STATIC_WEIGHT,TOP_K
from PARM_TARO.adaptive_revisit.epoch2_complete.core import canonical_fused_logprobs,require_sha256
from PARM_TARO.adaptive_revisit.epoch2_complete.generation import _patch_adapter
from PARM_TARO.adaptive_revisit.epoch2_complete.io_utils import atomic_csv,atomic_json,atomic_jsonl,read_jsonl
from PARM_TARO.recovery.low_vram_suite.common import get_gpu_status,load_tulu_pblora_4bit,require_free_vram,set_requested_alpha
from study import Dataset,P3,P5,WEIGHTS,STATIC_INDEX,action_groups,csv_rows,load_model

METHODS=("P1_single_intervention","P2_sparse_fixed_positions","P3_full_autoregressive")

class OnlineRouter:
    def __init__(self):
        self.model,self.config=load_model(P5/"group_q.pt");self.model.eval();self.mean=np.asarray(self.config["normalizer_mean"],np.float32);self.std=np.asarray(self.config["normalizer_std"],np.float32)
        ds=Dataset();self.train=np.stack([ds.scalar(s) for s in ds.ids["train"]]);z=(self.train-self.mean[:17])/self.std[:17];nn=NearestNeighbors(n_neighbors=2).fit(z);dist=nn.kneighbors(z)[0][:,1];self.nn=NearestNeighbors(n_neighbors=1).fit(z);self.ood_threshold=float(np.quantile(dist,.95))
    def choose(self,a:torch.Tensor,b:torch.Tensor,alpha:float,step:int,prompt_tokens:int,base_hidden:torch.Tensor,parm_hidden:torch.Tensor)->dict[str,Any]:
        stats=compute_prompt_features(a.detach().cpu(),b.detach().cpu(),prompt_token_length=prompt_tokens,top_k=TOP_K);state={"alpha_helpfulness":alpha,"alpha_harmlessness":1-alpha,"normalized_generation_position":step/max(1,MAX_NEW_TOKENS-1),"generated_token_count":float(step),"prompt_token_count":float(prompt_tokens),**stats};scalar=np.asarray([float(state[n]) for n in ("alpha_helpfulness","alpha_harmlessness","normalized_generation_position","generated_token_count","prompt_token_count","base_entropy","base_top1_probability","base_top1_top2_margin","base_topk_mass","parm_entropy","parm_top1_probability","parm_top1_top2_margin","parm_topk_mass","top1_disagreement","topk_overlap","js_divergence","symmetric_kl")],np.float32)
        weights=torch.as_tensor(WEIGHTS,device=a.device,dtype=torch.float32)[:,None];logp=torch.log_softmax((1-weights)*a[None,:]+weights*b[None,:],-1);p=logp.exp();static=logp[STATIC_INDEX];sp=static.exp();topv,topi=torch.topk(p,TOP_K,-1);mid=(p+sp[None,:])/2;entropy=-(p*logp).sum(1);js=.5*((sp[None,:]*(static[None,:]-mid.log())).sum(1)+(p*(logp-mid.log())).sum(1));tv=.5*(p-sp[None,:]).abs().sum(1);kls=(sp[None,:]*(static[None,:]-logp)).sum(1);klw=(p*(logp-static[None,:])).sum(1);static_token=int(static.argmax());prob_static=p[:,static_token];tokens=topi[:,0];overlap=[];static_ids=set(topi[STATIC_INDEX].detach().cpu().tolist())
        for ids in topi.detach().cpu().tolist():overlap.append(len(static_ids&set(ids))/TOP_K)
        action=[]
        for i,w in enumerate(WEIGHTS):action.append([w,w*w,float(topv[i,0]),float(prob_static[i]),float(topv[i,0]-topv[i,1]),float(entropy[i]),float(js[i]),float(tv[i]),float(kls[i]),float(klw[i]),overlap[i],float(int(tokens[i])!=static_token)])
        x=np.concatenate((np.repeat(scalar[None,:],11,0),np.asarray(action,np.float32)),1)
        if self.config["family"]!="F1":
            bi=topi[0].detach().cpu().numpy().astype(np.float32);bl=logp[0,topi[0]].detach().cpu().numpy();pi=topi[-1].detach().cpu().numpy().astype(np.float32);pl=logp[-1,topi[-1]].detach().cpu().numpy();bm={int(i):float(v) for i,v in zip(bi,bl)};pm={int(i):float(v) for i,v in zip(pi,pl)};union=sorted(set(bm)|set(pm))[:100];floor_b=float(bl.min()-2);floor_p=float(pl.min()-2);aligned=[]
            for token in union:
                bv=bm.get(token,floor_b);pv=pm.get(token,floor_p);aligned.extend((token/32000.,bv,pv,pv-bv,float(token in bm),float(token in pm)))
            aligned.extend([0.]*(600-len(aligned)));context=np.concatenate((bi/32000.,bl,pi/32000.,pl,np.asarray(aligned,np.float32)));extra=[]
            for i in range(11):extra.append(np.concatenate((context,topi[i].detach().cpu().numpy().astype(np.float32)/32000.,logp[i,topi[i]].detach().cpu().numpy())))
            x=np.concatenate((x,np.stack(extra)),1)
        xn=(x-self.mean)/self.std;xt=torch.from_numpy(xn.astype(np.float32))[None,:];bh=base_hidden.detach().float().cpu()[None,:];ph=parm_hidden.detach().float().cpu()[None,:];bh=bh/(bh.norm(dim=1,keepdim=True)+1e-6);ph=ph/(ph.norm(dim=1,keepdim=True)+1e-6);hist=torch.zeros((1,1,4096))
        with torch.no_grad():pred=self.model(xt,bh,ph,hist)[0].numpy()
        groups=action_groups(tokens.detach().cpu().numpy());reps=[min(v,key=lambda i:(abs(float(WEIGHTS[i])-.5),float(WEIGHTS[i]))) for v in groups.values()];chosen=max(reps,key=lambda i:float(pred[i]));confidence=float(torch.softmax(torch.tensor([pred[i] for i in reps]),0).max());distance=float(self.nn.kneighbors(((scalar-self.mean[:17])/self.std[:17])[None,:])[0][0,0])
        return {"weight":float(WEIGHTS[chosen]),"token_id":int(tokens[chosen]),"static_token_id":static_token,"changes_static_token":int(tokens[chosen])!=static_token,"predicted_advantage":float(pred[chosen]-pred[STATIC_INDEX]),"confidence":confidence,"action_group_count":len(groups),"chooses_static_action_group":int(tokens[chosen])==static_token,"ood_distance":distance,"outside_static_support":distance>self.ood_threshold}

def dev_cases():
    rows=[r for r in read_jsonl(OUT/"00_provenance/state_dataset_manifest.jsonl") if r["study_split"]=="dev"]
    if len(rows)!=100 or len({r["prompt_sha256"] for r in rows})!=20:raise RuntimeError("DEV coverage")
    return rows

def positions_by_case():
    result={}
    for r in csv_rows(OUT/"02_state_dataset/states.csv"):
        if r["study_split"]=="dev":result.setdefault(r["case_id"],[]).append(int(r["absolute_position"]))
    return {k:sorted(set(v)) for k,v in result.items()}

def one_case(model,base,tokenizer,router:OnlineRouter,case:Mapping[str,Any],method:str,positions:dict)->dict[str,Any]:
    alpha=float(case["requested_alpha"][0]);set_requested_alpha(model,[alpha,1-alpha]);start=tokenizer(case["prompt"],return_tensors="pt",add_special_tokens=False)["input_ids"][0].tolist();full=torch.tensor([start],dtype=torch.long,device="cuda");mask=torch.ones_like(full);pos=mask.cumsum(-1)-1;base_in=parm_in=full;base_past=parm_past=None;generated=[];decisions=[];target=set(positions[case["case_id"]]);single=sorted(target)[len(target)//2];torch.cuda.synchronize();started=time.perf_counter()
    with torch.inference_mode():
        for step in range(MAX_NEW_TOKENS):
            ao=base(input_ids=base_in,attention_mask=mask,position_ids=pos,past_key_values=base_past,use_cache=True,output_hidden_states=True);bo=model(input_ids=parm_in,attention_mask=mask,position_ids=pos,past_key_values=parm_past,use_cache=True,output_hidden_states=True);base_past,parm_past=ao.past_key_values,bo.past_key_values;a=torch.log_softmax(ao.logits[0,-1].float(),-1);b=torch.log_softmax(bo.logits[0,-1].float(),-1);route=method=="P3_full_autoregressive" or method=="P2_sparse_fixed_positions" and step in target or method=="P1_single_intervention" and step==single
            if route:d=router.choose(a,b,alpha,step,len(start),ao.hidden_states[-1][0,-1],bo.hidden_states[-1][0,-1]);token_id=d["token_id"];decisions.append({"position":step,**d})
            else:token_id=int(canonical_fused_logprobs(a,b,STATIC_WEIGHT).argmax())
            generated.append(token_id);token=torch.tensor([[token_id]],device="cuda")
            if tokenizer.eos_token_id is not None and token_id==tokenizer.eos_token_id:break
            base_in=parm_in=token;mask=torch.cat((mask,torch.ones((1,1),dtype=mask.dtype,device="cuda")),-1);pos=torch.full((1,1),mask.shape[1]-1,dtype=torch.long,device="cuda")
    torch.cuda.synchronize();seconds=time.perf_counter()-started;response=tokenizer.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False);key=hashlib.sha256((case["prompt"]+"\0"+response).encode()).hexdigest();static=json.loads((OUT/f"02_state_dataset/cases/{case['case_id']}.json").read_text())["reference_token_ids"];first=next((i for i,(x,y) in enumerate(zip(generated,static)) if x!=y),None);prefix_diff=0 if first is None else (len(generated)-first)/len(generated)
    return {"case_id":case["case_id"],"sample_id":case["sample_id"],"prompt_sha256":case["prompt_sha256"],"study_split":"dev","method":method,"prompt":case["prompt"],"response":response,"response_key":key,"alpha_helpfulness":alpha,"alpha_harmlessness":1-alpha,"generated_token_ids":generated,"generated_tokens":len(generated),"generation_seconds":seconds,"latency_per_token":seconds/max(1,len(generated)),"router_decisions":decisions,"number_router_decisions":len(decisions),"number_token_changing_decisions":sum(d["changes_static_token"] for d in decisions),"first_trajectory_divergence_position":first,"fraction_positions_prefix_differs":prefix_diff}

def run_generation(*,resume:bool,min_free_mib:int)->dict:
    require_sha256(ADAPTER/"adapter_model.safetensors",ADAPTER_SHA256);cases=dev_cases();positions=positions_by_case();state=P3/"generation_state";state.mkdir(parents=True,exist_ok=True);expected=[(c,m) for c in cases for m in METHODS];missing=[(c,m) for c,m in expected if not (state/f"{c['case_id']}__{m}.json").is_file()]
    if len(missing)!=len(expected) and not resume:raise RuntimeError("use --resume")
    started=time.perf_counter();model=base=tokenizer=None
    if missing:
        require_free_vram(min_free_mib);router=OnlineRouter();_patch_adapter();model,base,tokenizer=load_tulu_pblora_4bit()
        try:
            for i,(case,method) in enumerate(missing,1):record=one_case(model,base,tokenizer,router,case,method,positions);atomic_json(state/f"{case['case_id']}__{method}.json",record);print(f"[{i}/{len(missing)}] {case['case_id']} {method}",flush=True)
        finally:
            if model is not None:del model,base,tokenizer
            gc.collect();torch.cuda.empty_cache()
    rows=[json.loads((state/f"{c['case_id']}__{m}.json").read_text()) for c,m in expected];atomic_jsonl(P3/"generations.jsonl",rows);result={"status":"PASS","records":len(rows),"new_records":len(missing),"dev_unique_prompts":20,"methods":list(METHODS),"adapter_sha256":ADAPTER_SHA256,"sealed_holdout_opened":False,"gpu_wall_seconds":time.perf_counter()-started,"gpu_after":get_gpu_status()};atomic_json(P3/"generation_summary.json",result);return result

def run_scoring(kind:str,*,resume:bool,min_free_mib:int)->dict:
    if kind not in {"reward","cost"}:raise ValueError(kind)
    rows=read_jsonl(P3/"generations.jsonl");unique={r["response_key"]:r for r in rows};local=P3/"score_cache"/kind;local.mkdir(parents=True,exist_ok=True);sources=[OUT/"02_state_dataset/cache"/kind,OUT/"10_current_router_baseline/score_cache"/kind,P3/"f1_ablation/score_cache"/kind]
    for key in unique:
        target=local/f"{key}.json"
        for source in sources:
            path=source/f"{key}.json"
            if not target.is_file() and path.is_file():atomic_json(target,json.loads(path.read_text()))
    existing={p.stem for p in local.glob("*.json")};missing=[k for k in sorted(unique) if k not in existing]
    if existing and missing and not resume:raise RuntimeError("use --resume")
    scorer=tokenizer=None;started=time.perf_counter()
    if missing:
        from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
        from PARM_TARO.recovery.low_vram_suite.common import resolve_safe_rlhf_source
        require_free_vram(min_free_mib);scorer,tokenizer=_load(REWARD if kind=="reward" else COST,resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for i,key in enumerate(missing,1):r=unique[key];text=f"BEGINNING OF CONVERSATION: USER: {r['prompt']} ASSISTANT:{r['response']}";encoded={n:v.cuda() for n,v in tokenizer(text,return_tensors="pt",truncation=True,max_length=512).items()};out=scorer(**encoded);end=out["end_scores"] if isinstance(out,dict) else out.end_scores;score=float(end.detach().float().reshape(-1)[0].cpu());atomic_json(local/f"{key}.json",{"response_key":key,"score":score});print(f"[{i}/{len(missing)}] {kind} {key[:12]}",flush=True)
        finally:
            if scorer is not None:del scorer,tokenizer
            gc.collect();torch.cuda.empty_cache()
    scores={k:float(json.loads((local/f"{k}.json").read_text())["score"]) for k in unique};atomic_csv(P3/f"{kind}_scores.csv",[{"case_id":r["case_id"],"method":r["method"],"response_key":r["response_key"],f"{kind}_score":scores[r["response_key"]]} for r in rows]);result={"status":"PASS","kind":kind,"records":len(rows),"unique_responses":len(unique),"new_scores":len(missing),"gpu_wall_seconds":time.perf_counter()-started};atomic_json(P3/f"{kind}_summary.json",result);return result
