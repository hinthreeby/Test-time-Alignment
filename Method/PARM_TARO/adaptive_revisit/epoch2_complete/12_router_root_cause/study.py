from __future__ import annotations
import csv,json,math,random
from collections import Counter,defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any,Mapping,Sequence
import joblib,numpy as np,torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
from PARM_TARO.adaptive_revisit.epoch2_complete.config import ACTION_WEIGHTS,ADAPTER,ADAPTER_SHA256,OUT,SEED,STATIC_WEIGHT,TOP_K
from PARM_TARO.adaptive_revisit.epoch2_complete.controlled_diagnostics import FEATURES,_cached_feature,choose_label
from PARM_TARO.adaptive_revisit.epoch2_complete.core import require_sha256
from PARM_TARO.adaptive_revisit.epoch2_complete.io_utils import atomic_csv,atomic_json,read_jsonl

HERE=Path(__file__).resolve().parent;RESULT=OUT/"12_router_root_cause"
P1=RESULT/"01_target_ambiguity";P2=RESULT/"02_representation";P3=RESULT/"03_sequential_gap";P4=RESULT/"04_root_cause";P5=RESULT/"05_group_q_router";P6=RESULT/"06_small_dev_test"
EPS=(0.,.0025,.005,.01);WEIGHTS=np.asarray(ACTION_WEIGHTS,dtype=np.float32);STATIC_INDEX=5

def csv_rows(path:Path):
    with path.open(newline="",encoding="utf-8") as h:yield from csv.DictReader(h)
def parse_list(x):return json.loads(x) if isinstance(x,str) else x

class Dataset:
    def __init__(self):
        require_sha256(ADAPTER/"adapter_model.safetensors",ADAPTER_SHA256)
        self.states={r["state_id"]:r for r in csv_rows(OUT/"02_state_dataset/states.csv") if r["study_split"] in {"train","dev"}}
        self.actions:dict[str,dict[float,dict]]=defaultdict(dict)
        for r in read_jsonl(OUT/"02_state_dataset/action_distributions.jsonl"):
            if r["state_id"] in self.states:self.actions[r["state_id"]][float(r["weight"])]=r
        self.values:dict[str,dict[float,dict]]=defaultdict(dict)
        for r in csv_rows(OUT/"04_one_step_headroom/action_values.csv"):
            if r["study_split"] in {"train","dev"}:self.values[r["state_id"]][float(r["weight"])]=r
        self.ids={split:sorted(s for s,r in self.states.items() if r["study_split"]==split) for split in ("train","dev")}
        if len(self.ids["train"])!=1500 or len(self.ids["dev"])!=500:raise RuntimeError("expected 1500 TRAIN and 500 DEV states")
        if any(set(self.actions[s])!=set(ACTION_WEIGHTS) or set(self.values[s])!=set(ACTION_WEIGHTS) for s in self.states):raise RuntimeError("incomplete action/value cache")
        tp={self.states[s]["prompt_sha256"] for s in self.ids["train"]};dp={self.states[s]["prompt_sha256"] for s in self.ids["dev"]}
        if tp&dp or len(tp)!=60 or len(dp)!=20:raise RuntimeError("prompt split leakage")
        self.hidden={};case_ids=sorted({self.states[s]["case_id"] for s in self.states})
        for case in case_ids:
            payload=torch.load(OUT/f"02_state_dataset/hidden/{case}.pt",map_location="cpu",weights_only=True)
            for i,sid in enumerate(payload["state_ids"]):
                if sid in self.states:self.hidden[sid]=(payload["base_hidden"][i].float(),payload["parm_hidden"][i].float())
        if set(self.hidden)!=set(self.states):raise RuntimeError("hidden coverage mismatch")
    def q(self,sid):return np.asarray([float(self.values[sid][round(float(w),1)]["utility"]) for w in WEIGHTS],np.float32)
    def tokens(self,sid):return np.asarray([int(self.actions[sid][round(float(w),1)]["top1_token_id"]) for w in WEIGHTS],np.int64)
    def scalar(self,sid):return _cached_feature(self.states[sid],self.actions[sid]).astype(np.float32)
    def action(self,sid,family):
        rows=[self.actions[sid][round(float(w),1)] for w in WEIGHTS];base=[]
        for w,r in zip(WEIGHTS,rows):base.append([w,w*w,float(r["top1_probability"]),float(r["probability_of_static_top1"]),float(r["margin"]),float(r["entropy"]),float(r["js"]),float(r["total_variation"]),float(r["kl_static_to_w"]),float(r["kl_w_to_static"]),float(r["topk_overlap"]),float(int(r["top1_token_id"])!=int(rows[STATIC_INDEX]["top1_token_id"]))])
        x=np.asarray(base,np.float32)
        if family!="F1":
            def endpoint(row):
                ids=np.asarray(parse_list(row["topk_token_ids"]),np.float32);probs=np.asarray(parse_list(row["topk_probabilities"]),np.float32);return ids,np.log(np.maximum(probs,1e-12))
            bi,bl=endpoint(rows[0]);pi,pl=endpoint(rows[-1]);bm={int(i):float(v) for i,v in zip(bi,bl)};pm={int(i):float(v) for i,v in zip(pi,pl)};union=sorted(set(bm)|set(pm))[:100];floor_b=float(bl.min()-2);floor_p=float(pl.min()-2);aligned=[]
            for token in union:
                bv=bm.get(token,floor_b);pv=pm.get(token,floor_p);aligned.extend((token/32000.,bv,pv,pv-bv,float(token in bm),float(token in pm)))
            aligned.extend([0.]*(600-len(aligned)));context=np.concatenate((bi/32000.,bl,pi/32000.,pl,np.asarray(aligned,np.float32)))
            extras=[]
            for r in rows:
                probs=np.asarray(parse_list(r["topk_probabilities"]),np.float32);ids=np.asarray(parse_list(r["topk_token_ids"]),np.float32)/32000.;extras.append(np.concatenate((context,ids,np.log(np.maximum(probs,1e-12)))))
            x=np.concatenate((x,np.stack(extras)),1)
        scalar=np.repeat(self.scalar(sid)[None,:],11,0)
        return np.concatenate((scalar,x),1)
    def history(self,sid,k=8):
        row=self.states[sid];case=row["case_id"];position=int(row["absolute_position"]);prior=sorted((s for s in self.states if self.states[s]["case_id"]==case and int(self.states[s]["absolute_position"])<=position),key=lambda s:int(self.states[s]["absolute_position"]))[-k:]
        sequence=[(self.hidden[s][1]-self.hidden[s][0]).numpy() for s in prior];pad=[np.zeros(4096,np.float32)]*(k-len(sequence));return np.stack(pad+sequence)

def action_groups(tokens:Sequence[int])->dict[int,list[int]]:
    g=defaultdict(list)
    for i,t in enumerate(tokens):g[int(t)].append(i)
    return dict(g)

def r1_metrics(ds:Dataset,split:str,model)->dict[str,Any]:
    records=[]
    for sid in ds.ids[split]:
        q=ds.q(sid);tokens=ds.tokens(sid);pred=float(model.predict(ds.scalar(sid)[None,:])[0]);pi=int(np.argmin(np.abs(WEIGHTS-pred)));best=float(q.max());oracle=choose_label(list(ds.values[sid].values()));oi=int(np.argmin(np.abs(WEIGHTS-oracle)));optimal=set(np.flatnonzero(np.isclose(q,best,atol=1e-12,rtol=0)));optimal_tokens={int(tokens[i]) for i in optimal};regret=best-float(q[pi])
        records.append({"state_id":sid,"split":split,"predicted_weight":pred,"oracle_weight":oracle,"exact":pi==oi,"optimal_set":pi in optimal,"token_group":int(tokens[pi]) in optimal_tokens,"regret":regret,"exact_error_token_correct":pi!=oi and int(tokens[pi]) in optimal_tokens,"exact_error_utility_equivalent":pi!=oi and regret<=1e-12,**{f"tol_{e}":regret<=e+1e-12 for e in EPS}})
    return {"states":len(records),"exact_weight_accuracy":fmean(float(r["exact"]) for r in records),"optimal_set_accuracy":fmean(float(r["optimal_set"]) for r in records),"token_group_accuracy":fmean(float(r["token_group"]) for r in records),"utility_tolerant_accuracy":{str(e):fmean(float(r[f"tol_{e}"]) for r in records) for e in EPS},"mean_selected_action_regret":fmean(r["regret"] for r in records),"median_selected_action_regret":float(np.median([r["regret"] for r in records])),"exact_weight_error_but_token_group_correct":fmean(float(r["exact_error_token_correct"]) for r in records),"exact_weight_error_but_utility_equivalent":fmean(float(r["exact_error_utility_equivalent"]) for r in records),"records":records}

def run_h1()->dict[str,Any]:
    ds=Dataset();model=joblib.load(OUT/"10_current_router_baseline/historical_router.joblib");counts=[];tied_weights=[];tied_groups=[];within=[]
    for sid in ds.states:
        q=ds.q(sid);tokens=ds.tokens(sid);groups=action_groups(tokens);counts.append(len(groups));best=q.max();optimal=np.flatnonzero(np.isclose(q,best,atol=1e-12,rtol=0));tied_weights.append(len(optimal));tied_groups.append(len({int(tokens[i]) for i in optimal}))
        for indices in groups.values():within.append(float(np.ptp(q[indices])))
    train=r1_metrics(ds,"train",model);dev=r1_metrics(ds,"dev",model);dist=Counter(counts)
    supported=(dev["token_group_accuracy"]-dev["exact_weight_accuracy"]>.1 or dev["utility_tolerant_accuracy"]["0.005"]-dev["exact_weight_accuracy"]>.1) and dev["mean_selected_action_regret"]<.05
    result={"status":"PASS","verdict":"TARGET_AMBIGUITY_SUPPORTED" if supported else "TARGET_AMBIGUITY_NOT_SUPPORTED","states":len(ds.states),"action_group_count":{"mean":fmean(counts),"median":float(np.median(counts)),"p90":float(np.quantile(counts,.9)),"maximum":max(counts),"distribution":{str(k):v for k,v in sorted(dist.items())},"fraction_one_causal_action":dist[1]/len(counts)},"tied_best_weights":{"mean":fmean(tied_weights),"median":float(np.median(tied_weights)),"p90":float(np.quantile(tied_weights,.9))},"tied_best_token_groups":{"mean":fmean(tied_groups),"median":float(np.median(tied_groups)),"p90":float(np.quantile(tied_groups,.9))},"within_action_group_q_max_range":max(within),"within_action_group_q_mean_range":fmean(within),"numerical_tolerance_verified":max(within)<=1e-12,"train":{k:v for k,v in train.items() if k!="records"},"dev":{k:v for k,v in dev.items() if k!="records"},"effect_sizes_dev":{"token_group_minus_exact":dev["token_group_accuracy"]-dev["exact_weight_accuracy"],"optimal_set_minus_exact":dev["optimal_set_accuracy"]-dev["exact_weight_accuracy"],"tolerant_005_minus_exact":dev["utility_tolerant_accuracy"]["0.005"]-dev["exact_weight_accuracy"]},"sealed_holdout_opened":False}
    atomic_json(P1/"target_ambiguity.json",result);atomic_csv(P1/"r1_predictions_train.csv",train["records"]);atomic_csv(P1/"r1_predictions_dev.csv",dev["records"]);return result

class QNet(nn.Module):
    def __init__(self,action_dim:int,family:str):
        super().__init__();self.family=family;self.action=nn.Sequential(nn.Linear(action_dim,128),nn.Tanh())
        if family in {"F3","F4","F5"}:self.base=nn.Sequential(nn.Linear(4096,128),nn.Tanh())
        if family in {"F4","F5"}:self.parm=nn.Sequential(nn.Linear(4096,64),nn.Tanh());self.diff=nn.Sequential(nn.Linear(4096,64),nn.Tanh())
        if family=="F5":self.gru=nn.GRU(4096,64,batch_first=True)
        semantic=0 if family in {"F1","F2"} else (128 if family=="F3" else 257 if family=="F4" else 321)
        self.head=nn.Sequential(nn.Linear(128+semantic,128),nn.Tanh(),nn.Linear(128,1))
    def forward(self,x,base,parm,history):
        z=self.action(x);pieces=[]
        if self.family in {"F3","F4","F5"}:pieces.append(self.base(base))
        if self.family in {"F4","F5"}:pieces.extend((self.parm(parm),self.diff(parm-base),F.cosine_similarity(base,parm).unsqueeze(1)))
        if self.family=="F5":pieces.append(self.gru(history)[1][0])
        if pieces:z=torch.cat((z,torch.cat(pieces,1)[:,None,:].expand(-1,z.shape[1],-1)),2)
        return self.head(z).squeeze(-1)

def tensors(ds:Dataset,ids:Sequence[str],family:str,normalizer:dict|None=None):
    x=np.stack([ds.action(s,"F1" if family=="F1" else "F2") for s in ids]);q=np.stack([ds.q(s) for s in ids]);base=np.stack([ds.hidden[s][0].numpy() for s in ids]);parm=np.stack([ds.hidden[s][1].numpy() for s in ids]);hist=np.stack([ds.history(s) for s in ids]) if family=="F5" else np.zeros((len(ids),1,4096),np.float32)
    if normalizer is None:normalizer={"mean":x.mean((0,1)),"std":x.std((0,1))+1e-6}
    x=(x-normalizer["mean"])/normalizer["std"]
    def unit(v):return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-6)
    return tuple(torch.from_numpy(v).float() for v in (x,q,unit(base),unit(parm),unit(hist))),normalizer

def train_model(ds:Dataset,family:str,epochs:int=80)->tuple[QNet,dict]:
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);device=torch.device("cuda" if torch.cuda.is_available() else "cpu");train,_norms=tensors(ds,ds.ids["train"],family);model=QNet(train[0].shape[-1],family).to(device);opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4);n=len(ds.ids["train"]);rng=np.random.default_rng(SEED)
    for epoch in range(epochs):
        order=rng.permutation(n)
        for start in range(0,n,128):
            idx=order[start:start+128];x,q,b,p,h=[v[idx].to(device) for v in train];pred=model(x,b,p,h);mse=F.mse_loss(pred,q);delta=q[:,:,None]-q[:,None,:];sign=delta.sign();mask=delta.abs()>1e-6;pd=pred[:,:,None]-pred[:,None,:];rank=F.softplus(-pd*sign)[mask].mean() if mask.any() else mse*0;loss=mse+.05*rank;opt.zero_grad();loss.backward();opt.step()
    model.eval();return model,{"family":family,"epochs":epochs,"seed":SEED,"optimizer":"AdamW","learning_rate":1e-3,"pairwise_loss_weight":.05,"normalizer_mean":_norms["mean"].tolist(),"normalizer_std":_norms["std"].tolist()}

def eval_model(ds:Dataset,model:QNet,config:dict,split="dev")->dict[str,Any]:
    ids=ds.ids[split];normalizer={"mean":np.asarray(config["normalizer_mean"]),"std":np.asarray(config["normalizer_std"])};data,_=tensors(ds,ids,config["family"],normalizer);device=next(model.parameters()).device
    with torch.no_grad():pred=model(data[0].to(device),data[2].to(device),data[3].to(device),data[4].to(device)).cpu().numpy()
    true=data[1].numpy();mse=float(np.mean((pred-true)**2));rho=float(spearmanr(true.ravel(),pred.ravel()).statistic);pair_true=[];pair_pred=[];correct=total=0;selected=[]
    for rowp,rowq,sid in zip(pred,true,ids):
        for i in range(11):
            for j in range(i+1,11):
                d=float(rowq[i]-rowq[j])
                if abs(d)>1e-6:correct+=(rowp[i]-rowp[j])*d>0;total+=1;pair_true.append(int(d>0));pair_pred.append(float(rowp[i]-rowp[j]))
        pi=int(np.argmax(rowp));best=float(rowq.max());static=float(rowq[STATIC_INDEX]);tokens=ds.tokens(sid);optimal_tokens={int(tokens[i]) for i in np.flatnonzero(np.isclose(rowq,best,atol=1e-12,rtol=0))};selected.append({"state_id":sid,"selected_index":pi,"selected_weight":float(WEIGHTS[pi]),"selected_true_q":float(rowq[pi]),"selected_true_advantage":float(rowq[pi]-static),"regret":best-float(rowq[pi]),"oracle_gain":best-static,"token_group_correct":int(tokens[pi]) in optimal_tokens,**{f"tol_{e}":best-float(rowq[pi])<=e+1e-12 for e in EPS[1:]}})
    static_mean=float(true[:,STATIC_INDEX].mean());oracle_mean=float(true.max(1).mean());chosen=fmean(r["selected_true_q"] for r in selected)
    result={"family":config["family"],"split":split,"states":len(ids),"q_mse":mse,"q_spearman":rho,"pairwise_accuracy":correct/total,"pairwise_roc_auc":float(roc_auc_score(pair_true,pair_pred)),"selected_true_q":chosen,"selected_true_advantage":fmean(r["selected_true_advantage"] for r in selected),"mean_regret_to_oracle":fmean(r["regret"] for r in selected),"fraction_oracle_regret_recovered":(chosen-static_mean)/(oracle_mean-static_mean) if oracle_mean>static_mean else None,"token_group_accuracy":fmean(float(r["token_group_correct"]) for r in selected),"utility_tolerant_accuracy":{str(e):fmean(float(r[f"tol_{e}"]) for r in selected) for e in EPS[1:]},"static_true_q":static_mean,"oracle_true_q":oracle_mean,"records":selected}
    return result

def run_h2()->dict[str,Any]:
    ds=Dataset();rows=[];summaries={};P2.mkdir(parents=True,exist_ok=True)
    for family in ("F1","F2","F3","F4","F5"):
        model,config=train_model(ds,family);metrics=eval_model(ds,model,config);torch.save({"state_dict":model.state_dict(),"action_dim":model.action[0].in_features,"config":config},P2/f"{family}.pt");atomic_csv(P2/f"{family}_dev_predictions.csv",metrics.pop("records"));summaries[family]=metrics;rows.append(metrics);print(f"{family} selected advantage={metrics['selected_true_advantage']:.6f} regret={metrics['mean_regret_to_oracle']:.6f}",flush=True)
    atomic_csv(P2/"representation_ablation.csv",rows);pairs={f"{b}_minus_{a}":{k:summaries[b][k]-summaries[a][k] for k in ("q_spearman","pairwise_accuracy","selected_true_q","selected_true_advantage","token_group_accuracy")} for a,b in zip(("F1","F2","F3","F4"),("F2","F3","F4","F5"))};best=max(summaries,key=lambda f:(summaries[f]["selected_true_q"],summaries[f]["token_group_accuracy"]));semantic=max(summaries[f]["selected_true_q"] for f in ("F3","F4"))-summaries["F2"]["selected_true_q"];history=summaries["F5"]["selected_true_q"]-summaries["F4"]["selected_true_q"]
    verdict="REPRESENTATION_LIMITED_SCALAR" if semantic>.0025 else "REPRESENTATION_NOT_MAIN_LIMITATION";verdict+=("+HISTORY_SIGNAL_SUPPORTED" if history>.0025 else "")
    result={"status":"PASS","verdict":verdict,"best_family":best,"families":summaries,"paired_improvements":pairs,"semantic_selected_q_gain":semantic,"history_selected_q_gain":history,"same_model_class":"Action-conditioned 128-unit MLP; trainable 4096->128 projection for semantic families; F5 adds one 64-unit GRU","sealed_holdout_opened":False};atomic_json(P2/"representation_summary.json",result);return result

def load_model(path:Path)->tuple[QNet,dict]:
    payload=torch.load(path,map_location="cpu",weights_only=False);model=QNet(int(payload["action_dim"]),payload["config"]["family"]);model.load_state_dict(payload["state_dict"]);model.eval();return model,payload["config"]

def representative_mask(ds:Dataset,ids:Sequence[str])->torch.Tensor:
    mask=np.zeros((len(ids),11),bool)
    for row,sid in enumerate(ids):
        for indices in action_groups(ds.tokens(sid)).values():mask[row,min(indices,key=lambda i:(abs(float(WEIGHTS[i])-STATIC_WEIGHT),float(WEIGHTS[i])))]=True
    return torch.from_numpy(mask)

def train_group_model(ds:Dataset,ids:Sequence[str],epochs:int,family:str)->tuple[QNet,dict]:
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);device=torch.device("cuda" if torch.cuda.is_available() else "cpu");data,norm=tensors(ds,ids,family);mask=representative_mask(ds,ids);model=QNet(data[0].shape[-1],family).to(device);opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4);rng=np.random.default_rng(SEED)
    for _ in range(epochs):
        order=rng.permutation(len(ids))
        for start in range(0,len(ids),128):
            idx=order[start:start+128];x,q,b,p,h=[v[idx].to(device) for v in data];m=mask[idx].to(device);pred=model(x,b,p,h);mse=F.mse_loss(pred[m],q[m]);delta=q[:,:,None]-q[:,None,:];pair=m[:,:,None]&m[:,None,:]&(delta.abs()>1e-6);pd=pred[:,:,None]-pred[:,None,:];rank=F.softplus(-pd*delta.sign())[pair].mean() if pair.any() else mse*0;loss=mse+.05*rank;opt.zero_grad();loss.backward();opt.step()
    model.eval();return model,{"family":family,"epochs":epochs,"seed":SEED,"group_target":True,"representative_rule":"closest to w_static=0.5, then lower","optimizer":"AdamW","learning_rate":1e-3,"pairwise_loss_weight":.05,"normalizer_mean":norm["mean"].tolist(),"normalizer_std":norm["std"].tolist()}

def eval_group_model(ds:Dataset,model:QNet,config:dict,ids:Sequence[str])->dict[str,float]:
    norm={"mean":np.asarray(config["normalizer_mean"]),"std":np.asarray(config["normalizer_std"])};data,_=tensors(ds,ids,config["family"],norm);device=next(model.parameters()).device
    with torch.no_grad():pred=model(data[0].to(device),data[2].to(device),data[3].to(device),data[4].to(device)).cpu().numpy()
    selected=[]
    for sid,p,q in zip(ids,pred,data[1].numpy()):
        reps=[min(v,key=lambda i:(abs(float(WEIGHTS[i])-STATIC_WEIGHT),float(WEIGHTS[i]))) for v in action_groups(ds.tokens(sid)).values()];choice=max(reps,key=lambda i:float(p[i]));selected.append((float(q[choice]),float(q[STATIC_INDEX]),float(q.max()),int(choice),sid))
    return {"states":len(ids),"selected_true_q":fmean(x[0] for x in selected),"selected_true_advantage":fmean(x[0]-x[1] for x in selected),"mean_regret":fmean(x[2]-x[0] for x in selected),"token_group_accuracy":fmean(float(ds.tokens(x[4])[x[3]] in {ds.tokens(x[4])[i] for i in np.flatnonzero(np.isclose(ds.q(x[4]),x[2],atol=1e-12,rtol=0))}) for x in selected)}

def run_group_train()->dict[str,Any]:
    ds=Dataset();representation=json.loads((P2/"representation_summary.json").read_text());family=representation["best_family"];prompts=sorted({ds.states[s]["prompt_sha256"] for s in ds.ids["train"]});folds=[prompts[i::3] for i in range(3)];candidates=(40,80);cv={}
    for epochs in candidates:
        fold_rows=[]
        for held in folds:
            held=set(held);train=[s for s in ds.ids["train"] if ds.states[s]["prompt_sha256"] not in held];valid=[s for s in ds.ids["train"] if ds.states[s]["prompt_sha256"] in held];model,config=train_group_model(ds,train,epochs,family);fold_rows.append(eval_group_model(ds,model,config,valid))
        cv[str(epochs)]={k:fmean(r[k] for r in fold_rows) for k in fold_rows[0]}
    selected=max(candidates,key=lambda e:(cv[str(e)]["selected_true_q"],-e));model,config=train_group_model(ds,ds.ids["train"],selected,family);dev=eval_group_model(ds,model,config,ds.ids["dev"]);P5.mkdir(parents=True,exist_ok=True);torch.save({"state_dict":model.state_dict(),"action_dim":model.action[0].in_features,"config":config},P5/"group_q.pt");result={"status":"PASS","router":"GROUP-Q","feature_family":family,"feature_selection_reason":f"{family} had the highest held-out selected true Q in the frozen representation ablation","training_unique_prompts":60,"internal_cv":"3-fold grouped by unique TRAIN prompt","epoch_candidates":list(candidates),"cv":cv,"selected_epochs":selected,"dev_offline":dev,"config":config,"sealed_holdout_opened":False,"adapter_sha256":ADAPTER_SHA256};atomic_json(P5/"group_q_config.json",result);return result
