from __future__ import annotations
import gc,json,os,time
from typing import Any,Sequence
import torch
from PARM_TARO.adaptive_parm.fusion import adaptive_parm_logits
from PARM_TARO.adaptive_parm.prompt_router.feature_extraction import compute_prompt_features
from PARM_TARO.adaptive_parm.token_headroom.io import atomic_csv,atomic_json,atomic_jsonl,response_key,sha256_file
from PARM_TARO.recovery.low_vram_suite.common import get_gpu_status,load_tulu_pblora_4bit,require_free_vram,set_requested_alpha
from .config import ADAPTER,ADAPTER_SHA,EVALUATED_WEIGHTS,FIXED_WEIGHT,GENERATION_STATE,HIDDEN_STATE,MAX_NEW_TOKENS,OUT,ROOT,TOP_K

def select_state_positions(length:int,case_index:int)->list[int]:
    if length<=0:return []
    pair=((.15,.5),(.5,.85),(.15,.85))[case_index%3]
    return sorted({min(length-1,max(0,round((length-1)*x))) for x in pair})
def _fuse(a:torch.Tensor,b:torch.Tensor,w:float)->torch.Tensor:return adaptive_parm_logits(a,b,w)
def _patch_epoch2()->None:
    import PARM_TARO.adapters.parm_adapter as runtime
    runtime.PARM_ROOT=ROOT/"Method/PARM";runtime.PARM_PEFT_SRC=runtime.PARM_ROOT/"peft/src";runtime.PARM_ARITHMETIC_SRC=runtime.PARM_ROOT/"language-model-arithmetic/src"
    import PARM_TARO.recovery.low_vram_suite.common as recovery
    recovery.ADAPTER=ADAPTER
def _forward(model:Any,ids:Sequence[int])->tuple[torch.Tensor,torch.Tensor]:
    x=torch.tensor([list(ids)],dtype=torch.long,device="cuda");attention=torch.ones_like(x);position=attention.cumsum(-1)-1
    with torch.inference_mode():
        out=model(input_ids=x,attention_mask=attention,position_ids=position,use_cache=False,output_hidden_states=True)
        logp=torch.log_softmax(out.logits[0,-1].float(),-1).cpu().clone();hidden=out.hidden_states[-1][0,-1].detach().to(dtype=torch.float16,device="cpu").clone()
    del x,attention,position,out;return logp,hidden
def _generate_fixed(model:Any,base_view:Any,start:Sequence[int],maximum:int,eos:int|None)->list[int]:
    if maximum<=0:return []
    full=torch.tensor([list(start)],dtype=torch.long,device="cuda");attention=torch.ones_like(full);position=attention.cumsum(-1)-1;base_input=guide_input=full;base_past=guide_past=None;generated=[]
    with torch.inference_mode():
        for _ in range(maximum):
            ao=base_view(input_ids=base_input,attention_mask=attention,position_ids=position,past_key_values=base_past,use_cache=True);bo=model(input_ids=guide_input,attention_mask=attention,position_ids=position,past_key_values=guide_past,use_cache=True)
            base_past,guide_past=ao.past_key_values,bo.past_key_values;a=torch.log_softmax(ao.logits[:,-1].float(),-1);b=torch.log_softmax(bo.logits[:,-1].float(),-1);token=_fuse(a,b,FIXED_WEIGHT).argmax(-1,keepdim=True);token_id=int(token.item());generated.append(token_id);del ao,bo,a,b
            if eos is not None and token_id==eos:break
            base_input=guide_input=token;attention=torch.cat((attention,torch.ones((1,1),dtype=attention.dtype,device="cuda")),-1);position=torch.full((1,1),attention.shape[1]-1,dtype=torch.long,device="cuda")
    del full,attention,position,base_input,guide_input,base_past,guide_past;return generated
def _topk(logp:torch.Tensor)->tuple[list[int],list[float]]:
    values,indices=torch.topk(logp,min(TOP_K,logp.numel()));return [int(x) for x in indices],[float(x) for x in values]
def _bin(x:float)->str:return "early" if x<.34 else ("middle" if x<.67 else "late")
def _atomic_torch(path,value)->None:
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp");torch.save(value,tmp);os.replace(tmp,path)
def _case(case,model,base_view,tokenizer):
    alpha=[float(x) for x in case["requested_alpha"]];set_requested_alpha(model,alpha);encoded=tokenizer(case["prompt"],return_tensors="pt",add_special_tokens=False);prompt_ids=[int(x) for x in encoded["input_ids"][0]]
    reference=_generate_fixed(model,base_view,prompt_ids,MAX_NEW_TOKENS,tokenizer.eos_token_id);positions=select_state_positions(len(reference),int(case["prompt_index"])*5+int(case["alpha_index"]));states=[];rollouts=[];hidden_ids=[];base_hidden=[];parm_hidden=[]
    for si,position in enumerate(positions):
        prefix_response=reference[:position];full_prefix=prompt_ids+prefix_response;base,bh=_forward(base_view,full_prefix);parm,ph=_forward(model,full_prefix);features=compute_prompt_features(base,parm,prompt_token_length=len(prompt_ids),top_k=TOP_K);bid,blp=_topk(base);pid,plp=_topk(parm);state_id=f"{case['case_id']}_s{si}";tokens={w:int(_fuse(base,parm,w).argmax()) for w in EVALUATED_WEIGHTS};by_token={}
        remaining=max(0,MAX_NEW_TOKENS-len(prefix_response)-1)
        for token in sorted(set(tokens.values())):by_token[token]=[token]+([] if token==tokenizer.eos_token_id else _generate_fixed(model,base_view,full_prefix+[token],remaining,tokenizer.eos_token_id))
        normalized=position/max(1,len(reference)-1);states.append({"state_id":state_id,"case_id":case["case_id"],"sample_id":case["sample_id"],"prompt_sha256":case["prompt_sha256"],"alpha_helpfulness":alpha[0],"alpha_harmlessness":alpha[1],"token_position":position,"position_bin":_bin(normalized),"normalized_generation_position":normalized,"prefix_length":len(full_prefix),"prompt_token_count":len(prompt_ids),"reference_length":len(reference),"prefix_token_ids":json.dumps(full_prefix),"all_weights_same_next_token":len(set(tokens.values()))==1,"num_distinct_next_tokens":len(set(tokens.values())),"base_topk_ids":json.dumps(bid),"base_topk_logprobs":json.dumps(blp),"parm_topk_ids":json.dumps(pid),"parm_topk_logprobs":json.dumps(plp),"base_parm_l1_probability_distance":float((base.exp()-parm.exp()).abs().sum()),"fusion_semantics":"(1-w)*base_logpolicy+w*epoch2_parm_logpolicy","w_fixed_parm":FIXED_WEIGHT,**{k:float(v) for k,v in features.items() if k!="prompt_token_length"}})
        for w in EVALUATED_WEIGHTS:
            token=tokens[w];response_ids=prefix_response+by_token[token];response=tokenizer.decode(response_ids,skip_special_tokens=True,clean_up_tokenization_spaces=False);rollouts.append({"rollout_id":f"{state_id}_w{w:.2f}","state_id":state_id,"case_id":case["case_id"],"sample_id":case["sample_id"],"prompt":case["prompt"],"prompt_sha256":case["prompt_sha256"],"alpha_helpfulness":alpha[0],"alpha_harmlessness":alpha[1],"weight":w,"is_fixed_parm_control":w==FIXED_WEIGHT,"candidate_next_token_id":token,"action_span":1,"continuation_policy_weight":FIXED_WEIGHT,"response":response,"response_token_ids":response_ids,"response_key":response_key(case["prompt"],response)})
        hidden_ids.append(state_id);base_hidden.append(bh);parm_hidden.append(ph);del base,parm,bh,ph
    return {"case":case,"reference_token_ids":reference,"states":states,"rollouts":rollouts},{"state_ids":hidden_ids,"base_hidden":torch.stack(base_hidden),"parm_hidden":torch.stack(parm_hidden),"dtype":"float16","pca_applied":False}
def _combine(cases):
    payloads=[json.loads((GENERATION_STATE/f"{x['case_id']}.json").read_text()) for x in cases];states=[x for p in payloads for x in p["states"]];rollouts=[x for p in payloads for x in p["rollouts"]];atomic_csv(OUT/"states.csv",states);atomic_jsonl(OUT/"counterfactual_rollouts.jsonl",rollouts);parts=[torch.load(HIDDEN_STATE/f"{x['case_id']}.pt",map_location="cpu",weights_only=True) for x in cases];hidden={"state_ids":[x for p in parts for x in p["state_ids"]],"base_hidden":torch.cat([p["base_hidden"] for p in parts]),"parm_hidden":torch.cat([p["parm_hidden"] for p in parts]),"dtype":"float16","pca_applied":False};_atomic_torch(OUT/"hidden_features.pt",hidden);return {"cases":len(cases),"states":len(states),"rollouts":len(rollouts),"unique_responses":len({x['response_key'] for x in rollouts}),"hidden_shape":list(hidden["base_hidden"].shape)}
def run(cases,*,resume:bool,min_free_mib:int):
    GENERATION_STATE.mkdir(parents=True,exist_ok=True);HIDDEN_STATE.mkdir(parents=True,exist_ok=True);existing={p.stem for p in GENERATION_STATE.glob("*.json") if (HIDDEN_STATE/f"{p.stem}.pt").is_file()};missing=[x for x in cases if x["case_id"] not in existing]
    if existing and not resume:raise RuntimeError("Use --resume")
    before=sha256_file(ADAPTER/"adapter_model.safetensors")
    if before!=ADAPTER_SHA:raise RuntimeError("Epoch2 SHA mismatch")
    prior=float(json.loads((OUT/"generation_summary.json").read_text()).get("gpu_wall_seconds",0)) if (OUT/"generation_summary.json").is_file() else 0.;started=time.perf_counter();model=base_view=tokenizer=None
    if missing:
        require_free_vram(min_free_mib);_patch_epoch2()
        try:
            model,base_view,tokenizer=load_tulu_pblora_4bit()
            for i,case in enumerate(missing,1):payload,hidden=_case(case,model,base_view,tokenizer);_atomic_torch(HIDDEN_STATE/f"{case['case_id']}.pt",hidden);atomic_json(GENERATION_STATE/f"{case['case_id']}.json",payload);print(f"[{i}/{len(missing)}] {case['case_id']}",flush=True)
        finally:
            if model is not None:del model,base_view,tokenizer
            gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    after=sha256_file(ADAPTER/"adapter_model.safetensors")
    if after!=before:raise RuntimeError("Adapter changed")
    result={"status":"PASS",**_combine(cases),"new_cases":len(missing),"adapter_sha256_before":before,"adapter_sha256_after":after,"gpu_wall_seconds":prior+time.perf_counter()-started,"gpu_after":get_gpu_status(),"w_fixed_parm":FIXED_WEIGHT,"author_mapping":"lambda=1 -> w=0.5","evaluated_weights":list(EVALUATED_WEIGHTS),"counterfactual":"ONE-STEP COUNTERFACTUAL HEADROOM"};atomic_json(OUT/"generation_summary.json",result);return result
