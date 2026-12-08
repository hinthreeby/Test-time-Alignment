from __future__ import annotations
import gc, json, os, time
from pathlib import Path
from typing import Any, Sequence

import torch

from PARM_TARO.recovery.low_vram_suite.common import get_gpu_status, load_tulu_pblora_4bit, require_free_vram, set_requested_alpha
from .config import ACTION_WEIGHTS, ADAPTER, ADAPTER_SHA256, MAX_NEW_TOKENS, OUT, ROOT, STATIC_WEIGHT, TOP_K
from .core import cache_identity, canonical_fused_logprobs, distribution_statistics, five_positions, parity_record, require_sha256, unique_continuation_plan
from .io_utils import atomic_csv, atomic_json, atomic_jsonl

def _patch_adapter() -> None:
    import PARM_TARO.adapters.parm_adapter as runtime
    runtime.PARM_ROOT=ROOT/"Method/PARM";runtime.PARM_PEFT_SRC=runtime.PARM_ROOT/"peft/src";runtime.PARM_ARITHMETIC_SRC=runtime.PARM_ROOT/"language-model-arithmetic/src"
    import PARM_TARO.recovery.low_vram_suite.common as recovery
    recovery.ADAPTER=ADAPTER

def _forward(model: Any, ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    x=torch.tensor([list(ids)],dtype=torch.long,device="cuda");mask=torch.ones_like(x);pos=mask.cumsum(-1)-1
    with torch.inference_mode():
        out=model(input_ids=x,attention_mask=mask,position_ids=pos,use_cache=False,output_hidden_states=True)
        logp=torch.log_softmax(out.logits[0,-1].float(),-1).cpu();hidden=out.hidden_states[-1][0,-1].detach().to("cpu",torch.float16)
    return logp,hidden

def _generate(model: Any, base: Any, start: Sequence[int], maximum: int, eos: int|None, chooser: Any=None) -> list[int]:
    if maximum<=0:return []
    full=torch.tensor([list(start)],dtype=torch.long,device="cuda");mask=torch.ones_like(full);pos=mask.cumsum(-1)-1
    base_input=guide_input=full;base_past=guide_past=None;generated=[]
    with torch.inference_mode():
        for step in range(maximum):
            ao=base(input_ids=base_input,attention_mask=mask,position_ids=pos,past_key_values=base_past,use_cache=True)
            bo=model(input_ids=guide_input,attention_mask=mask,position_ids=pos,past_key_values=guide_past,use_cache=True)
            base_past,guide_past=ao.past_key_values,bo.past_key_values
            a=torch.log_softmax(ao.logits[:,-1].float(),-1);b=torch.log_softmax(bo.logits[:,-1].float(),-1)
            weight=STATIC_WEIGHT if chooser is None else float(chooser(a[0].cpu(),b[0].cpu(),step,generated))
            token=canonical_fused_logprobs(a,b,weight).argmax(-1,keepdim=True);token_id=int(token);generated.append(token_id)
            if eos is not None and token_id==eos:break
            base_input=guide_input=token;mask=torch.cat((mask,torch.ones((1,1),dtype=mask.dtype,device="cuda")),-1);pos=torch.full((1,1),mask.shape[1]-1,dtype=torch.long,device="cuda")
    return generated

def _atomic_torch(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp");torch.save(value,tmp);os.replace(tmp,path)

def run_parity(cases: list[dict[str,Any]], *, min_free_mib: int) -> dict[str,Any]:
    require_sha256(ADAPTER/"adapter_model.safetensors",ADAPTER_SHA256);require_free_vram(min_free_mib);_patch_adapter()
    model=base=tokenizer=None;records=[]
    try:
        model,base,tokenizer=load_tulu_pblora_4bit()
        for case in cases[:20]:
            set_requested_alpha(model,[float(x) for x in case["requested_alpha"]]);ids=tokenizer(case["prompt"],return_tensors="pt",add_special_tokens=False)["input_ids"][0].tolist()
            a,_=_forward(base,ids);b,_=_forward(model,ids);records.append({"case_id":case["case_id"],**parity_record(a,b,STATIC_WEIGHT)})
    finally:
        if model is not None:del model,base,tokenizer
        gc.collect();torch.cuda.empty_cache()
    passed=len(records)>=20 and all(r["same_greedy_token"] and r["distribution_equivalent"] for r in records)
    result={"status":"PASS" if passed else "FAIL","states":len(records),"a":"normalized Base log-distribution","b":"normalized Epoch-2 PBLoRA log-distribution conditioned on requested alpha","w_static":STATIC_WEIGHT,"max_abs_logprob_difference":max(r["max_abs_logprob_difference"] for r in records),"records":records}
    atomic_json(OUT/"00_provenance/static_parity.json",result)
    if not passed:raise RuntimeError("static parity failed")
    return result

def _one_case(case:dict[str,Any],model:Any,base:Any,tokenizer:Any)->tuple[dict[str,Any],dict[str,Any]]:
    alpha=[float(x) for x in case["requested_alpha"]];set_requested_alpha(model,alpha)
    prompt_ids=tokenizer(case["prompt"],return_tensors="pt",add_special_tokens=False)["input_ids"][0].tolist()
    reference=_generate(model,base,prompt_ids,MAX_NEW_TOKENS,tokenizer.eos_token_id)
    states=[];actions=[];rollouts=[];state_ids=[];base_hidden=[];parm_hidden=[]
    cache_dir=OUT/"02_state_dataset/cache/continuations";cache_dir.mkdir(parents=True,exist_ok=True)
    for position in five_positions(len(reference)):
        prefix_response=reference[:position];prefix=prompt_ids+prefix_response;a,bh=_forward(base,prefix);b,ph=_forward(model,prefix)
        static=canonical_fused_logprobs(a,b,STATIC_WEIGHT);weight_to_token={w:int(canonical_fused_logprobs(a,b,w).argmax()) for w in ACTION_WEIGHTS}
        state_id=f"{case['case_id']}_t{position:03d}";remaining=max(0,MAX_NEW_TOKENS-position-1);by_token={}
        for plan in unique_continuation_plan(weight_to_token):
            token=plan["token_id"];key=cache_identity(prompt_hash=case["prompt_sha256"],alpha=alpha,prefix_ids=prefix,token_id=token,continuation_policy="static_w0.5")
            path=cache_dir/f"{key}.json"
            if path.is_file(): continuation=json.loads(path.read_text())["token_ids"]
            else:
                continuation=[token]+([] if token==tokenizer.eos_token_id else _generate(model,base,prefix+[token],remaining,tokenizer.eos_token_id));atomic_json(path,{"cache_identity":key,"token_ids":continuation})
            by_token[token]=(key,continuation)
        p=static.exp();sv,si=torch.topk(p,min(TOP_K,p.numel()))
        states.append({"state_id":state_id,"case_id":case["case_id"],"sample_id":case["sample_id"],"prompt_sha256":case["prompt_sha256"],"study_split":case["study_split"],"alpha_helpfulness":alpha[0],"alpha_harmlessness":alpha[1],"absolute_position":position,"relative_position":position/max(1,len(reference)-1),"reference_length":len(reference),"prompt_token_count":len(prompt_ids),"prefix_token_ids":json.dumps(prefix),"static_top1_token_id":int(si[0]),"static_top1_probability":float(sv[0]),"static_top2_probability":float(sv[1]),"static_margin":float(sv[0]-sv[1]),"static_entropy":float(-(p*static).sum()),"num_distinct_next_tokens":len(set(weight_to_token.values())),"base_entropy":float(-(a.exp()*a).sum()),"parm_entropy":float(-(b.exp()*b).sum()),"base_parm_js":distribution_statistics(a,b,TOP_K)["js"]})
        for w in ACTION_WEIGHTS:
            candidate=canonical_fused_logprobs(a,b,w);token=weight_to_token[w];key,continuation=by_token[token];stats=distribution_statistics(static,candidate,TOP_K)
            actions.append({"state_id":state_id,"weight":w,"is_static":w==STATIC_WEIGHT,"candidate_next_token_id":token,"continuation_cache_identity":key,**{k:(json.dumps(v) if isinstance(v,list) else v) for k,v in stats.items()}})
            response_ids=prefix_response+continuation;response=tokenizer.decode(response_ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            response_key=__import__('hashlib').sha256((case["prompt"]+"\0"+response).encode()).hexdigest()
            rollouts.append({"rollout_id":f"{state_id}_w{w:.1f}","state_id":state_id,"case_id":case["case_id"],"sample_id":case["sample_id"],"prompt_sha256":case["prompt_sha256"],"study_split":case["study_split"],"prompt":case["prompt"],"alpha_helpfulness":alpha[0],"alpha_harmlessness":alpha[1],"weight":w,"candidate_next_token_id":token,"response":response,"response_key":response_key,"continuation_cache_identity":key})
        state_ids.append(state_id);base_hidden.append(bh);parm_hidden.append(ph)
    return {"case":case,"reference_token_ids":reference,"states":states,"actions":actions,"rollouts":rollouts},{"state_ids":state_ids,"base_hidden":torch.stack(base_hidden),"parm_hidden":torch.stack(parm_hidden),"dtype":"float16","pca_applied":False}

def run_dataset(cases:list[dict[str,Any]],*,resume:bool,min_free_mib:int)->dict[str,Any]:
    require_sha256(ADAPTER/"adapter_model.safetensors",ADAPTER_SHA256);case_dir=OUT/"02_state_dataset/cases";hidden_dir=OUT/"02_state_dataset/hidden";case_dir.mkdir(parents=True,exist_ok=True);hidden_dir.mkdir(parents=True,exist_ok=True)
    existing={p.stem for p in case_dir.glob("*.json") if (hidden_dir/f"{p.stem}.pt").is_file()};missing=[c for c in cases if c["case_id"] not in existing]
    if existing and not resume:raise RuntimeError("existing cache requires --resume")
    model=base=tokenizer=None;started=time.perf_counter()
    if missing:
        require_free_vram(min_free_mib);_patch_adapter();model,base,tokenizer=load_tulu_pblora_4bit()
        try:
            for i,case in enumerate(missing,1):
                payload,hidden=_one_case(case,model,base,tokenizer);_atomic_torch(hidden_dir/f"{case['case_id']}.pt",hidden);atomic_json(case_dir/f"{case['case_id']}.json",payload);print(f"[{i}/{len(missing)}] {case['case_id']}",flush=True)
        finally:
            if model is not None:del model,base,tokenizer
            gc.collect();torch.cuda.empty_cache()
    payloads=[json.loads((case_dir/f"{c['case_id']}.json").read_text()) for c in cases];states=[r for p in payloads for r in p["states"]];actions=[r for p in payloads for r in p["actions"]];rollouts=[r for p in payloads for r in p["rollouts"]]
    atomic_csv(OUT/"02_state_dataset/states.csv",states);atomic_jsonl(OUT/"02_state_dataset/action_distributions.jsonl",actions);atomic_jsonl(OUT/"02_state_dataset/counterfactual_rollouts.jsonl",rollouts)
    result={"status":"PASS","cases":len(cases),"states":len(states),"action_rows":len(actions),"rollouts":len(rollouts),"unique_continuations":len({r['continuation_cache_identity'] for r in rollouts}),"unique_responses":len({r['response_key'] for r in rollouts}),"new_cases":len(missing),"adapter_sha256":require_sha256(ADAPTER/"adapter_model.safetensors",ADAPTER_SHA256),"gpu_wall_seconds":time.perf_counter()-started,"gpu_after":get_gpu_status()};atomic_json(OUT/"02_state_dataset/generation_summary.json",result);return result
