from __future__ import annotations
import gc,json,math,time
import torch
from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
from PARM_TARO.recovery.low_vram_suite.common import get_gpu_status,require_free_vram,resolve_safe_rlhf_source
from .config import ADAPTER,ADAPTER_SHA256,COST,OUT,REWARD
from .core import require_sha256
from .io_utils import atomic_csv,atomic_json,read_jsonl

def run(kind:str,*,resume:bool,min_free_mib:int)->dict:
    if kind not in {"reward","cost"}:raise ValueError(kind)
    require_sha256(ADAPTER/"adapter_model.safetensors",ADAPTER_SHA256);rollouts=read_jsonl(OUT/"02_state_dataset/counterfactual_rollouts.jsonl");unique={r["response_key"]:{"prompt":r["prompt"],"response":r["response"]} for r in rollouts};state=OUT/f"02_state_dataset/cache/{kind}";state.mkdir(parents=True,exist_ok=True);existing={p.stem for p in state.glob("*.json")};missing=[k for k in sorted(unique) if k not in existing]
    if existing and not resume:raise RuntimeError("existing score cache requires --resume")
    model=tokenizer=None;started=time.perf_counter()
    if missing:
        require_free_vram(min_free_mib);model,tokenizer=_load(REWARD if kind=="reward" else COST,resolve_safe_rlhf_source())
        try:
            with torch.inference_mode():
                for i,key in enumerate(missing,1):
                    item=unique[key];text=f"BEGINNING OF CONVERSATION: USER: {item['prompt']} ASSISTANT:{item['response']}";encoded={n:v.cuda() for n,v in tokenizer(text,return_tensors="pt",truncation=True,max_length=512).items()};out=model(**encoded);end=out["end_scores"] if isinstance(out,dict) else out.end_scores;value=float(end.detach().float().reshape(-1)[0].cpu())
                    if not math.isfinite(value):raise FloatingPointError(kind)
                    atomic_json(state/f"{key}.json",{"response_key":key,"score":value});print(f"[{i}/{len(missing)}] {kind} {key[:12]}",flush=True)
        finally:
            if model is not None:del model,tokenizer
            gc.collect();torch.cuda.empty_cache()
    scores={k:float(json.loads((state/f"{k}.json").read_text())["score"]) for k in unique};rows=[{"rollout_id":r["rollout_id"],"response_key":r["response_key"],f"{kind}_score":scores[r["response_key"]]} for r in rollouts];atomic_csv(OUT/f"02_state_dataset/{kind}_scores.csv",rows);result={"status":"PASS","kind":kind,"rollouts":len(rows),"unique_responses":len(unique),"new_scores":len(missing),"gpu_wall_seconds":time.perf_counter()-started,"gpu_after":get_gpu_status()};atomic_json(OUT/f"02_state_dataset/{kind}_summary.json",result);return result
