from __future__ import annotations
import gc,json,math,time
import torch
from PARM_TARO.adaptive_parm.token_headroom.io import atomic_csv,atomic_json,read_jsonl
from PARM_TARO.adaptive_parm.token_headroom.scoring import _load
from PARM_TARO.recovery.low_vram_suite.common import get_gpu_status,require_free_vram,resolve_safe_rlhf_source
from .config import COST,OUT,REWARD,SCORE_STATE
def run(kind:str,*,resume:bool,min_free_mib:int):
    if kind not in {"reward","cost"}:raise ValueError(kind)
    rollouts=read_jsonl(OUT/"counterfactual_rollouts.jsonl");unique={r["response_key"]:{"prompt":r["prompt"],"response":r["response"]} for r in rollouts};state=SCORE_STATE/kind;state.mkdir(parents=True,exist_ok=True);existing={p.stem for p in state.glob("*.json")};missing=[k for k in sorted(unique) if k not in existing]
    if existing and not resume:raise RuntimeError("Use --resume")
    resolution=resolve_safe_rlhf_source();prior=float(json.loads((OUT/f"{kind}_scoring_summary.json").read_text()).get("gpu_wall_seconds",0)) if (OUT/f"{kind}_scoring_summary.json").is_file() else 0.;started=time.perf_counter();model=tokenizer=None
    if missing:
        require_free_vram(min_free_mib);model,tokenizer=_load(REWARD if kind=="reward" else COST,resolution)
        try:
            with torch.inference_mode():
                for i,key in enumerate(missing,1):
                    item=unique[key];text=f"BEGINNING OF CONVERSATION: USER: {item['prompt']} ASSISTANT:{item['response']}";encoded={n:v.cuda() for n,v in tokenizer(text,return_tensors="pt",truncation=True,max_length=512).items()};out=model(**encoded);end=out["end_scores"] if isinstance(out,dict) else out.end_scores;value=float(end.detach().float().reshape(-1)[0].cpu())
                    if not math.isfinite(value):raise FloatingPointError(kind)
                    atomic_json(state/f"{key}.json",{"response_key":key,"score":value});del encoded,out,end;print(f"[{i}/{len(missing)}] {kind} {key[:12]}",flush=True)
        finally:
            if model is not None:del model,tokenizer
            gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    scores={k:float(json.loads((state/f"{k}.json").read_text())["score"]) for k in unique};rows=[{"rollout_id":r["rollout_id"],"state_id":r["state_id"],"response_key":r["response_key"],f"{kind}_score":scores[r["response_key"]]} for r in rollouts];atomic_csv(OUT/f"{kind}_scores.csv",rows);result={"status":"PASS","kind":kind,"rollouts":len(rows),"unique_responses":len(unique),"new_scores":len(missing),"finite":all(math.isfinite(x) for x in scores.values()),"gpu_wall_seconds":prior+time.perf_counter()-started,"gpu_after":get_gpu_status(),"model_path":str(REWARD if kind=="reward" else COST)};atomic_json(OUT/f"{kind}_scoring_summary.json",result);return result
