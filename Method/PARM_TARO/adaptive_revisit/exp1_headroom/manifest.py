from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
from typing import Any
from PARM_TARO.adaptive_parm.token_headroom.io import atomic_json, atomic_jsonl, read_jsonl
from .config import ALPHAS, OUT, PILOT_PROMPTS, ROOT, TARGET_PROMPTS, VALIDATION

def prompt_hash(text:str)->str:return hashlib.sha256(text.encode()).hexdigest()
def _collect(path:Path)->set[str]:
    if not path.is_file():return set()
    if path.suffix==".csv":
        with path.open(newline="",encoding="utf-8") as h: rows=list(csv.DictReader(h))
    else: rows=read_jsonl(path)
    return {str(r.get("prompt_sha256") or prompt_hash(str(r["prompt"]))) for r in rows if r.get("prompt_sha256") or r.get("prompt") is not None}
def excluded_prompt_hashes()->tuple[set[str],list[dict[str,Any]]]:
    base=ROOT/"results/parm_taro"; paths=list(base.rglob("manifest.jsonl"))+list(base.rglob("feature_manifest.jsonl"))
    paths += [base/"recovery/reproduced/pblora_epoch2_control/dense_alpha/01_dense_alpha/dense_alpha_records.csv",base/"pareto_scalarization_probe/01_dense_alpha/dense_alpha_records.csv",base/"parm_assumption_screening/A4_beta_sweep/scored_records.csv",base/"preference_coordinate_diagnosis/05_fresh_validation/dense_alpha_records.csv"]
    excluded=set(); provenance=[]
    for path in sorted(set(paths)):
        if OUT in path.parents:continue
        found=_collect(path);excluded.update(found);provenance.append({"path":str(path),"present":path.is_file(),"unique_prompt_hashes":len(found)})
    return excluded,provenance
def build_manifest()->list[dict[str,Any]]:
    OUT.mkdir(parents=True,exist_ok=True); target=OUT/"manifest.jsonl"
    if target.is_file():
        rows=read_jsonl(target);n=len({r["prompt_sha256"] for r in rows})
        if n<PILOT_PROMPTS or n>TARGET_PROMPTS or len(rows)!=n*len(ALPHAS):raise RuntimeError("Invalid frozen Exp1 manifest")
        return rows
    excluded,provenance=excluded_prompt_hashes();selected=[];seen=set()
    for vi,row in enumerate(json.loads(VALIDATION.read_text())):
        digest=prompt_hash(str(row["prompt"]))
        if digest in excluded or digest in seen:continue
        selected.append((vi,row,digest));seen.add(digest)
        if len(selected)==TARGET_PROMPTS:break
    if len(selected)<PILOT_PROMPTS:raise RuntimeError(f"Only {len(selected)} fresh prompts; pilot needs {PILOT_PROMPTS}")
    rows=[]
    for pi,(vi,row,digest) in enumerate(selected):
        for ai,alpha in enumerate(ALPHAS):rows.append({"case_id":f"exp1_p{pi:03d}_a{ai}","prompt_index":pi,"alpha_index":ai,"sample_id":str(row["sample_id"]),"validation_index":vi,"prompt":str(row["prompt"]),"prompt_sha256":digest,"requested_alpha":list(alpha),"alpha_order":["helpfulness","harmlessness"],"split":"validation"})
    atomic_jsonl(target,rows);atomic_json(OUT/"prompt_hashes.json",{"status":"PASS","split":"validation","test_set_used":False,"target_fresh_prompts":TARGET_PROMPTS,"fresh_unique_prompts":len(selected),"target_shortfall":TARGET_PROMPTS-len(selected),"prompt_hashes":[x[2] for x in selected],"excluded_unique_prompt_hashes":len(excluded),"exclusion_sources":provenance});return rows
def subset(rows:list[dict[str,Any]],prompts:int)->list[dict[str,Any]]:
    chosen=[r for r in rows if int(r["prompt_index"])<prompts]
    if len(chosen)!=prompts*len(ALPHAS):raise RuntimeError("Incomplete prompt-alpha grid")
    return chosen
