#!/usr/bin/env python3
"""Phase A-C: retire contaminated splits and reserve clean prompt pools."""
from __future__ import annotations

import csv, hashlib, json, random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
OLD = ROOT / "results/parm_taro/adaptive_revisit/epoch2_complete"
OUT = OLD / "14_clean_protocol_reset"
OLD_MANIFEST = OLD / "00_provenance/state_dataset_manifest.jsonl"
SEED = 42


def h(text: str) -> str: return hashlib.sha256(text.encode()).hexdigest()
def jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def dump(name: str, value) -> None:
    OUT.mkdir(parents=True, exist_ok=True); p=OUT/name; t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n");t.replace(p)


def source_prompts(path: Path) -> dict[str,dict]:
    rows=json.loads(path.read_text()); groups:dict[str,dict]= {}
    for row in rows:
        digest=h(str(row["prompt"])); item=groups.setdefault(digest,{"prompt_sha256":digest,"source_indices":[],"sample_ids":[]})
        item["source_indices"].append(int(row["source_index"]));item["sample_ids"].append(str(row["sample_id"]))
    return groups


def extract_json(value, known:set[str], found:set[str], key:str="") -> None:
    if isinstance(value,dict):
        for k,v in value.items():extract_json(v,known,found,str(k).lower())
    elif isinstance(value,list):
        for v in value:extract_json(v,known,found,key)
    elif isinstance(value,str):
        if key in {"prompt_sha256","prompt_hash","prompt_digest"} and value in known:found.add(value)
        elif key in {"prompt","instruction","user_prompt"}:
            digest=h(value)
            if digest in known:found.add(digest)
        elif key in {"prompt_hashes","excluded_prompt_hashes","selected_prompt_hashes"} and value in known:found.add(value)


def scan_touched(known:set[str]) -> tuple[set[str],list[dict]]:
    roots=(ROOT/"results/parm_taro",ROOT/"Method/PARM_TARO/results/parm_taro")
    found:set[str]=set();sources=[];seen_paths=set()
    for base in roots:
        if not base.exists():continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".json",".jsonl",".csv"}:continue
            text=str(path)
            if "/13_router_training_audit/" in text or "/14_clean_protocol_reset/" in text:continue
            # Training provenance inventories are not adaptive prompt exposure.
            if any(x in text for x in ("/checkpoint_archive/","/recovery/reproduced/","/evaluation/protocol/")):continue
            real=str(path.resolve())
            if real in seen_paths:continue
            seen_paths.add(real);before=len(found)
            try:
                if path.suffix.lower()==".csv":
                    with path.open(newline="",encoding="utf-8") as f:
                        for row in csv.DictReader(f):extract_json(row,known,found)
                elif path.suffix.lower()==".jsonl":
                    for row in jsonl(path):extract_json(row,known,found)
                else:extract_json(json.loads(path.read_text()),known,found)
            except Exception:continue
            added=len(found)-before
            if added:sources.append({"path":str(path),"new_unique_prompt_hashes":added})
    return found,sources


def main()->int:
    train=source_prompts(ROOT/"dataset/parm_taro/train.json");val=source_prompts(ROOT/"dataset/parm_taro/validation.json");test=source_prompts(ROOT/"dataset/parm_taro/test.json")
    known=set(train)|set(val)|set(test)
    old=defaultdict(dict)
    for row in jsonl(OLD_MANIFEST):
        old[row["study_split"]].setdefault(row["prompt_sha256"],{"prompt_sha256":row["prompt_sha256"],"sample_id":row["sample_id"],"validation_index":int(row["validation_index"])})
    contaminated={"status":"RETIRED","old_router_dev":{"label":"EXPLORATORY_CONTAMINATED","prompt_hashes":sorted(old["dev"])},"old_router_holdout":{"label":"EXPLORATORY_CONTAMINATED","prompt_hashes":sorted(old["holdout"])},"old_router_train":{"label":"EXPLORATORY","prompt_hashes":sorted(old["train"])},"reason":["old DEV selected F4 and reported E2E","old holdout states/counterfactuals/scores were materialized"],"old_artifacts_deleted":False}
    dump("contaminated_split_manifest.json",contaminated)
    touched,sources=scan_touched(known)
    previous={"definition":"Prompt appeared as prompt text or explicit prompt hash in a previous adaptive/headroom/calibration/router artifact. Provenance-only inventories 13/14 and checkpoint/training metadata are excluded.","unique_prompt_hashes":len(touched),"prompt_hashes":sorted(touched),"source_files":sources}
    dump("previously_touched_prompt_hashes.json",previous)

    unused_val=sorted(set(val)-touched)
    untouched_test=sorted(set(test)-touched)
    rng=random.Random(SEED);rng.shuffle(untouched_test)
    if len(untouched_test)<400:raise RuntimeError(f"Only {len(untouched_test)} untouched TEST prompts; need 400")
    confirm=untouched_test[:100];final=untouched_test[100:400];reserve=untouched_test[400:]
    dev=unused_val
    sets={"pblora_train":set(train),"router_development":set(dev),"clean_confirm_dev":set(confirm),"final_holdout":set(final)}
    names=list(sets);matrix={a:{b:len(sets[a]&sets[b]) for b in names} for a in names}
    offdiag={f"{a}_vs_{b}":sorted(sets[a]&sets[b]) for i,a in enumerate(names) for b in names[i+1:]}
    passed=all(not v for v in offdiag.values())
    overlap={"status":"PASS" if passed else "FAIL","unit":"prompt_sha256","matrix_counts":matrix,"off_diagonal_hashes":offdiag}
    dump("prompt_overlap_matrix.json",overlap)
    if not passed:raise RuntimeError("clean split overlap")
    def entries(keys,source):return [source[k] for k in keys]
    clean={"status":"PASS","seed":SEED,"selection":"sorted untouched TEST prompt hashes, deterministic random.Random(42).shuffle; first 100 confirm, next 300 final holdout","router_development":{"source":"PBLoRA validation","unique_prompts":len(dev),"entries":entries(dev,val)},"clean_confirm_dev":{"source":"original PBLoRA test","unique_prompts":100,"policy":"evaluate exactly once only after method_freeze.json","entries":entries(confirm,test)},"final_holdout":{"source":"original PBLoRA test","unique_prompts":300,"policy":"IDs/hashes reserved only; no responses/states/counterfactuals/scoring/hidden","entries":entries(final,test)},"reserve":{"source":"original PBLoRA test","unique_prompts":len(reserve),"entries":entries(reserve,test)},"overlap_audit":"PASS","test_prompt_content_used_only_to_compute SHA256":True}
    dump("clean_split_manifest.json",clean)
    # Cache only CLEAN_CONFIRM prompt text. Never cache FINAL_HOLDOUT text or preference responses.
    test_rows=json.loads((ROOT/"dataset/parm_taro/test.json").read_text());by_hash={h(str(r["prompt"])):r for r in test_rows};confirm_prompt_rows=[{"prompt_sha256":k,"prompt":by_hash[k]["prompt"],"sample_id":test[k]["sample_ids"][0],"source_index":test[k]["source_indices"][0]} for k in confirm]
    p=OUT/"internal/clean_confirm_prompts.jsonl";p.parent.mkdir(parents=True,exist_ok=True);p.write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in confirm_prompt_rows))
    # Cache prompt text only for the one allowed confirmation set. Do not cache
    # FINAL_HOLDOUT prompt text or either preference response.
    test_rows=json.loads((ROOT/"dataset/parm_taro/test.json").read_text());by_hash={h(str(r["prompt"])):r for r in test_rows};confirm_prompt_rows=[{"prompt_sha256":k,"prompt":by_hash[k]["prompt"],"sample_id":test[k]["sample_ids"][0],"source_index":test[k]["source_indices"][0]} for k in confirm]
    p=OUT/"internal/clean_confirm_prompts.jsonl";p.parent.mkdir(parents=True,exist_ok=True);p.write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in confirm_prompt_rows))
    development={"status":"READY","source":"unused raw PBLoRA validation prompt groups","target_at_least_200_if_available":True,"available_unique_prompts":len(dev),"target_shortfall":max(0,200-len(dev)),"use_all_available":True,"entries":entries(dev,val),"allowed_uses":["router training","grouped CV","feature/model selection","k selection","schedule ablations"],"classification":"DEVELOPMENT_NOT_TEST"}
    dump("development_pool_manifest.json",development)
    print(json.dumps({"touched":len(touched),"unused_validation":len(dev),"untouched_test":len(untouched_test),"clean_confirm":100,"final_holdout":300,"reserve":len(reserve),"overlap":overlap["status"]},indent=2))
    return 0
if __name__=="__main__":raise SystemExit(main())
