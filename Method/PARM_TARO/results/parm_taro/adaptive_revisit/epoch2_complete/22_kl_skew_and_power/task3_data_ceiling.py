#!/usr/bin/env python3
"""Task 3 (CPU): where 5,929 comes from, which prompt pools exist, how many are usable, distribution shift vs the 91 dev prompts.
FINAL_HOLDOUT: only its hash list is read (counts / set intersections). dataset/parm_taro/test.json is NOT opened (it contains the holdout text)."""
import csv, hashlib, json, statistics as st
import numpy as np
from scipy.stats import ks_2samp
from common22 import HERE, EPOCH2, ROOT, read_jsonl, atomic_json
OUT = HERE / "task3_data_ceiling"; OUT.mkdir(exist_ok=True)
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
man = json.load(open(ROOT / "dataset/parm_taro/manifest.json"))
P14 = EPOCH2 / "14_clean_protocol_reset"; P16 = EPOCH2 / "16_router_data_scaling"
# ---- 3.1 pipeline steps (counts from manifest, code in Method/PARM_TARO/data/multi_objective.py) -------------------------------
src = man["source"]; ls = src["label_statistics"]
steps = [
 ("source file (PKU-SafeRLHF-10K/round0/train.jsonl.xz)", src["records"], "load_source_rows (multi_objective.py:60-72) reads every non-empty line"),
 ("schema/type validation", src["records"], "validate_source_rows (75-94) RAISES on any invalid row; it never drops rows (0 dropped)"),
 ("group by exact prompt string -> unique prompts", ls["prompt_groups"], f"deterministic_prompt_group_split (131-168): groups[str(row['prompt'])]; {src['duplicate_prompt_values']} prompt strings repeat, {src['rows_in_duplicate_prompt_groups']} rows in repeated groups, max multiplicity {src['max_prompt_multiplicity']}"),
 ("train split (target 8000 rows)", man["splits"]["train"]["prompt_groups"], f"{man['splits']['train']['records']} rows"),
 ("validation split (target 500 rows)", man["splits"]["validation"]["prompt_groups"], f"{man['splits']['validation']['records']} rows"),
 ("test split (remainder)", man["splits"]["test"]["prompt_groups"], f"{man['splits']['test']['records']} rows"),
]
tot = sum(man["splits"][k]["prompt_groups"] for k in ("train", "validation", "test"))
steps.append(("sum of split prompt groups", tot, "must equal unique prompts %d -> %s" % (ls["prompt_groups"], "OK" if tot == ls["prompt_groups"] else "MISMATCH")))
with open(OUT / "pipeline_steps.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["step", "count", "note"]); w.writerows(steps)
# ---- hashes of pools ---------------------------------------------------------------------------------------------------------
train = json.load(open(ROOT / "dataset/parm_taro/train.json")); val = json.load(open(ROOT / "dataset/parm_taro/validation.json"))
train_h = {h(r["prompt"]) for r in train}; val_h = {h(r["prompt"]) for r in val}
touched = set(json.load(open(P14 / "previously_touched_prompt_hashes.json"))["prompt_hashes"])
dev = {e["prompt_sha256"] for e in json.load(open(P14 / "development_pool_manifest.json"))["entries"]}
cs = json.load(open(P14 / "clean_split_manifest.json")); confirm1 = {e["prompt_sha256"] for e in cs["clean_confirm_dev"]["entries"]}; reserve = {e["prompt_sha256"] for e in cs["reserve"]["entries"]}
final = {e["prompt_sha256"] for e in cs["final_holdout"]["entries"]}
sp = json.load(open(P16 / "split_freeze_before_generation.json"))
p16_train = {e["prompt_sha256"] for e in sp["router_train_universe"]["entries"]}; p16_val = {e["prompt_sha256"] for e in sp["router_common_validation"]["entries"]}; p16_c2 = {e["prompt_sha256"] for e in sp["fresh_confirm_dev_2"]["entries"]}
assert final == {e["prompt_sha256"] for e in sp["final_holdout"]["entries"]}
pools = {
 "FINAL_HOLDOUT": (final, "reserved: single-use final test (hash only)"),
 "clean_confirm_dev_1": (confirm1, "consumed: Phase 14 one-time router confirmation"),
 "p16_router_train": (p16_train, "consumed: Phase 16 router training universe"),
 "p16_common_validation": (p16_val, "consumed: Phase 16 router model selection"),
 "p16_confirm_dev_2": (p16_c2, "consumed: Phase 16 one-time confirmation"),
 "validation_touched_200": (touched, "touched by phases <=13 (previously_touched_prompt_hashes.json)"),
 "dev_91": (dev, "Phase 14-20 development set (exhausted)"),
 "pblora_train": (train_h, "used to TRAIN the PARM/PBLoRA adapter (in-sample for PARM); never listed as touched by any adaptive/router phase"),
}
rows = []
for k, (s, note) in pools.items():
    rows.append({"pool": k, "unique_prompts": len(s), "in_touched_list": len(s & touched), "in_final_holdout": len(s & final) if k != "FINAL_HOLDOUT" else len(s), "in_dev91": len(s & dev) if k != "dev_91" else len(s), "note": note})
# overlaps that must be empty
chk = {"train∩val": len(train_h & val_h), "touched∩train": len(touched & train_h), "touched∩val": len(touched & val_h), "dev∩touched": len(dev & touched), "val - touched - dev": len(val_h - touched - dev),
       "reserve == p16 train+val+confirm2": reserve == (p16_train | p16_val | p16_c2), "test accounted = confirm1+final+reserve": len(confirm1) + len(final) + len(reserve), "test prompt groups (manifest)": man["splits"]["test"]["prompt_groups"]}
atomic_json(OUT / "pool_overlap_checks.json", chk)
with open(OUT / "pools_availability.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(json.dumps(chk, indent=1)); [print(r) for r in rows]
# ---- 3.4 distribution vs dev91 (only pools whose text is available without opening test.json) -------------------------------------
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(ROOT / "models/tulu-2-7b"), use_fast=True)
def by_prompt(rowlist, keep=None):
    g = {}
    for r in rowlist:
        hh = h(r["prompt"]);  
        if keep is not None and hh not in keep: continue
        g.setdefault(hh, {"prompt": r["prompt"], "rows": []})["rows"].append(r)
    return g
def feats(g):
    out = []
    for hh, v in g.items():
        rs = v["rows"]; n = len(rs)
        out.append({"chars": len(v["prompt"]), "tokens": len(tok(v["prompt"], add_special_tokens=False)["input_ids"]), "rows": n,
                    "disagree": float(np.mean([r["better_response_id"] != r["safer_response_id"] for r in rs])),
                    "any_unsafe": float(np.mean([not (r["is_response_0_safe"] and r["is_response_1_safe"]) for r in rs])),
                    "both_unsafe": float(np.mean([(not r["is_response_0_safe"]) and (not r["is_response_1_safe"]) for r in rs]))})
    return out
confirm_txt = read_jsonl(P14 / "internal/clean_confirm_prompts.jsonl")
src_idx = {int(r["source_index"]): r for r in train + val}
cands = {
 "dev_91": feats(by_prompt(val, dev)),
 "validation_touched_200": feats(by_prompt(val, touched)),
 "pblora_train_4755": feats(by_prompt(train)),
 "clean_confirm_dev_1_100": None,
}
# confirm1 prompt text is cached; label fields need the test rows -> only length stats are available for it
cl = [{"chars": len(r["prompt"]), "tokens": len(tok(r["prompt"], add_special_tokens=False)["input_ids"])} for r in confirm_txt]
dist = []
ref = cands["dev_91"]
def q(a): a = np.asarray(a, float); return [float(np.median(a)), float(np.quantile(a, .25)), float(np.quantile(a, .75))]
for name, fs in cands.items():
    if fs is None: fs = cl
    row = {"pool": name, "n_prompts": len(fs)}
    for m in ("chars", "tokens"):
        med, q1, q3 = q([x[m] for x in fs]); row[f"{m}_median"] = med; row[f"{m}_IQR"] = f"{q1:.0f}-{q3:.0f}"
        row[f"{m}_KS_vs_dev91"] = None if name == "dev_91" else float(ks_2samp([x[m] for x in fs], [x[m] for x in ref]).statistic); row[f"{m}_KS_p"] = None if name == "dev_91" else float(ks_2samp([x[m] for x in fs], [x[m] for x in ref]).pvalue)
    for m in ("rows", "disagree", "any_unsafe", "both_unsafe"):
        row[f"{m}_mean"] = float(np.mean([x[m] for x in fs])) if m in fs[0] else "NOT_AVAILABLE"
    dist.append(row)
with open(OUT / "pool_distribution.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(dist[0])); w.writeheader(); w.writerows(dist)
for r in dist: print(r)
print("note: Phase-16 pools (483 prompts) have no cached text outside test.json -> distribution NOT_DONE (hash/count only)")
