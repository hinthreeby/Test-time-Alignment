"""Supplementary: length distribution by prompt_source, for (a) prompts that ARE in round0 (exact hash) vs (b) clean pool. No holdout text used."""
import argparse, collections, csv, hashlib, json
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--download", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
REPO, DL, OUT = Path(a.repo), Path(a.download), Path(a.out); E2 = REPO / "Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete"
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
train = json.load(open(REPO / "dataset/parm_taro/train.json")); val = json.load(open(REPO / "dataset/parm_taro/validation.json"))
cm = json.load(open(E2 / "14_clean_protocol_reset/clean_split_manifest.json"))
r0 = {h(str(r["prompt"])) for r in train + val} | {e["prompt_sha256"] for k in ("clean_confirm_dev", "reserve", "final_holdout") for e in cm[k]["entries"]}
dev = {e["prompt_sha256"] for e in json.load(open(E2 / "14_clean_protocol_reset/development_pool_manifest.json"))["entries"]}
rec = {}
for m in ("Alpaca-7B", "Alpaca2-7B", "Alpaca3-8B"):
    for s in ("train", "test"):
        for line in open(DL / "data" / m / f"{s}.jsonl", encoding="utf-8"):
            r = json.loads(line); pr = str(r["prompt"]); d = rec.setdefault(h(pr), {"p": pr, "src": set(), "models": set()}); d["src"].add(r.get("prompt_source")); d["models"].add(m)
pool_clean = json.load(open(OUT / "clean_pool_hashes.json"))["hashes"]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(REPO / "models/tulu-2-7b"), use_fast=True)
def L(keys): return np.array([len(tok(rec[k]["p"], add_special_tokens=False)["input_ids"]) for k in keys])
rows = [["group", "prompt_source", "n", "tokens_median", "IQR"]]
groups = {"round0 prompts present in new dataset": [k for k in rec if k in r0], "dev91 present in new dataset": [k for k in rec if k in dev], "clean pool (after near-dup)": pool_clean}
for g, keys in groups.items():
    by = collections.defaultdict(list)
    for k in keys: by[",".join(sorted(map(str, rec[k]["src"])))].append(k)
    for s, ks in sorted(by.items(), key=lambda x: -len(x[1])):
        if len(ks) >= 30 or len(by) == 1:
            t = L(ks); rows.append([g, s, len(ks), f"{np.median(t):.0f}", f"{np.quantile(t,.25):.0f}-{np.quantile(t,.75):.0f}"])
        else: rows.append([g, s, len(ks), "n<30", ""])
with open(OUT / "distribution_by_source.csv", "w", newline="") as f: csv.writer(f).writerows(rows)
for r in rows: print(r)
