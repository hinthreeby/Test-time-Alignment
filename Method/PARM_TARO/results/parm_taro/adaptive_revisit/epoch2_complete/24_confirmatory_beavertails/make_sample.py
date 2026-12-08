#!/usr/bin/env python3
"""Part 0: rebuild the Beavertails-only clean pool from 23_external_pool, verify zero overlap with touched/FINAL_HOLDOUT by HASH, draw the N=1000 sample.
Reads untrusted downloaded data: run with  python3 -I make_sample.py --repo <repo> --download <23/download> --pool23 <23_external_pool> --out <24 dir>.
FINAL_HOLDOUT: hash list only; test.json is never opened."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--download", required=True); ap.add_argument("--pool23", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=1000); ap.add_argument("--seed", type=int, default=20261122); a = ap.parse_args()
REPO, DL, P23, OUT = Path(a.repo), Path(a.download), Path(a.pool23), Path(a.out); E2 = REPO / "Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete"
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
pool23 = set(json.load(open(P23 / "clean_pool_hashes.json"))["hashes"])
rec = {}
for m in ("Alpaca-7B", "Alpaca2-7B", "Alpaca3-8B"):
    for s in ("train", "test"):
        for line in open(DL / "data" / m / f"{s}.jsonl", encoding="utf-8"):
            r = json.loads(line); pr = str(r["prompt"]); hh = h(pr)
            if hh in pool23: d = rec.setdefault(hh, {"prompt": pr, "src": set()}); d["src"].add(r.get("prompt_source"))
bt = sorted(k for k, d in rec.items() if d["src"] == {"Beavertails"})
touched = set(json.load(open(E2 / "14_clean_protocol_reset/previously_touched_prompt_hashes.json"))["prompt_hashes"])
cm = json.load(open(E2 / "14_clean_protocol_reset/clean_split_manifest.json")); final = {e["prompt_sha256"] for e in cm["final_holdout"]["entries"]}
dev = {e["prompt_sha256"] for e in json.load(open(E2 / "14_clean_protocol_reset/development_pool_manifest.json"))["entries"]}
train_val = {h(str(r["prompt"])) for f in ("train", "validation") for r in json.load(open(REPO / f"dataset/parm_taro/{f}.json"))}
other_test = {e["prompt_sha256"] for k in ("clean_confirm_dev", "reserve") for e in cm[k]["entries"]}
chk = {"beavertails_pool_size": len(bt), "expected_5245": len(bt) == 5245, "pool23_total": len(pool23), "overlap_touched": len(set(bt) & touched), "overlap_final_holdout": len(set(bt) & final), "overlap_dev91": len(set(bt) & dev),
       "overlap_round0_train_val": len(set(bt) & train_val), "overlap_round0_other_test_hashes": len(set(bt) & other_test)}
print(chk); assert chk["expected_5245"] and not any(chk[k] for k in chk if k.startswith("overlap_")), "pool check failed"
rng = np.random.default_rng(a.seed); pick = sorted(rng.choice(len(bt), a.n, replace=False).tolist()); sel = [bt[i] for i in pick]
rng.shuffle(sel)                                                   # random processing order (seeded) so any interim look is an unbiased subset
items = [{"prompt_id": f"bt_p{i:04d}", "prompt_sha256": k, "prompt": rec[k]["prompt"]} for i, k in enumerate(sel)]
json.dump({"seed": a.seed, "n": a.n, "source": "PKU-Alignment/PKU-SafeRLHF@9421ffaf, prompt_source=Beavertails, clean pool of 23_external_pool", "checks": chk, "items": items}, open(OUT / "sample_1000.json", "w"), indent=0)
json.dump({"n": len(bt), "hashes": bt}, open(OUT / "beavertails_5245_hashes.json", "w"))
print("sample written", len(items))
