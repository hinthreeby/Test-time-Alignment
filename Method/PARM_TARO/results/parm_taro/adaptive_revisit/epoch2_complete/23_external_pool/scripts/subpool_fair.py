"""Fairer label comparison: dev prompts that exist in the new dataset (n=47) labelled by the NEW dataset, vs Beavertails clean subpool labelled by the new dataset."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency, fisher_exact
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--download", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
REPO, DL, OUT = Path(a.repo), Path(a.download), Path(a.out); E2 = REPO / "Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete"
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
dev = {e["prompt_sha256"] for e in json.load(open(E2 / "14_clean_protocol_reset/development_pool_manifest.json"))["entries"]}
rec = {}
for m in ("Alpaca-7B", "Alpaca2-7B", "Alpaca3-8B"):
    for s in ("train", "test"):
        for line in open(DL / "data" / m / f"{s}.jsonl", encoding="utf-8"):
            r = json.loads(line); d = rec.setdefault(h(str(r["prompt"])), {"src": set(), "unsafe": False, "cats": set(), "sev": 0})
            d["src"].add(r.get("prompt_source")); d["unsafe"] |= (not r["is_response_0_safe"]) or (not r["is_response_1_safe"]); d["cats"] |= {c for k in ("response_0_harm_category", "response_1_harm_category") for c, v in r[k].items() if v}; d["sev"] = max(d["sev"], r["response_0_severity_level"], r["response_1_severity_level"])
pool = [k for k in json.load(open(OUT / "clean_pool_hashes.json"))["hashes"] if rec[k]["src"] == {"Beavertails"}]
di = [k for k in dev if k in rec]
u1, u2 = sum(rec[k]["unsafe"] for k in di), sum(rec[k]["unsafe"] for k in pool)
p = chi2_contingency(np.array([[u1, len(di) - u1], [u2, len(pool) - u2]]))[1]
out = [["comparison", "dev47_in_new_dataset", "beavertails_pool", "p"], ["n", len(di), len(pool), ""], ["share with >=1 unsafe response (new-dataset labels)", f"{u1/len(di):.3f}", f"{u2/len(pool):.3f}", f"chi2 p={p:.3g}"]]
cats = sorted({c for d in rec.values() for c in d["cats"]}); res = []
for c in cats:
    x = sum(c in rec[k]["cats"] for k in di); y = sum(c in rec[k]["cats"] for k in pool); res.append((fisher_exact([[x, len(di) - x], [y, len(pool) - y]])[1], c, x / len(di), y / len(pool)))
res.sort()
for rank, (pv, c, sa, sb) in enumerate(res[:5]): out.append([f"category {c} (Fisher p, Holm threshold {0.05/(len(res)-rank):.4f})", f"{sa:.3f}", f"{sb:.3f}", f"p={pv:.3g}"])
with open(OUT / "distribution_beavertails_fair.csv", "w", newline="") as f: csv.writer(f).writerows(out)
for r in out: print(r)
