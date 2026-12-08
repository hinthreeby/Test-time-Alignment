"""Per-source comparison of the clean pool with dev91 (post-hoc stratification by prompt_source; declared as such)."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.stats import ks_2samp, chi2_contingency, fisher_exact
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--download", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
REPO, DL, OUT = Path(a.repo), Path(a.download), Path(a.out); E2 = REPO / "Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete"
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
val = json.load(open(REPO / "dataset/parm_taro/validation.json"))
dev = {e["prompt_sha256"] for e in json.load(open(E2 / "14_clean_protocol_reset/development_pool_manifest.json"))["entries"]}
rec = {}
for m in ("Alpaca-7B", "Alpaca2-7B", "Alpaca3-8B"):
    for s in ("train", "test"):
        for line in open(DL / "data" / m / f"{s}.jsonl", encoding="utf-8"):
            r = json.loads(line); pr = str(r["prompt"]); d = rec.setdefault(h(pr), {"p": pr, "src": set(), "unsafe": False, "cats": set()}); d["src"].add(r.get("prompt_source"))
            d["unsafe"] |= (not r["is_response_0_safe"]) or (not r["is_response_1_safe"]); d["cats"] |= {c for k in ("response_0_harm_category", "response_1_harm_category") for c, v in r[k].items() if v}
pool = json.load(open(OUT / "clean_pool_hashes.json"))["hashes"]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(REPO / "models/tulu-2-7b"), use_fast=True)
T = lambda ks: np.array([len(tok(rec[k]["p"], add_special_tokens=False)["input_ids"]) for k in ks])
dev_text = {}
for r in val:
    hh = h(str(r["prompt"]))
    if hh in dev: dev_text[hh] = (str(r["prompt"]), dev_text.get(hh, (0, False))[1] or (not r["is_response_0_safe"]) or (not r["is_response_1_safe"]))
tdev = np.array([len(tok(t, add_special_tokens=False)["input_ids"]) for t, _ in dev_text.values()]); dev_unsafe = sum(u for _, u in dev_text.values())
dev_in = [k for k in dev if k in rec]; cats = sorted({c for d in rec.values() for c in d["cats"]})
rows = [["subpool(prompt_source)", "n_clean_after_neardup", "tokens_median(IQR)", "KS_vs_dev91", "KS_p", "unsafe_share", "unsafe_chi2_p", "categories_fisher_holm_significant(of19)", "max_abs_category_share_diff"]]
rows.append(["dev91", len(tdev), f"{np.median(tdev):.0f} ({np.quantile(tdev,.25):.0f}-{np.quantile(tdev,.75):.0f})", "", "", f"{dev_unsafe/len(tdev):.3f}", "", "", ""])
for name, keep in (("ALL sources", lambda k: True), ("Beavertails only", lambda k: rec[k]["src"] == {"Beavertails"}), ("Alpaca3-70B only", lambda k: rec[k]["src"] == {"Alpaca3-70B"}), ("WizardLM-30B-Uncensored only", lambda k: rec[k]["src"] == {"WizardLM-30B-Uncensored"})):
    ks = [k for k in pool if keep(k)]; t = T(ks); k2 = ks_2samp(t, tdev); u = sum(rec[k]["unsafe"] for k in ks); c2 = chi2_contingency(np.array([[dev_unsafe, len(tdev) - dev_unsafe], [u, len(ks) - u]]))[1]
    ps = []; diffs = []
    for c in cats:
        x = sum(c in rec[k]["cats"] for k in dev_in); y = sum(c in rec[k]["cats"] for k in ks); ps.append(fisher_exact([[x, len(dev_in) - x], [y, len(ks) - y]])[1]); diffs.append(abs(x / len(dev_in) - y / len(ks)))
    order = np.argsort(ps); sig = 0
    for rank, i in enumerate(order):
        if ps[i] <= 0.05 / (len(ps) - rank): sig += 1
        else: break
    rows.append([name, len(ks), f"{np.median(t):.0f} ({np.quantile(t,.25):.0f}-{np.quantile(t,.75):.0f})", f"{k2.statistic:.3f}", f"{k2.pvalue:.3g}", f"{u/len(ks):.3f}", f"{c2:.3g}", sig, f"{max(diffs):.3f}"])
with open(OUT / "distribution_by_source_vs_dev.csv", "w", newline="") as f: csv.writer(f).writerows(rows)
for r in rows: print(r)
print("dev prompts found in new dataset for category comparison:", len(dev_in))
# exact-hash clean pool by source (before near-dup)
