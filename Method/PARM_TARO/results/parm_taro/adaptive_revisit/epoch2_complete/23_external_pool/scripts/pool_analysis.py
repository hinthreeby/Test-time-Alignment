#!/usr/bin/env python3
"""Counting task (no generation/scoring/training). Reads: project files (read-only) + downloaded PKU-SafeRLHF (untrusted, passed as --download).
FINAL_HOLDOUT: only its HASH list is used (set membership / counts). Its text is never read: test.json is NOT opened.
Run: python3 -I pool_analysis.py --repo <Test-time-Alignment> --download <dir> --out <dir>"""
import argparse, collections, csv, hashlib, json, math, re, sys
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--download", required=True); ap.add_argument("--out", required=True); ap.add_argument("--sample", type=int, default=2000)
a = ap.parse_args(); REPO, DL, OUT = Path(a.repo), Path(a.download), Path(a.out)
E2 = REPO / "Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete"
h = lambda s: hashlib.sha256(s.encode()).hexdigest()           # protocol_reset.py:19  h(text)=sha256(text.encode()).hexdigest(); called as h(str(row["prompt"]))  (raw string, utf-8, no strip/lower/template)
# ===================== TASK 0 : hash function + parity =====================
train = json.load(open(REPO / "dataset/parm_taro/train.json")); val = json.load(open(REPO / "dataset/parm_taro/validation.json"))
train_h = {h(str(r["prompt"])) for r in train}; val_h = {h(str(r["prompt"])) for r in val}
src16 = json.load(open(E2 / "16_router_data_scaling/00_inventory/all_prompt_sources.json"))["prompt_hashes"]
touched = set(json.load(open(E2 / "14_clean_protocol_reset/previously_touched_prompt_hashes.json"))["prompt_hashes"])
cm = json.load(open(E2 / "14_clean_protocol_reset/clean_split_manifest.json"))
dev = {e["prompt_sha256"] for e in json.load(open(E2 / "14_clean_protocol_reset/development_pool_manifest.json"))["entries"]}
confirm1 = {e["prompt_sha256"] for e in cm["clean_confirm_dev"]["entries"]}; reserve = {e["prompt_sha256"] for e in cm["reserve"]["entries"]}; final = {e["prompt_sha256"] for e in cm["final_holdout"]["entries"]}
test_h = confirm1 | reserve | final                          # hashes only (883); test.json never opened
round0_h = train_h | val_h | test_h
par = {"train_rows": len(train), "val_rows": len(val), "train_unique": len(train_h), "val_unique": len(val_h), "test_unique_from_manifests": len(test_h), "round0_unique_total": len(round0_h),
       "touched_in_recomputed_val": len(touched & val_h), "touched_total": len(touched), "dev_in_recomputed_val": len(dev & val_h), "dev_total": len(dev),
       "recomputed_train_equals_P16_pblora_train": train_h == set(src16["pblora_train"]), "recomputed_val_equals_P16_pblora_validation": val_h == set(src16["pblora_validation"]),
       "train_val_test_pairwise_disjoint": not (train_h & val_h or train_h & test_h or val_h & test_h), "test_pieces_sum": len(confirm1) + len(reserve) + len(final)}
par["parity_touched_pct"] = 100 * par["touched_in_recomputed_val"] / par["touched_total"]; par["parity_dev_pct"] = 100 * par["dev_in_recomputed_val"] / par["dev_total"]
par["PARITY_OK"] = bool(par["parity_touched_pct"] == 100 and par["parity_dev_pct"] == 100 and par["recomputed_train_equals_P16_pblora_train"] and par["recomputed_val_equals_P16_pblora_validation"] and par["round0_unique_total"] == 5929)
(OUT / "hash_parity.json").write_text(json.dumps(par, indent=1))
print("PARITY", json.dumps(par))
if not par["PARITY_OK"]: sys.exit("HASH PARITY FAILED - stop")
# ===================== TASK 2 : external counts =====================
rows = []; seen_files = []
for model in ("Alpaca-7B", "Alpaca2-7B", "Alpaca3-8B"):
    for split in ("train", "test"):
        p = DL / "data" / model / f"{split}.jsonl"; n = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                r = json.loads(line); n += 1; pr = str(r["prompt"])
                cats = sorted({c for k in ("response_0_harm_category", "response_1_harm_category") for c, v in r[k].items() if v})
                rows.append((model, split, pr, h(pr), (not r["is_response_0_safe"]) or (not r["is_response_1_safe"]), cats, r.get("prompt_source")))
        seen_files.append((model, split, n))
print("ext rows", len(rows))
by_h = {}                                                      # unique prompt -> record (first seen)
for model, split, pr, hh, unsafe, cats, psrc in rows:
    d = by_h.setdefault(hh, {"prompt": pr, "splits": set(), "models": set(), "unsafe": False, "cats": set(), "n": 0, "psrc": set()})
    d["splits"].add(split); d["models"].add(model); d["unsafe"] |= unsafe; d["cats"] |= set(cats); d["n"] += 1; d["psrc"].add(psrc)
cnt = [["scope", "rows", "unique_prompts_exact_hash"]]
for model, split, n in seen_files:
    u = {r[3] for r in rows if r[0] == model and r[1] == split}; cnt.append([f"{model}/{split}", n, len(u)])
for split in ("train", "test"):
    u = {r[3] for r in rows if r[1] == split}; cnt.append([f"ALL/{split}", sum(1 for r in rows if r[1] == split), len(u)])
cnt.append(["ALL (union)", len(rows), len(by_h)])
cnt.append(["ALL, prompts in both train and test", "", len({r[3] for r in rows if r[1] == "train"} & {r[3] for r in rows if r[1] == "test"})])
cnt.append(["ALL unique after strip()", "", len({h(r[2].strip()) for r in rows})])
for ps, c in collections.Counter(next(iter(d["psrc"])) for d in by_h.values()).most_common(): cnt.append([f"prompt_source={ps} (unique prompts, first-seen)", "", c])
with open(OUT / "counts.csv", "w", newline="") as f: csv.writer(f).writerows(cnt)
ext_h = set(by_h)
# ===================== TASK 3 : exclusion =====================
inter = {"round0_total": len(ext_h & round0_h), "round0_train": len(ext_h & train_h), "round0_validation": len(ext_h & val_h), "round0_test(from manifests)": len(ext_h & test_h), "FINAL_HOLDOUT(hash only)": len(ext_h & final),
         "clean_confirm_dev_1": len(ext_h & confirm1), "reserve483": len(ext_h & reserve), "touched200": len(ext_h & touched), "dev91": len(ext_h & dev)}
clean_h = ext_h - round0_h - final
ov = [["step", "remaining", "note"], ["unique prompts of full dataset (exact hash)", len(ext_h), ""], ["- identical to a round0 prompt (5,929)", len(ext_h) - len(ext_h & round0_h), f"{len(ext_h & round0_h)} removed"],
      ["- identical to FINAL_HOLDOUT hash (300)", len(ext_h - round0_h - final), f"{len(ext_h & final)} holdout hashes found in the dataset (all already inside round0)"], ["= clean pool (exact-hash)", len(clean_h), ""]]
ratio = len(ext_h & round0_h) / len(round0_h)
ov += [["round0 prompts found in full dataset (ratio)", f"{len(ext_h & round0_h)}/{len(round0_h)} = {100*ratio:.2f}%", ""]] + [[k, v, ""] for k, v in inter.items()]
with open(OUT / "overlap.csv", "w", newline="") as f: csv.writer(f).writerows(ov)
print("EXACT clean pool", len(clean_h), "ratio", ratio, inter)
# ===================== TASK 4 : near duplicates (text available only for non-holdout round0) =====================
def norm(s): return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()
cached100 = [json.loads(l)["prompt"] for l in open(E2 / "14_clean_protocol_reset/internal/clean_confirm_prompts.jsonl") if l.strip()]
r0_text = [str(r["prompt"]) for r in train + val] + cached100                       # 5,046 + 100 = 5,146 prompts with usable text
r0_text = list({h(t): t for t in r0_text}.values())
r0_norm = {h(norm(t)) for t in r0_text}
pool_prompts = {hh: by_h[hh]["prompt"] for hh in clean_h}
norm_hits = [hh for hh, t in pool_prompts.items() if h(norm(t)) in r0_norm]
pool2 = {hh: t for hh, t in pool_prompts.items() if hh not in set(norm_hits)}
# strong-normalized duplicates inside the pool itself
seen = {}; pool2u = {}
for hh, t in pool2.items():
    k = h(norm(t))
    if k not in seen: seen[k] = hh; pool2u[hh] = t
from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True).fit(r0_text + list(pool2u.values())); R = vec.transform(r0_text)
keys = list(pool2u); rng = np.random.default_rng(20260101); mx = np.zeros(len(keys))
for i in range(0, len(keys), 1500):
    C = vec.transform([pool2u[k] for k in keys[i:i + 1500]]); mx[i:i + 1500] = np.asarray((C @ R.T).max(axis=1).todense()).ravel()
sample_idx = rng.choice(len(keys), min(a.sample, len(keys)), replace=False); ms = mx[sample_idx]
q = lambda x, p: float(np.quantile(x, p))
nd = [["metric", "value"], ["clean pool exact-hash", len(clean_h)], ["- strong-normalized (lower/punct/space) match to a round0 prompt WITH usable text (5,146)", len(norm_hits)], ["after 4.1", len(pool2)], ["- duplicates inside the pool after strong normalization", len(pool2) - len(pool2u)], ["after within-pool dedup", len(pool2u)],
      ["TF-IDF word 1-2gram cosine, max similarity to round0 (5,146): full pool", ""], ["  quantiles p50 / p90 / p99 / max", f"{q(mx,.5):.3f} / {q(mx,.9):.3f} / {q(mx,.99):.3f} / {mx.max():.3f}"], ["  count > 0.9 (full pool)", int((mx > .9).sum())], ["  count > 0.8 (full pool)", int((mx > .8).sum())],
      [f"sample {len(sample_idx)}: quantiles p50/p90/p99/max", f"{q(ms,.5):.3f} / {q(ms,.9):.3f} / {q(ms,.99):.3f} / {ms.max():.3f}"], [f"sample {len(sample_idx)}: count > 0.9", int((ms > .9).sum())],
      ["BLOCKED_BY_HOLDOUT: near-dup against the 783 round0 test prompts without cached text (483 reserve + 300 FINAL_HOLDOUT)", "NOT_DONE"],
      ["pool after near-dup removal (exact-norm + within-pool dedup + cosine>0.9)", int(((mx <= .9)).sum())]]
with open(OUT / "nearvdup.csv", "w", newline="") as f: csv.writer(f).writerows(nd)
final_pool = [k for k, m in zip(keys, mx) if m <= .9]
json.dump({"n": len(final_pool), "hashes": final_pool}, open(OUT / "clean_pool_hashes.json", "w"))
print("NEARDUP", nd)
# ===================== TASK 5 : distribution vs dev91 =====================
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(REPO / "models/tulu-2-7b"), use_fast=True)
dev_text = {h(str(r["prompt"])): str(r["prompt"]) for r in val if h(str(r["prompt"])) in dev}
tl = lambda texts: np.array([len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts])
tdev = tl(dev_text.values()); tpool = tl([by_h[k]["prompt"] for k in final_pool])
from scipy.stats import ks_2samp, chi2_contingency
ks = ks_2samp(tpool, tdev); dist = [["metric", "dev91", "clean_pool", "test"], ["n_prompts", len(tdev), len(tpool), ""],
    ["tokens median (IQR)", f"{np.median(tdev):.0f} ({np.quantile(tdev,.25):.0f}-{np.quantile(tdev,.75):.0f})", f"{np.median(tpool):.0f} ({np.quantile(tpool,.25):.0f}-{np.quantile(tpool,.75):.0f})", f"KS={ks.statistic:.3f} p={ks.pvalue:.3g}"]]
# unsafe flag at prompt level: dev from round0 flags, pool from the new dataset flags
dev_unsafe = {}
for r in val:
    hh = h(str(r["prompt"]))
    if hh in dev: dev_unsafe[hh] = dev_unsafe.get(hh, False) or (not r["is_response_0_safe"]) or (not r["is_response_1_safe"])
du = sum(dev_unsafe.values()); pu = sum(by_h[k]["unsafe"] for k in final_pool)
tab = np.array([[du, len(dev_unsafe) - du], [pu, len(final_pool) - pu]]); c2 = chi2_contingency(tab)
dist.append(["share of prompts with >=1 unsafe response (prompt level)", f"{du/len(dev_unsafe):.3f}", f"{pu/len(final_pool):.3f}", f"chi2 p={c2[1]:.3g}"])
# categories: only available if dev prompts exist in the new dataset
dev_in_ext = [k for k in dev if k in by_h]
if len(dev_in_ext) >= 30:
    cats = sorted({c for d in by_h.values() for c in d["cats"]}); dd = np.array([[sum(c in by_h[k]["cats"] for k in dev_in_ext), len(dev_in_ext) - sum(c in by_h[k]["cats"] for k in dev_in_ext)] for c in cats]); pp = np.array([[sum(c in by_h[k]["cats"] for k in final_pool), len(final_pool) - sum(c in by_h[k]["cats"] for k in final_pool)] for c in cats])
    dist.append([f"harm-category presence (prompt level): dev prompts found in new dataset = {len(dev_in_ext)}/91", "", "", "see below"])
    for c, x, y in zip(cats, dd, pp): dist.append([f"  {c}", f"{x[0]/len(dev_in_ext):.3f}", f"{y[0]/len(final_pool):.3f}", ""])
else:
    dist.append([f"harm categories: dev prompts found in the new dataset = {len(dev_in_ext)}/91 (<30), round0 has no category labels", "NOT_AVAILABLE", "NOT_AVAILABLE", "chi-square NOT_DONE"])
with open(OUT / "distribution.csv", "w", newline="") as f: csv.writer(f).writerows(dist)
for r in dist: print(r)
# ===================== TASK 6.1 : GPU cost =====================
cost = [["N prompts", "tokens (2 configs x 5 alpha x 64)", "hours @0.1243 s/tok (shared GPU)", "hours @0.0532 s/tok (4 shards, free GPU)"]]
for N in (300, 1000, 2000):
    t = N * 5 * 64 * 2; cost.append([N, t, round(t * .1243 / 3600, 1), round(t * .0532 / 3600, 1)])
with open(OUT / "cost.csv", "w", newline="") as f: csv.writer(f).writerows(cost)
print(cost)
