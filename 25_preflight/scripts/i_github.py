import json, urllib.request, urllib.parse, re
def get(u):
    r = urllib.request.Request(u, headers={"User-Agent": "preflight-lookup"}); return urllib.request.urlopen(r, timeout=40).read().decode("utf-8", "replace")
def meta(repo):
    d = json.loads(get(f"https://api.github.com/repos/{repo}")); lic = (d.get("license") or {}).get("spdx_id")
    try: readme = get(f"https://raw.githubusercontent.com/{repo}/{d['default_branch']}/README.md")
    except Exception: readme = ""
    return {"repo": repo, "license": lic, "pushed_at": d.get("pushed_at"), "stars": d.get("stargazers_count"), "mentions_checkpoint_or_hf": bool(re.search(r"huggingface\.co|checkpoint", readme, re.I)), "mentions_PKU_SafeRLHF": bool(re.search(r"PKU|Safe-?RLHF|safety", readme, re.I)), "mentions_HV_or_MIP": bool(re.search(r"hypervolume|\bHV\b|\bMIP\b", readme)), "readme_chars": len(readme)}
out = {}
for r in ["5-Jeremy/MAVIS"]:
    try: out[r] = meta(r)
    except Exception as e: out[r] = {"error": str(e)[:100]}
queries = {"UniARM": "UniARM", "CAGE": "common-agency multi-objective test-time alignment", "MOD": "MOD decoding-time language model alignment multiple objectives", "RMOD": "robust multi-objective controlled decoding", "MATO": "MATO multi-objective personalized alignment test-time optimization"}
for name, q in queries.items():
    try:
        d = json.loads(get("https://api.github.com/search/repositories?per_page=4&q=" + urllib.parse.quote(q)))
        out[name + "_search"] = [(x["full_name"], x["pushed_at"][:10], x["stargazers_count"]) for x in d.get("items", [])]
    except Exception as e: out[name + "_search"] = {"error": str(e)[:100]}
for r in ["srzer/MOD", "5-Jeremy/MAVIS", "Baijiong-Lin/PARM", "Yuancheng-Xu/GenARM"]:
    try: out.setdefault(r, meta(r))
    except Exception as e: out[r] = {"error": str(e)[:100]}
json.dump(out, open("evidence/I_github_lookup.json", "w"), indent=1); print(json.dumps(out, indent=1)[:3500])
