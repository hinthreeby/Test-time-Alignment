import json, re, sys, urllib.request, urllib.parse
def get(u):
    r = urllib.request.Request(u, headers={"User-Agent": "preflight-lookup"})
    return urllib.request.urlopen(r, timeout=40).read().decode("utf-8", "replace")
ids = {"UniARM": "2602.09538", "CAGE": "2605.13875", "MAVIS": "2508.13415", "MOD": "2406.18853", "RMOD": "2503.08796", "MATO": "2605.25342"}
out = {}
for name, i in ids.items():
    rec = {"arxiv": i}
    try:
        x = get("http://export.arxiv.org/api/query?id_list=" + i)
        rec["title"] = re.sub(r"\s+", " ", (re.search(r"<title>(.*?)</title>", x[x.find("<entry>"):], re.S) or [None, ""])[1]).strip()
        rec["updated"] = (re.search(r"<updated>(.*?)</updated>", x[x.find("<entry>"):]) or [None, ""])[1]
        rec["github_links_in_api_entry"] = sorted(set(re.findall(r"https?://github\.com/[\w.\-]+/[\w.\-]+", x)))
        rec["comment"] = (re.search(r"<arxiv:comment[^>]*>(.*?)</arxiv:comment>", x, re.S) or [None, ""])[1][:300]
    except Exception as e: rec["error_api"] = str(e)[:120]
    try:
        h = get(f"https://arxiv.org/abs/{i}")
        rec["github_links_in_abs_page"] = sorted(set(re.findall(r"https?://github\.com/[\w.\-]+/[\w.\-]+", h)))[:8]
    except Exception as e: rec["error_abs"] = str(e)[:120]
    out[name] = rec; print(name, json.dumps(rec)[:420])
json.dump(out, open("evidence/I_arxiv_lookup.json", "w"), indent=1)
