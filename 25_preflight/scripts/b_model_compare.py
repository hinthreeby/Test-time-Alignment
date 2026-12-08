import json, hashlib, os, urllib.request
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "preflight"}), timeout=60).read()
out = {}
for local, hf in (("models/alpaca-7b-reproduced", "PKU-Alignment/alpaca-7b-reproduced"), ("models/beaver-7b-v1.0-reward", "PKU-Alignment/beaver-7b-v1.0-reward"), ("models/beaver-7b-v1.0-cost", "PKU-Alignment/beaver-7b-v1.0-cost")):
    info = json.loads(get(f"https://huggingface.co/api/models/{hf}?blobs=true")); sib = {s["rfilename"]: s for s in info["siblings"]}; rec = {"hf_sha": info.get("sha"), "hf_lastModified": info.get("lastModified"), "files": {}}
    for f in sorted(os.listdir(local)):
        p = os.path.join(local, f)
        if f in sib and os.path.isfile(p):
            ls = os.path.getsize(p); hs = sib[f].get("size"); lfs = (sib[f].get("lfs") or {}).get("sha256")
            rec["files"][f] = {"local_bytes": ls, "hf_bytes": hs, "size_equal": ls == hs, "hf_lfs_sha256": lfs}
    for f in ("config.json",):
        if os.path.isfile(os.path.join(local, f)):
            rec["config_sha256_local"] = hashlib.sha256(open(os.path.join(local, f), "rb").read()).hexdigest(); rec["config_sha256_hf"] = hashlib.sha256(get(f"https://huggingface.co/{hf}/resolve/main/{f}")).hexdigest()
    rec["all_weight_sizes_equal"] = all(v["size_equal"] for k, v in rec["files"].items() if k.endswith((".safetensors", ".bin"))) and any(k.endswith((".safetensors", ".bin")) for k in rec["files"])
    out[local] = rec
    print(local, "config equal:", rec.get("config_sha256_local") == rec.get("config_sha256_hf"), "weight sizes equal:", rec["all_weight_sizes_equal"], "n_files", len(rec["files"]))
json.dump(out, open("25_preflight/evidence/B_model_vs_hf.json", "w"), indent=1)
