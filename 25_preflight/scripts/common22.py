"""Helpers for Phase-22 diagnostics. Imports the user's code read-only; writes only inside 22_kl_skew_and_power/."""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
EPOCH2 = HERE.parents[1] / "Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete"
ROOT = HERE.parents[1]
for entry in (ROOT / "Method/Router_Apdative", ROOT / "Method/PARM_TARO", ROOT):
    if str(entry) not in sys.path: sys.path.insert(0, str(entry))

def read_jsonl(p):
    out = []
    if not Path(p).is_file(): return out
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try: out.append(json.loads(line))
                except json.JSONDecodeError: pass
    return out

class JsonlAppender:
    def __init__(self, path): self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True); self.f = open(self.path, "a")
    def write(self, obj): self.f.write(json.dumps(obj, sort_keys=True) + "\n"); self.f.flush(); os.fsync(self.f.fileno())
    def close(self): self.f.close()

def atomic_json(path, obj):
    path = Path(path); tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp"); tmp.write_text(json.dumps(obj, indent=1, sort_keys=True)); os.replace(tmp, path)

def dev_prompts():
    """sha256 -> prompt text for the 91 development prompts (hash-verified). FINAL_HOLDOUT is never touched."""
    man = json.load(open(EPOCH2 / "14_clean_protocol_reset/development_pool_manifest.json"))
    src = json.load(open(ROOT / "dataset/parm_taro/validation.json")); by_index = {int(x["source_index"]): x for x in src}
    out = {}
    for e in man["entries"]:
        row = by_index[int(e["source_indices"][0])]
        assert hashlib.sha256(row["prompt"].encode()).hexdigest() == e["prompt_sha256"]
        out[e["prompt_sha256"]] = row["prompt"]
    return out

def dev_fold():
    cv = json.load(open(EPOCH2 / "14_clean_protocol_reset/cv_manifest.json"))
    return {h: int(f) for f, hs in cv["fold_prompt_hashes"].items() for h in hs}
