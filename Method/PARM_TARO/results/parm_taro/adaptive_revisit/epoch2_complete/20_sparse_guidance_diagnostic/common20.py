"""Shared helpers for Phase-20 GPU jobs. Imports the user's code (read-only); never writes outside 20_sparse_guidance_diagnostic/."""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPOCH2 = HERE.parent                                   # .../results/parm_taro/adaptive_revisit/epoch2_complete (READ ONLY)
ROOT = HERE.parents[6]                                 # Test-time-Alignment
for entry in (ROOT / "Method/Router_Apdative", ROOT / "Method/PARM_TARO", ROOT):
    if str(entry) not in sys.path: sys.path.insert(0, str(entry))

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()

def read_jsonl(p: Path):
    out = []
    if not Path(p).is_file(): return out
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try: out.append(json.loads(line))
                except json.JSONDecodeError: pass   # truncated tail from an interrupted write
    return out

class JsonlAppender:
    def __init__(self, path: Path): self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True); self.f = open(self.path, "a")
    def write(self, obj):
        self.f.write(json.dumps(obj, sort_keys=True) + "\n"); self.f.flush(); os.fsync(self.f.fileno())
    def close(self): self.f.close()

def atomic_json(path: Path, obj):
    path = Path(path); tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp"); tmp.write_text(json.dumps(obj, indent=1, sort_keys=True)); os.replace(tmp, path)

def dev_cases(smoke: bool = False):
    """91 development prompts x 5 alpha (development_pool_manifest.json; text from dataset/parm_taro/validation.json, hash-verified)."""
    man = json.load(open(EPOCH2 / "14_clean_protocol_reset/development_pool_manifest.json"))
    val = {r["sample_id"]: r for r in json.load(open(ROOT / "dataset/parm_taro/validation.json"))}
    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    entries = sorted(man["entries"], key=lambda e: e["prompt_sha256"])
    cases = []
    for rank, e in enumerate(entries):
        rec = val[e["sample_ids"][0]]
        assert hashlib.sha256(rec["prompt"].encode()).hexdigest() == e["prompt_sha256"], "prompt hash mismatch"
        for ai, a in enumerate(alphas):
            cases.append({"case_id": f"d20_p{rank:03d}_a{ai}", "prompt": rec["prompt"], "prompt_sha256": e["prompt_sha256"], "sample_id": e["sample_ids"][0],
                          "alpha_helpfulness": a, "requested_alpha": [a, round(1 - a, 2)], "fold": rank % 3})
    if smoke:
        cases = [c for c in cases if c["case_id"].startswith(("d20_p000", "d20_p001")) and c["alpha_helpfulness"] in (0.0, 1.0)]
    return cases
