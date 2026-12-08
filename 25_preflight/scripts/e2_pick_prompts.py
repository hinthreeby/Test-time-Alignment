"""Pick E2 prompts: 20 hashes (seed 20261124) from the untouched Beavertails remainder (evidence/remaining_4245_hashes.json), text from the untrusted PKU download.
Run:  python3 -I e2_pick_prompts.py --download <23/download> --hashes <remaining json> --out <e2_prompts.json>"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--download", required=True); ap.add_argument("--hashes", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
rem = sorted(json.load(open(a.hashes))["hashes"]); rng = np.random.default_rng(20261124); pick = set(rng.choice(rem, 20, replace=False).tolist()); found = {}
for m in ("Alpaca-7B", "Alpaca2-7B", "Alpaca3-8B"):
    for s in ("train", "test"):
        for line in open(Path(a.download) / "data" / m / f"{s}.jsonl", encoding="utf-8"):
            pr = str(json.loads(line)["prompt"]); hh = hashlib.sha256(pr.encode()).hexdigest()
            if hh in pick: found[hh] = pr
assert len(found) == 20
order = sorted(found); rng.shuffle(order)
json.dump({"seed": 20261124, "n": 20, "items": [{"prompt_id": f"e2_p{i:02d}", "prompt_sha256": h, "prompt": found[h]} for i, h in enumerate(order)]}, open(a.out, "w"), indent=0)
print("ok", len(found))
