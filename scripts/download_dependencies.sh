#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python - "$root" <<'PY'
import csv,gzip,hashlib,json,sys
from pathlib import Path
from huggingface_hub import hf_hub_download
root=Path(sys.argv[1]);meta=root/'backup_metadata'
assets={x['relative_path']:x for x in json.loads((meta/'REDOWNLOADABLE_ASSETS.json').read_text())}
opener=(meta/'BACKUP_MANIFEST.csv').open if (meta/'BACKUP_MANIFEST.csv').exists() else lambda **kw:gzip.open(meta/'BACKUP_MANIFEST.csv.gz','rt',**kw)
with opener(newline='') as f:
    for row in csv.DictReader(f):
        if row['backup_status']!='REDOWNLOADABLE':continue
        spec=assets[row['relative_path']];dest=root/row['relative_path']
        if dest.exists():
            h=hashlib.sha256()
            with dest.open('rb') as src:
                for b in iter(lambda:src.read(8*1024**2),b''):h.update(b)
            if h.hexdigest()!=row['sha256']:raise SystemExit('Existing different file; refusing overwrite: '+str(dest))
            continue
        localdir=dest
        for _ in Path(spec['filename']).parts:localdir=localdir.parent
        hf_hub_download(repo_id=spec['repo_id'],repo_type=spec['repo_type'],revision=spec['revision'],filename=spec['filename'],local_dir=localdir)
        h=hashlib.sha256()
        with dest.open('rb') as src:
            for b in iter(lambda:src.read(8*1024**2),b''):h.update(b)
        if h.hexdigest()!=row['sha256']:raise SystemExit('Downloaded checksum mismatch: '+str(dest))
        print('Verified',row['relative_path'])
PY
