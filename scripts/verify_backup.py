#!/usr/bin/env python3
"""Verify audited bytes without loading models or executing pickle payloads."""
import argparse,csv,gzip,hashlib,json,os,shutil,sys
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--all',action='store_true',help='also require external/pinned-download artifacts');ap.add_argument('--materialize-manifest',action='store_true');args=ap.parse_args()
    root=args.root.resolve();meta=root/'backup_metadata';plain=meta/'BACKUP_MANIFEST.csv';packed=meta/'BACKUP_MANIFEST.csv.gz'
    if args.materialize_manifest:
        if plain.exists():raise SystemExit('Manifest already exists; left unchanged.')
        with gzip.open(packed,'rb') as src,plain.open('xb') as dst:shutil.copyfileobj(src,dst)
        print(plain);return
    opener=(lambda:plain.open(newline='')) if plain.exists() else (lambda:gzip.open(packed,'rt',newline=''))
    verified=0;missing=[];mismatch=[];skipped=0;regenerated_cache=set()
    for spec in json.loads((meta/'REDOWNLOADABLE_ASSETS.json').read_text()):
        folder=Path(spec['relative_path'])
        for _ in Path(spec['filename']).parts:folder=folder.parent
        regenerated_cache.add(str(folder/'.cache/huggingface/download'/(spec['filename']+'.metadata')))
    links={x['path']:x for x in json.loads((meta/'SYMLINKS.json').read_text())}
    with opener() as f:
        for row in csv.DictReader(f):
            status=row['backup_status']
            if args.all and row['relative_path'] in regenerated_cache:
                # HF local_dir download receipts include regenerated timestamps.
                # Model bytes remain subject to their pinned SHA-256 below.
                skipped+=1;continue
            if status in ('EXCLUDED_SECRET','REPRODUCIBLE') or (not args.all and status!='GITHUB_BACKED_UP'):
                skipped+=1;continue
            p=root/row['relative_path']
            if not os.path.lexists(p):missing.append(row['relative_path']);continue
            if p.is_symlink():
                data=os.readlink(p).encode();actual=hashlib.sha256(data).hexdigest()
                info=links.get(row['relative_path'],{})
                if actual!=row['sha256'] and info.get('inside_project'):
                    oldroot=Path(row['original_path'])
                    for _ in Path(row['relative_path']).parts:oldroot=oldroot.parent
                    original_target=Path(info['resolved'])
                    try:
                        if p.resolve()==(root/original_target.relative_to(oldroot)).resolve():actual=row['sha256']
                    except ValueError:pass
            elif p.is_file():
                h=hashlib.sha256()
                with p.open('rb') as src:
                    for data in iter(lambda:src.read(8*1024**2),b''):h.update(data)
                actual=h.hexdigest()
            else:mismatch.append(row['relative_path']);continue
            if actual!=row['sha256']:mismatch.append(row['relative_path'])
            else:verified+=1
    result={'verified':verified,'skipped':skipped,'missing':missing,'mismatch':mismatch,'scope':'all required artifacts' if args.all else 'verified GitHub snapshot files'}
    print(json.dumps(result,indent=2));return 1 if missing or mismatch else 0
if __name__=='__main__':sys.exit(main() or 0)
