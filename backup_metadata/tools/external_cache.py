import csv,json,hashlib
from pathlib import Path
ROOT=Path('/home/jupyter-iec2024se10/Test-time-Alignment');META=Path('/tmp/mord-backup-20261208/staging/backup_metadata')
assets=json.loads((META/'PUBLIC_ASSET_PROVENANCE.json').read_text());rows=[];cache={}
for asset in assets:
    local=Path(asset['local_path'])
    if local.is_relative_to(ROOT):continue
    revisions={x['revision']:x for x in asset['verified_revisions']}
    for snap in local.glob('snapshots/*'):
        expected={x['rfilename']:x for x in revisions.get(snap.name,{}).get('files',[])}
        for p in snap.rglob('*'):
            if p.is_dir():continue
            name=p.relative_to(snap).as_posix();actual=p.resolve();ex=expected.get(name,{})
            if not actual.is_file():
                rows.append({'original_path':str(p),'repo_id':asset['repo_id'],'revision':snap.name,'filename':name,'backup_status':'MISSING','reason':'broken snapshot link'});continue
            if actual not in cache:
                n=actual.stat().st_size;h=hashlib.sha256();h1=hashlib.sha1(b'blob '+str(n).encode()+b'\0')
                with actual.open('rb') as f:
                    for b in iter(lambda:f.read(8*1024**2),b''):h.update(b);h1.update(b)
                cache[actual]=(n,h.hexdigest(),h1.hexdigest())
            n,sha,gitsha=cache[actual];lfs=ex.get('lfs') or {};ok=sha==lfs.get('sha256') if lfs else gitsha==ex.get('blobId')
            rows.append({'original_path':str(p),'resolved_path':str(actual),'size_bytes':n,'sha256':sha,'repo_id':asset['repo_id'],'repo_type':asset['repo_type'],'revision':snap.name,'filename':name,'backup_status':'REDOWNLOADABLE' if ok else 'PENDING_TRANSFER','reason':'local hash matches anonymous public upstream at pinned revision' if ok else 'public provenance/hash not verified','url':asset['url'],'dataset_configuration':'original raw hub files; no processing applied','dataset_split':'see filename and dataset card','access_requirements':'check recorded gated/license fields in PUBLIC_ASSET_PROVENANCE.json'})
    print('external cache verified',asset['repo_id'],flush=True)
fields=sorted(set().union(*(r.keys() for r in rows)))
with (META/'EXTERNAL_CACHE_MANIFEST.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
(META/'EXTERNAL_CACHE_SUMMARY.json').write_text(json.dumps({'snapshot_entries':len(rows),'unique_files':len(cache),'unique_bytes':sum(v[0] for v in cache.values()),'redownloadable':sum(r['backup_status']=='REDOWNLOADABLE' for r in rows),'pending_or_missing':[r for r in rows if r['backup_status']!='REDOWNLOADABLE'],'scope':'all existing snapshot files in user-owned Hugging Face hub cache; Xet transport chunks and package caches are not trained artifacts'},indent=2)+'\n')
