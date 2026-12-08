import os,json,csv,hashlib,shutil,collections,gzip,stat,subprocess,time
from pathlib import Path
ROOT=Path('/home/jupyter-iec2024se10/Test-time-Alignment');OUT=Path('/tmp/mord-backup-20261208');STAGE=OUT/'staging';META=STAGE/'backup_metadata';LIMIT=95*1024**2
with (META/'BACKUP_MANIFEST.csv').open(newline='') as f: rows=list(csv.DictReader(f));fields=list(rows[0])
by_path={r['relative_path']:r for r in rows}
reviews={
 'Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete/23_external_pool/download/data/Alpaca3-8B/train.jsonl':'false positive: sk- is embedded in a generated image filename (desk-...jpg), not a standalone API token',
 'Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete/20_sparse_guidance_diagnostic/.venv/lib/python3.10/site-packages/python_dateutil-3.0.0.dist-info/RECORD':'false positive: package RECORD base64 SHA-256 digest; environment is separately inventoried',
}
for rel,why in reviews.items():
    if rel in by_path:by_path[rel].update(backup_status='PENDING_TRANSFER',category='experimental_evidence',reason_if_excluded='')
(META/'SECRET_SCAN_REVIEW.json').write_text(json.dumps(reviews,indent=2)+'\n')
(META/'SECRET_EXCLUSIONS.json').write_text(json.dumps([r['relative_path'] for r in rows if r['backup_status']=='EXCLUDED_SECRET'],indent=2)+'\n')
assets=json.loads((META/'PUBLIC_ASSET_PROVENANCE.json').read_text());verified=[]
for asset in assets:
    local=Path(asset['local_path'])
    if not local.is_relative_to(ROOT):continue
    for revision in asset['verified_revisions']:
        for sibling in revision['files']:
            p=local/sibling['rfilename'];rel=p.relative_to(ROOT).as_posix();r=by_path.get(rel)
            if not r or r['backup_status']=='EXCLUDED_SECRET':continue
            lfs=sibling.get('lfs') or {};expected=lfs.get('sha256');ok=False
            if expected:ok=r['sha256']==expected
            elif sibling.get('blobId') and p.is_file() and p.stat().st_size<20*1024**2:
                data=p.read_bytes();ok=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==sibling['blobId']
            if ok:
                verified.append({'relative_path':rel,'repo_id':asset['repo_id'],'repo_type':asset['repo_type'],'revision':revision['revision'],'filename':sibling['rfilename'],'sha256':r['sha256'],'url':asset['url'],'license':revision.get('license'),'access':'anonymous API metadata verified; download may be subject to upstream license/gating','local_path':str(p),'dataset_config':'N/A','dataset_split':'N/A'})
                if int(r['size_bytes'])>=LIMIT:r.update(backup_status='REDOWNLOADABLE',backup_destination=asset['url']+'/tree/'+revision['revision'],reason_if_excluded='exact local weight SHA-256 matches public upstream LFS object at pinned revision',priority='P3')
(META/'REDOWNLOADABLE_ASSETS.json').write_text(json.dumps(verified,indent=2)+'\n')

venvs=collections.defaultdict(list)
for r in rows:
    if '/.venv/' in r['relative_path']:
        prefix=r['relative_path'].split('/.venv/',1)[0]+'/.venv';venvs[prefix].append(r)
        r.update(category='installed_virtual_environment',priority='P3',backup_status='REPRODUCIBLE',backup_destination='environment lock metadata',reason_if_excluded='installed virtual environment; package metadata and source modifications captured separately')
for prefix,items in venvs.items():
    dest=META/'environment/project-venv';dest.mkdir(exist_ok=True)
    cfg=ROOT/prefix/'pyvenv.cfg'
    if cfg.exists():shutil.copy2(cfg,dest/'pyvenv.cfg')
    packages=[];changes=[]
    for site in (ROOT/prefix).glob('lib/python*/site-packages'):
        for info in site.glob('*.dist-info'):
            pkg={'directory':info.name};meta=info/'METADATA'
            if meta.exists():
                for line in meta.read_text(errors='replace').splitlines():
                    if line.startswith('Name: '):pkg['name']=line[6:]
                    elif line.startswith('Version: '):pkg['version']=line[9:]
            packages.append(pkg)
            record=info/'RECORD'
            if not record.exists():continue
            import base64
            for fields2 in csv.reader(record.open(newline='')):
                if len(fields2)<2 or not fields2[0].endswith(('.py','.json','.pyi','.yaml','.toml')) or not fields2[1].startswith('sha256='):continue
                p=(site/fields2[0]).resolve()
                if not p.is_relative_to(ROOT/prefix) or not p.is_file():continue
                actual=hashlib.sha256(p.read_bytes()).digest()
                if base64.urlsafe_b64encode(actual).decode().rstrip('=')!=fields2[1][7:].rstrip('='):
                    target=dest/'modified_packages'/p.relative_to(ROOT/prefix);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target);changes.append(str(p.relative_to(ROOT/prefix)))
    (dest/'pip-freeze.txt').write_text(''.join(f"{p['name']}=={p['version']}\n" for p in packages if 'name' in p and 'version' in p))
    (dest/'packages.json').write_text(json.dumps(packages,indent=2)+'\n');(dest/'modified-packages.json').write_text(json.dumps(changes,indent=2)+'\n')

def batch_group(r):
    p=r['relative_path'];s=Path(p).suffix
    if r['category']=='weights_or_training_state' or re_has(p,('adapter_config','trainer_state','tokenizer','special_tokens','model.safetensors.index','training_args')):return 1
    if p.startswith('dataset/') or s in ('.arrow','.parquet'):return 2
    if s in ('.py','.sh','.ipynb') and ('peft/' in p or 'transformers/' in p):return 3
    if s in ('.py','.sh','.ipynb'):return 4
    if s in ('.jsonl','.csv','.tsv','.json') and ('result' in p or 'cache' in p):return 5
    if s in ('.log','.txt') or 'tfevents' in p or 'wandb' in p:return 6
    return 7
def re_has(p,words):return any(w in p for w in words)
eligible=[];archive=[]
for r in rows:
    if r['backup_status'] in ('EXCLUDED_SECRET','REPRODUCIBLE','REDOWNLOADABLE','FAILED'):continue
    p=ROOT/r['relative_path']
    archive.append(r['relative_path'])
    if int(r['size_bytes'])>=LIMIT:continue
    if r['category']=='special_file':continue
    dest=STAGE/r['relative_path'];dest.parent.mkdir(parents=True,exist_ok=True)
    if p.is_symlink():
        if not os.path.lexists(dest):dest.symlink_to(os.readlink(p))
        elif dest.is_symlink():
            if os.readlink(dest)!=os.readlink(p):raise RuntimeError('symlink conflict '+str(dest))
        else:raise RuntimeError('file conflict at symlink '+str(dest))
    else:
        shutil.copy2(p,dest)
        # compare snapshot to audited bytes before it can enter any commit
        h=hashlib.sha256()
        with dest.open('rb') as f:
            for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
        if h.hexdigest()!=r['sha256']:
            r.update(backup_status='FAILED',reason_if_excluded='source changed or copy checksum mismatch');continue
    r['backup_destination']='origin:backup/20261208-postmaster (pending verified push)'
    eligible.append({'path':r['relative_path'],'size':int(r['size_bytes']),'sha256':r['sha256'],'group':batch_group(r)})
    if len(eligible)%20000==0:print('copied and verified',len(eligible),'files',flush=True)

# Replace the gitlink only in the staging index. Its current source is included in a source batch.
subprocess.run(['git','update-index','--force-remove','--','Method/MOD'],cwd=STAGE,check=True)
subprocess.run(['git','config','user.name','Research Backup'],cwd=STAGE,check=True)
subprocess.run(['git','config','user.email','backup@localhost'],cwd=STAGE,check=True)
hist=META/'history';hist.mkdir(exist_ok=True)
shutil.copy2(OUT/'private/unpushed-commits.bundle',hist/'unpushed-commits.bundle')
(META/'MANIFEST_FORMAT.md').write_text('The complete BACKUP_MANIFEST.csv exceeds the 95 MiB Git safety limit. Its exact content is stored losslessly as BACKUP_MANIFEST.csv.gz. Restore with: python3 scripts/verify_backup.py --materialize-manifest. relative_path, original_path, restore_path refer to the audited source snapshot. Metadata-generated files are recorded separately in METADATA_SHA256SUMS. PENDING_TRANSFER is not an offsite backup.\n')
with (META/'BACKUP_MANIFEST.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
with (META/'BACKUP_MANIFEST.csv').open('rb') as src,gzip.open(META/'BACKUP_MANIFEST.csv.gz','wb',compresslevel=6) as dst:shutil.copyfileobj(src,dst)
large=[r for r in rows if int(r['size_bytes'])>=LIMIT]
with (META/'LARGE_FILES.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(large)
(OUT/'archive-files.json').write_text(json.dumps(archive))
with (OUT/'archive-files.nul').open('wb') as f:
    for rel in archive:f.write(rel.encode()+b'\0')
eligible.sort(key=lambda r:(r['group'],r['path']))
plans=[];batch=[];size=0;group=None
for r in eligible:
    if batch and (size+r['size']>230*1024**2 or group!=r['group']):
        plans.append({'id':len(plans)+1,'group':group,'bytes':size,'files':batch});batch=[];size=0
    group=r['group'];batch.append(r);size+=r['size']
if batch:plans.append({'id':len(plans)+1,'group':group,'bytes':size,'files':batch})
(OUT/'BATCH_PLAN.json').write_text(json.dumps(plans))
(META/'BATCH_PLAN_SUMMARY.json').write_text(json.dumps([{'id':b['id'],'group':b['group'],'bytes':b['bytes'],'files':len(b['files'])} for b in plans],indent=2)+'\n')
progress={'repository':'https://github.com/hinthreeby/Test-time-Alignment.git','branch':'backup/20261208-postmaster','public_upload_explicitly_authorized':True,'lfs':'not used: free quota cannot be verified; billing API HTTP 404 insufficient user scope','status':'PREPARED','batches':[],'planned_batches':len(plans),'planned_files':len(eligible),'planned_bytes':sum(r['size'] for r in eligible),'remaining_files':len(eligible),'errors':[]}
(META/'BACKUP_PROGRESS.json').write_text(json.dumps(progress,indent=2)+'\n')
print(json.dumps({'eligible':len(eligible),'batches':len(plans),'bytes':progress['planned_bytes'],'redownloadable_large':sum(r['backup_status']=='REDOWNLOADABLE' for r in large),'pending_large':sum(r['backup_status']!='REDOWNLOADABLE' for r in large),'archive_bytes':sum(int(by_path[p]['size_bytes']) for p in archive)}),flush=True)
