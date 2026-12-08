import os,json,csv,hashlib,subprocess,shutil,time,gzip
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');STAGE=OUT/'staging';SOURCE=OUT/'source-staging';META=STAGE/'backup_metadata';PROGRESS=META/'BACKUP_PROGRESS.json'
while True:
    progress=json.loads(PROGRESS.read_text())
    if progress['status']=='DATA_BATCHES_VERIFIED':break
    if progress['status']=='PUSH_BLOCKED':raise SystemExit('Primary push is blocked; inspect progress before continuing')
    time.sleep(10)
print('Primary batches finished; integrating recovered research artifacts',flush=True)
cmd=['git','-c','credential.helper=','-c','credential.helper=!gh auth git-credential','fetch','--no-auto-gc','origin','refs/heads/backup/20261208-source:refs/remotes/origin/backup/20261208-source']
subprocess.run(cmd,cwd=STAGE,check=True)
extra=[]
for folder in ('recovered_external','recovered_git'):
    for src in sorted((SOURCE/folder).rglob('*')):
        if src.is_dir() and not src.is_symlink():continue
        rel=src.relative_to(SOURCE);dest=STAGE/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        if src.is_symlink():
            if not os.path.lexists(dest):dest.symlink_to(os.readlink(src))
            data=os.readlink(src).encode()
        else:
            shutil.copy2(src,dest);data=dest.read_bytes()
        extra.append({'path':str(rel),'size':len(data),'sha256':hashlib.sha256(data).hexdigest(),'group':8})
plans=json.loads((OUT/'BATCH_PLAN.json').read_text());batch=[];size=0;newplans=[]
for r in extra:
    if batch and size+r['size']>230*1024**2:newplans.append({'id':len(plans)+len(newplans)+1,'group':8,'bytes':size,'files':batch});batch=[];size=0
    batch.append(r);size+=r['size']
if batch:newplans.append({'id':len(plans)+len(newplans)+1,'group':8,'bytes':size,'files':batch})
(OUT/'BATCH_PLAN.json').write_text(json.dumps(plans+newplans))
progress.update(planned_batches=len(plans)+len(newplans),planned_files=progress['planned_files']+len(extra),planned_bytes=progress['planned_bytes']+sum(r['size'] for r in extra),remaining_files=len(extra),status='RECOVERED_FILES_PREPARED')
PROGRESS.write_text(json.dumps(progress,indent=2)+'\n')
subprocess.run(['python3',str(OUT/'push_batches.py')],check=True)
print('ALL PRIMARY AND RECOVERED DATA VERIFIED',flush=True)
