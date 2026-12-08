import os,json,csv,subprocess,hashlib,shutil,re,time
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');DEST=OUT/'source-staging';MAIN=OUT/'staging';HOME=Path('/home/jupyter-iec2024se10');TRASH=HOME/'.local/share/Trash';BRANCH='backup/20261208-source'
names=['peft_vera_reference','PGC-PARM-ver3','stch_steps250_seed42','stch_smoke5_seed42','seed_42']
pat=re.compile(rb'(?<![A-Za-z0-9_-])(?:hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{25,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----)')
def git(*args,network=False):
    cmd=['git']
    if network:cmd+=['-c','credential.helper=','-c','credential.helper=!gh auth git-credential']
    p=subprocess.run(cmd+list(args),cwd=DEST,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:raise RuntimeError((p.stdout+p.stderr).decode(errors='replace')[-3000:])
    return p.stdout.decode(errors='replace')
rows=[];provenance=[]
for name in names:
    folder=TRASH/'files'/name;info=TRASH/'info'/(name+'.trashinfo');text=info.read_text();original=next(l[5:] for l in text.splitlines() if l.startswith('Path='))
    if not original.startswith('/home/jupyter-iec2024se10/Test-time-Alignment/'):raise RuntimeError('outside authorized research project')
    provenance.append({'trash_path':str(folder),'original_project_path':original,'trash_info':text,'reason':'recover research artifacts whose Trash metadata proves they originated in this project'})
    for base,ds,fs in os.walk(folder):
        ds[:]=[d for d in ds if d not in ('.git','__pycache__')]
        for fn in fs:
            p=Path(base)/fn
            if p.suffix=='.pyc' or p.is_symlink():continue
            data=p.read_bytes();rel=Path('recovered_external')/name/p.relative_to(folder)
            if pat.search(data):raise RuntimeError('external source potential secret; review '+str(rel))
            dest=DEST/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
            sha=hashlib.sha256(data).hexdigest();n=len(data)
            rows.append({'relative_path':str(rel),'original_path':str(p),'original_project_path':str(Path(original)/p.relative_to(folder)),'size_bytes':n,'sha256':sha,'priority':'P0' if p.suffix in ('.bin','.pt','.safetensors','.jsonl','.arrow') else 'P1','backup_status':'PENDING_TRANSFER','backup_destination':BRANCH,'restore_path':str(Path(original).relative_to('/home/jupyter-iec2024se10/Test-time-Alignment')/p.relative_to(folder))})
meta=MAIN/'backup_metadata';(meta/'RECOVERED_EXTERNAL_PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n')
batch=[];size=0;batches=[]
for r in rows:
    if r['size_bytes']>=95*1024**2:continue
    if batch and size+r['size_bytes']>230*1024**2:batches.append(batch);batch=[];size=0
    batch.append(r);size+=r['size_bytes']
if batch:batches.append(batch)
progress=[]
for i,b in enumerate(batches,1):
    paths=OUT/'external-current.nul';paths.write_bytes(b''.join(r['relative_path'].encode()+b'\0' for r in b));git('--literal-pathspecs','add','-f','--pathspec-from-file='+str(paths),'--pathspec-file-nul')
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=DEST).returncode:
        git('commit','-m',f'backup(recovered-{i:02d}): preserve deleted project experiments and checkpoints found in user Trash')
    commit=git('rev-parse','HEAD').strip()
    for attempt in range(2):
        try:git('push','--porcelain','origin','HEAD:refs/heads/'+BRANCH,network=True);break
        except RuntimeError as e:
            (OUT/f'recovery-push-error-{i}-{attempt}.txt').write_text(str(e))
            if attempt:raise
            time.sleep(2)
    if git('ls-remote','--heads','origin','refs/heads/'+BRANCH,network=True).split()[0]!=commit:raise RuntimeError('recovery remote mismatch')
    for r in b:r['backup_status']='GITHUB_BACKED_UP'
    progress.append({'batch_id':'recovered-'+str(i),'commit':commit,'files':len(b),'bytes':sum(r['size_bytes'] for r in b),'push_status':'VERIFIED'})
    print('external recovered batch',i,commit,flush=True)
with (meta/'RECOVERED_EXTERNAL_MANIFEST.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(meta/'RECOVERED_EXTERNAL_PROGRESS.json').write_text(json.dumps({'branch':BRANCH,'batches':progress,'files':len(rows),'bytes':sum(r['size_bytes'] for r in rows),'pending':[r for r in rows if r['backup_status']!='GITHUB_BACKED_UP'],'restoration':'separate recovered_external directory; original working tree and Trash remain unchanged'},indent=2)+'\n')
print('external recovery complete',len(rows),'files',sum(r['size_bytes'] for r in rows),'bytes',flush=True)
