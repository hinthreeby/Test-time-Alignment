import os,json,csv,hashlib,subprocess,time,re,zipfile
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');STAGE=OUT/'staging';META=STAGE/'backup_metadata';BRANCH='backup/20261208-postmaster'
PROGRESS=META/'BACKUP_PROGRESS.json';PLAN=OUT/'BATCH_PLAN.json';LIMIT=95*1024**2
labels={1:'trained adapters and checkpoint components',2:'custom and processed research datasets',3:'custom PEFT implementations',4:'research methods and source code',5:'raw experiments reward caches and metrics',6:'training and evaluation logs',7:'research configurations documentation and remaining artifacts',8:'recovered external experiments and orphaned VARM implementations'}
pat=re.compile(rb'(?<![A-Za-z0-9_-])(?:hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{25,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----)')
def git(*args,check=True,network=False):
    prefix=['git']
    if network:prefix+=['-c','credential.helper=','-c','credential.helper=!gh auth git-credential']
    p=subprocess.run(prefix+list(args),cwd=STAGE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    out=(p.stdout+p.stderr).decode(errors='replace')
    if check and p.returncode:raise RuntimeError(out[-6000:])
    return p.returncode,out
def save():
    tmp=PROGRESS.with_suffix('.json.tmp');tmp.write_text(json.dumps(progress,indent=2)+'\n');tmp.replace(PROGRESS)
def remote():
    _,out=git('ls-remote','--heads','origin','refs/heads/'+BRANCH,network=True)
    return out.split()[0] if out.strip() else None
def contains(commit,head):
    return bool(head) and git('merge-base','--is-ancestor',commit,head,check=False)[0]==0
def scan(p):
    if p.is_symlink():return
    # Binary tensor payloads cannot be credentials. Inspect serialized metadata without unpickling.
    if p.suffix=='.safetensors':
        with p.open('rb') as f:
            n=int.from_bytes(f.read(8),'little')
            if n>64*1024**2 or n+8>p.stat().st_size:raise RuntimeError('invalid safetensors header: '+str(p.relative_to(STAGE)))
            data=f.read(n)
        header=json.loads(data);end=p.stat().st_size-8-n
        for key,value in header.items():
            if key=='__metadata__':continue
            offsets=value.get('data_offsets',[])
            if len(offsets)!=2 or not 0<=offsets[0]<=offsets[1]<=end:raise RuntimeError('truncated tensor '+str(p.relative_to(STAGE)))
        if pat.search(data):raise RuntimeError('potential secret in tensor header '+str(p.relative_to(STAGE)))
        return
    if p.suffix in ('.bin','.pt','.pth') and p.stat().st_size>4*1024**2:
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    if '/data/' not in info.filename and info.file_size<16*1024**2:
                        if pat.search(z.read(info)):raise RuntimeError('potential secret in checkpoint metadata '+str(p.relative_to(STAGE)))
        else:
            with p.open('rb') as f:
                if pat.search(f.read(1024**2)):raise RuntimeError('potential secret in binary metadata '+str(p.relative_to(STAGE)))
        return
    tail=b''
    with p.open('rb') as f:
        for data in iter(lambda:f.read(1024**2),b''):
            if pat.search(tail+data):raise RuntimeError('potential secret requiring review: '+str(p.relative_to(STAGE)))
            tail=data[-256:]

progress=json.loads(PROGRESS.read_text());plans=json.loads(PLAN.read_text())
remotehead=remote()
for entry in progress['batches']:
    if entry['push_status']=='VERIFIED' and entry.get('commit') and not contains(entry['commit'],remotehead):raise RuntimeError('remote no longer contains previously verified commit; stop safely')
existing={x['batch_id']:x for x in progress['batches']}
for batch in plans:
    number=batch['id'];entry=existing.get(number)
    if entry and entry['push_status']=='VERIFIED':continue
    print('BATCH',number,'files',len(batch['files']),'MiB',round(batch['bytes']/1024**2,2),flush=True)
    if not entry or not entry.get('commit'):
        for item in batch['files']:
            p=STAGE/item['path']
            if not os.path.lexists(p):raise RuntimeError('missing prepared file '+item['path'])
            if p.lstat().st_size>=LIMIT:raise RuntimeError('file exceeds safe Git limit '+item['path'])
            scan(p)
        pathlist=OUT/'current-batch.nul'
        pathlist.write_bytes(b''.join(x['path'].encode()+b'\0' for x in batch['files']))
        git('--literal-pathspecs','add','-f','--pathspec-from-file='+str(pathlist),'--pathspec-file-nul')
        _,deletions=git('diff','--cached','--name-only','--diff-filter=D')
        if any(p and p!='Method/MOD' for p in deletions.splitlines()):raise RuntimeError('unexpected staged deletion: '+deletions)
        _,numstat=git('diff','--cached','--stat');(OUT/f'batch-{number:03d}-staged-stat.txt').write_text(numstat)
        if git('diff','--cached','--quiet',check=False)[0]!=0:
            git('commit','-m',f'backup(batch-{number:03d}): preserve {labels[batch["group"]]}')
        _,head=git('rev-parse','HEAD');head=head.strip()
        entry={'batch_id':number,'commit':head,'branch':BRANCH,'number_of_files':len(batch['files']),'total_size':batch['bytes'],'push_status':'COMMITTED_PENDING_PUSH','verification_status':'NOT_VERIFIED','error_messages':[]}
        progress['batches'].append(entry);save()
    head=entry['commit']
    errors=[]
    for attempt in range(2):
        rc,out=git('push','--porcelain','origin',head+':refs/heads/'+BRANCH,network=True,check=False)
        (OUT/f'batch-{number:03d}-push.txt').write_text(out)
        if rc==0:
            actual=remote()
            if actual!=head:raise RuntimeError('remote head mismatch after push')
            entry.update(push_status='VERIFIED',verification_status='LS_REMOTE_MATCH',remote_commit=actual)
            progress.update(status='IN_PROGRESS',latest_verified_commit=head,remaining_files=progress['planned_files']-sum(e['number_of_files'] for e in progress['batches'] if e['push_status']=='VERIFIED'))
            save();print('VERIFIED',number,head,flush=True);break
        errors.append(out[-3000:]);entry['error_messages']=errors;save()
        if attempt==0:time.sleep(2)
    else:
        progress['status']='PUSH_BLOCKED';progress['errors'].append({'batch':number,'error':errors[-1]});save();raise RuntimeError('push failed twice; progress preserved')
progress['status']='DATA_BATCHES_VERIFIED';save();print('ALL DATA BATCHES VERIFIED',flush=True)
