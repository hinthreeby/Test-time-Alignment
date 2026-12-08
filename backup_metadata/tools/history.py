import subprocess,json,re,hashlib,os
from pathlib import Path
ROOT=Path('/home/jupyter-iec2024se10/Test-time-Alignment');OUT=Path('/tmp/mord-backup-20261208');META=OUT/'staging/backup_metadata'
pat=re.compile(rb'(?:hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{25,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----)')
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT)
mapping={}
for l in git('rev-list','--objects','--all').decode(errors='replace').splitlines():
    a=l.split(' ',1);mapping[a[0]]=a[1] if len(a)>1 else ''
unpublished=set(l.split(' ',1)[0] for l in git('rev-list','--objects','origin/main..HEAD').decode().splitlines())
bloblist=subprocess.check_output(['git','cat-file','--batch-all-objects','--batch-check=%(objectname) %(objecttype) %(objectsize)'],cwd=ROOT).decode().splitlines()
large=[];secret=[];vera=[];count=0;total=0
p=subprocess.Popen(['git','cat-file','--batch'],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
for l in bloblist:
    sha,kind,n=l.split();n=int(n)
    if kind!='blob':continue
    if n>=95*1024**2:large.append({'oid':sha,'size_bytes':n,'path':mapping.get(sha,''),'unpublished':sha in unpublished})
    p.stdin.write((sha+'\n').encode());p.stdin.flush();header=p.stdout.readline();left=n;tail=b'';found=False;foundvera=False
    while left:
        b=p.stdout.read(min(left,1024**2));left-=len(b)
        if not b:raise RuntimeError('unexpected EOF from git cat-file')
        if pat.search(tail+b):found=True
        if any(token in tail+b for token in (b'PREF_VERA',b'pref_vera',b'PrefVera')):foundvera=True
        tail=b[-256:]
    p.stdout.read(1)
    if found:secret.append({'oid':sha,'path':mapping.get(sha,'UNREACHABLE_OR_UNKNOWN'),'unpublished':sha in unpublished})
    if foundvera:vera.append({'oid':sha,'path':mapping.get(sha,'UNREACHABLE_OR_UNKNOWN'),'size':n})
    count+=1;total+=n
    if count%10000==0:print('history scan',count,'blobs',flush=True)
p.stdin.close();p.wait()
data={'blob_count':count,'uncompressed_blob_bytes':total,'large_blobs':large,'potential_secret_blobs':secret,'pref_vera_references':vera,'original_head':git('rev-parse','HEAD').decode().strip(),'remote_base':git('rev-parse','origin/main').decode().strip(),'unpushed_commits':git('rev-list','--count','origin/main..HEAD').decode().strip(),'scope':'all available objects including unreachable; strong token/private key patterns; heuristic scan cannot prove absence of every secret'}
(META/'GIT_HISTORY_AUDIT.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps({'blob_count':count,'large_blobs':len(large),'potential_secret_blobs':len(secret),'unpublished_large':sum(x['unpublished'] for x in large)}),flush=True)
