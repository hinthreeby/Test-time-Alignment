import os,json,csv,subprocess,hashlib,shutil,re,ast,time
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');META=OUT/'staging/backup_metadata';SRC=Path('/home/jupyter-iec2024se10/Test-time-Alignment');DEST=OUT/'source-staging';BRANCH='backup/20261208-source'
def git(*args,network=False,cwd=SRC):
    cmd=['git']
    if network:cmd+=['-c','credential.helper=','-c','credential.helper=!gh auth git-credential']
    p=subprocess.run(cmd+list(args),cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:raise RuntimeError((p.stdout+p.stderr).decode(errors='replace')[-3000:])
    return p.stdout
module=ast.parse((OUT/'audit.py').read_text());pattern=None
for node in module.body:
    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PAT' for t in node.targets):pattern=re.compile(ast.literal_eval(node.value.args[0]));break
oids=(OUT/'private/git-unreachable.oids').read_text().splitlines();findings=[]
for oid in oids:
    kind=git('cat-file','-t',oid).decode().strip()
    if kind!='blob':continue
    data=git('cat-file','blob',oid)
    if pattern.search(data):findings.append({'oid':oid,'size':len(data)})
if findings:
    (META/'GIT_RESCUE_SECRET_REVIEW_REQUIRED.json').write_text(json.dumps(findings,indent=2)+'\n');raise RuntimeError('Potential secrets in rescued objects; review before uploading')
rows=[];chosen=[]
trees=json.loads((META/'GIT_RESCUE_VARM_TREES.json').read_text())
for tree,source in trees.items():
    for record in git('ls-tree','-rz',tree).split(b'\0'):
        if not record:continue
        header,path=record.split(b'\t',1);mode,kind,oid=header.decode().split();path=path.decode()
        if kind!='blob':continue
        rel=Path('recovered_git/VARM')/tree/path;dest=DEST/rel;dest.parent.mkdir(parents=True,exist_ok=True);data=git('cat-file','blob',oid)
        if mode=='120000':
            if not os.path.lexists(dest):dest.symlink_to(data.decode())
        else:dest.write_bytes(data);dest.chmod(0o755 if mode=='100755' else 0o644)
        rows.append({'relative_path':str(rel),'source_tree':tree,'source_blob':oid,'original_path':'test/VARM/'+path,'size_bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'backup_status':'PENDING_TRANSFER','backup_destination':BRANCH});chosen.append(str(rel))
packid=(OUT/'private/unreachable-pack-id.txt').read_text().strip()
for suffix in ('.pack','.idx'):
    src=OUT/'private'/('unreachable-rescue-'+packid+suffix)
    if src.stat().st_size>=95*1024**2:raise RuntimeError('Rescue pack exceeds Git safe limit; keep external')
    rel=Path('backup_metadata/history')/src.name;dest=DEST/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);shutil.copy2(src,META/'history'/src.name);chosen.append(str(rel))
paths=OUT/'rescue-vera-paths.nul';paths.write_bytes(b''.join(x.encode()+b'\0' for x in chosen));git('--literal-pathspecs','add','-f','--pathspec-from-file='+str(paths),'--pathspec-file-nul',cwd=DEST)
git('commit','-m','backup(rescue): preserve orphaned VARM implementations checkpoints and unreachable Git objects',cwd=DEST)
commit=git('rev-parse','HEAD',cwd=DEST).decode().strip()
for attempt in range(2):
    try:git('push','--porcelain','origin','HEAD:refs/heads/'+BRANCH,cwd=DEST,network=True);break
    except RuntimeError:
        if attempt:raise
        time.sleep(2)
actual=git('ls-remote','--heads','origin','refs/heads/'+BRANCH,cwd=DEST,network=True).decode().split()[0]
if actual!=commit:raise RuntimeError('rescue remote mismatch')
for r in rows:r['backup_status']='GITHUB_BACKED_UP'
with (META/'GIT_RESCUE_MANIFEST.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
result={'branch':BRANCH,'commit':commit,'files':len(rows),'file_bytes':sum(r['size_bytes'] for r in rows),'orphan_objects':len(oids),'pack_id':packid,'secret_scan':'same source audit pattern; no potential credentials detected among unreachable blobs','push_status':'VERIFIED','reason':'PREF_VERA custom source missing from working tree and reachable Git history; recovered exact bytes from orphaned trees','variants':trees}
(META/'GIT_RESCUE_PROGRESS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
