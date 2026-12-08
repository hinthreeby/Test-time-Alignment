import os,json,csv,subprocess,shutil,hashlib,re,time
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');MAIN=OUT/'staging';DEST=OUT/'source-staging';ROOT=Path('/home/jupyter-iec2024se10/Test-time-Alignment');BRANCH='backup/20261208-source'
def git(*a,network=False):
    args=['git']
    if network:args+=['-c','credential.helper=','-c','credential.helper=!gh auth git-credential']
    p=subprocess.run(args+list(a),cwd=DEST,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:raise RuntimeError((p.stdout+p.stderr).decode(errors='replace')[-4000:])
    return p.stdout.decode(errors='replace')
DEST.mkdir(exist_ok=True)
if not (DEST/'.git').exists():
    git('init');git('remote','add','origin','https://github.com/hinthreeby/Test-time-Alignment.git');git('-c','gc.auto=0','fetch','--no-auto-gc','--no-tags',str(ROOT),'refs/remotes/origin/main');git('switch','-c',BRANCH,'FETCH_HEAD')
for k,v in [('gc.auto','0'),('filter.lfs.process',''),('filter.lfs.clean','cat'),('filter.lfs.smudge','cat'),('filter.lfs.required','false'),('user.name','Research Backup'),('user.email','backup@localhost')]:git('config',k,v)
git('update-index','--force-remove','--','Method/MOD')
chosen=[]
with (MAIN/'backup_metadata/BACKUP_MANIFEST.csv').open(newline='') as f:
    for r in csv.DictReader(f):
        p=Path(r['relative_path']);name=p.name.lower();n=int(r['size_bytes'])
        if r['backup_status'] in ('REPRODUCIBLE','EXCLUDED_SECRET','FAILED') or n>=95*1024**2:continue
        if p.suffix.lower() not in ('.py','.sh','.md','.rst','.txt','.yml','.yaml','.toml','.cfg','.ini','.ipynb','.tex','.bib','.json') and name not in ('license','license.txt','setup.cfg','.gitignore','.gitattributes'):continue
        if p.suffix.lower()=='.json' and not any(x in name for x in ('config','protocol','manifest','metadata','hyperparam')):continue
        if n>5*1024**2:continue
        # All Method/MOD source and license files will replace its incomplete gitlink.
        src=MAIN/p
        if not src.is_file() or src.is_symlink():continue
        dest=DEST/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);chosen.append(str(p))
    # Include remaining small MOD files such as .gitignore and .gitattributes.
for src in (MAIN/'Method/MOD').rglob('*'):
    if src.is_file() and not src.is_symlink():
        rel=src.relative_to(MAIN);dest=DEST/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
        if str(rel) not in chosen:chosen.append(str(rel))
paths=OUT/'source-paths.nul';paths.write_bytes(b''.join(p.encode()+b'\0' for p in chosen))
git('--literal-pathspecs','add','-f','--pathspec-from-file='+str(paths),'--pathspec-file-nul')
git('commit','-m','backup(source-01): preserve current research code custom PEFT and protocols')
commit=git('rev-parse','HEAD').strip();git('push','--porcelain','origin','HEAD:refs/heads/'+BRANCH,network=True)
actual=git('ls-remote','--heads','origin','refs/heads/'+BRANCH,network=True).split()[0]
if actual!=commit:raise RuntimeError('source branch remote mismatch')
record={'branch':BRANCH,'commit':commit,'files':len(chosen),'bytes':sum((DEST/p).stat().st_size for p in chosen),'push_status':'VERIFIED','verification_status':'LS_REMOTE_MATCH','purpose':'early source and protocol preservation while primary checkpoint batches continue'}
(MAIN/'backup_metadata/SOURCE_BRANCH_BACKUP.json').write_text(json.dumps(record,indent=2)+'\n')
(OUT/'source-paths.json').write_text(json.dumps(chosen))
print(json.dumps(record),flush=True)
