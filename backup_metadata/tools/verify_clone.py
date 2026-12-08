import os,json,csv,gzip,hashlib,subprocess,time,shutil
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');STAGE=OUT/'staging';META=STAGE/'backup_metadata';CLONE=OUT/'verification-clone';BRANCH='backup/20261208-postmaster'
while not (OUT/'METADATA_PUSH_VERIFIED.json').exists():
    if (OUT/'publish_metadata.log').exists() and 'Traceback' in (OUT/'publish_metadata.log').read_text():raise SystemExit('Metadata publish failed; inspect log')
    time.sleep(10)
snapshot=json.loads((OUT/'METADATA_PUSH_VERIFIED.json').read_text())['commit'];env=dict(os.environ,GIT_LFS_SKIP_SMUDGE='1',PYTHONDONTWRITEBYTECODE='1')
cmd=['git','-c','credential.helper=','-c','credential.helper=!gh auth git-credential','clone','--reference',str(STAGE),'--dissociate','--single-branch','--branch',BRANCH,'--no-tags','https://github.com/hinthreeby/Test-time-Alignment.git',str(CLONE)]
if CLONE.exists():raise SystemExit('Independent clone path exists; refusing overwrite')
p=subprocess.run(cmd,env=env,capture_output=True);(OUT/'verification-clone-command.log').write_bytes(p.stdout+p.stderr)
if p.returncode:raise RuntimeError('Independent clone failed; see log')
actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CLONE).decode().strip()
if actual!=snapshot:raise RuntimeError('Independent clone commit mismatch')
if (CLONE/'.git/objects/info/alternates').exists():raise RuntimeError('Clone still depends on alternates')
relocated=[];old=Path('/home/jupyter-iec2024se10/Test-time-Alignment')
for item in json.loads((CLONE/'backup_metadata/SYMLINKS.json').read_text()):
    p=CLONE/item['path'];target=Path(item['target'])
    if target.is_absolute() and item['inside_project'] and p.is_symlink():
        new=os.path.relpath(CLONE/target.relative_to(old),p.parent);tmp=p.with_name(p.name+'.verification-relocation');tmp.symlink_to(new);tmp.replace(p);relocated.append(item['path'])
for key,value in [('filter.lfs.process',''),('filter.lfs.clean','cat'),('filter.lfs.smudge','cat'),('filter.lfs.required','false')]:subprocess.run(['git','config',key,value],cwd=CLONE,check=True)
p=subprocess.run(['python3',str(CLONE/'scripts/verify_backup.py'),'--root',str(CLONE)],capture_output=True)
(OUT/'clone-manifest-verification.json').write_bytes(p.stdout)
if p.returncode:raise RuntimeError('Cloned file SHA-256 mismatch; see clone-manifest-verification.json')
research=json.loads(p.stdout);recovered=0;problems=[]
for name in ('RECOVERED_EXTERNAL_MANIFEST.csv','GIT_RESCUE_MANIFEST.csv'):
    with (CLONE/'backup_metadata'/name).open(newline='') as f:
        for row in csv.DictReader(f):
            p=CLONE/row['relative_path'];h=hashlib.sha256(os.readlink(p).encode() if p.is_symlink() else p.read_bytes()).hexdigest()
            if h!=row['sha256']:problems.append(row['relative_path'])
            recovered+=1
metadata_checked=0
for line in (CLONE/'backup_metadata/METADATA_SHA256SUMS').read_text().splitlines():
    expected,rel=line.split('  ',1);actualsha=hashlib.sha256((CLONE/rel).read_bytes()).hexdigest()
    if actualsha!=expected:problems.append(rel)
    metadata_checked+=1
gitlinks=[l for l in subprocess.check_output(['git','ls-files','--stage'],cwd=CLONE).decode().splitlines() if l.startswith('160000 ')]
if gitlinks:problems+=gitlinks
if problems:raise RuntimeError('Independent recovered/metadata check failed: '+repr(problems[:10]))
result={'status':'PASS','clone_path':str(CLONE),'commit':snapshot,'origin':subprocess.check_output(['git','remote','get-url','origin'],cwd=CLONE).decode().strip(),'clone_method':'GitHub clone with local object reference for efficient transfer, then --dissociate; independent object store, no alternates. Remote refs and accepted object graph verified; not a full fresh network redownload of every weight.','github_snapshot_files_sha256_verified':research['verified'],'recovered_files_sha256_verified':recovered,'metadata_files_sha256_verified':metadata_checked,'missing':research['missing'],'mismatch':research['mismatch'],'gitlinks':gitlinks,'relocated_internal_absolute_symlinks':relocated,'gpu_inference_tested':False,'training_resume_tested':False,'note':'Large external artifacts and redownloadable public weights intentionally absent from clone; archive verified separately. CPU HV/MIP and PrefVeRA smoke tests recorded separately.'}
(META/'FINAL_CLONE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
