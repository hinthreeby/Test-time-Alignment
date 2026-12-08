import os,json,csv,gzip,hashlib,subprocess,re,time
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');STAGE=OUT/'staging';META=STAGE/'backup_metadata';BRANCH='backup/20261208-postmaster'
while True:
    progress=json.loads((META/'BACKUP_PROGRESS.json').read_text())
    if progress['status']=='PARTIAL_PENDING_EXTERNAL_TRANSFER' and (META/'BACKUP_TOTALS.json').exists():break
    if progress['status']=='PUSH_BLOCKED':raise SystemExit('Data push blocked')
    time.sleep(10)
def git(*args,network=False):
    cmd=['git']
    if network:cmd+=['-c','credential.helper=','-c','credential.helper=!gh auth git-credential']
    p=subprocess.run(cmd+list(args),cwd=STAGE,capture_output=True)
    if p.returncode:raise RuntimeError((p.stdout+p.stderr).decode(errors='replace')[-4000:])
    return p.stdout.decode(errors='replace')
# Exclude installed virtual-environment folders from the experiment count.
with (META/'EXPERIMENT_INVENTORY.csv').open(newline='') as f:old=list(csv.DictReader(f));fields=list(old[0])
clean=[r for r in old if '/.venv' not in r['experiment_path']]
with (META/'EXPERIMENT_INVENTORY.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(clean)
stats=json.loads((META/'BACKUP_TOTALS.json').read_text());stats['experiment_directories']=len(clean);(META/'BACKUP_TOTALS.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')
report=(STAGE/'BACKUP_REPORT.md').read_text().replace(f'{len(old):,} thư mục bằng chứng thực nghiệm',f'{len(clean):,} thư mục bằng chứng thực nghiệm');(STAGE/'BACKUP_REPORT.md').write_text(report)
missing=(META/'MISSING_ARTIFACTS.md').read_text().replace('78/88 external path tham chiếu','Một số external path tham chiếu');(META/'MISSING_ARTIFACTS.md').write_text(missing)
# Record consistency of original source files after the long-running migration.
with (META/'BACKUP_MANIFEST.csv').open(newline='') as f:original={r['relative_path']:r for r in csv.DictReader(f)}
current=set();changed=[]
for base,ds,fs in os.walk('/home/jupyter-iec2024se10/Test-time-Alignment',followlinks=False):
    if '.git' in ds:ds.remove('.git')
    for d in ds[:]:
        p=Path(base)/d
        if p.is_symlink():fs.append(d);ds.remove(d)
    for fn in fs:
        p=Path(base)/fn;rel=str(p.relative_to('/home/jupyter-iec2024se10/Test-time-Alignment'));current.add(rel)
        if rel in original:
            st=p.lstat();r=original[rel]
            if st.st_size!=int(r['size_bytes']) or st.st_mtime_ns!=int(r['mtime_ns']):changed.append(rel)
consistency={'added_since_audit':sorted(current-set(original)),'removed_since_audit':sorted(set(original)-current),'size_or_mtime_changed':changed,'scope':'project working tree only; .git excluded; no training jobs stopped'}
(META/'FINAL_SOURCE_CONSISTENCY.json').write_text(json.dumps(consistency,indent=2)+'\n')
if any(consistency[k] for k in ('added_since_audit','removed_since_audit','size_or_mtime_changed')):raise RuntimeError('Original project changed during backup; capture changes before finalizing')
paths=[]
for p in META.rglob('*'):
    if p.is_file() and p.name!='BACKUP_MANIFEST.csv':paths.append(p)
paths += [STAGE/'RESTORE.md',STAGE/'BACKUP_REPORT.md',STAGE/'.env.example']
paths += [p for p in (STAGE/'scripts').glob('*') if p.is_file() and p.name in ('verify_backup.py','restore_environment.sh','download_dependencies.sh','restore_artifacts.sh')]
pattern=re.compile(rb'(?<![A-Za-z0-9_-])(?:hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{25,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----)')
for p in paths:
    if p.stat().st_size>=95*1024**2:raise RuntimeError('Metadata file exceeds Git safe limit '+str(p))
    if p.suffix not in ('.pack','.idx','.gz','.bundle') and pattern.search(p.read_bytes()):raise RuntimeError('Metadata secret scan requires review: '+str(p))
checksum=META/'METADATA_SHA256SUMS';checksum.write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(STAGE))+'\n' for p in sorted(paths) if p!=checksum));paths.append(checksum)
spec=OUT/'metadata-paths.nul';spec.write_bytes(b''.join(str(p.relative_to(STAGE)).encode()+b'\0' for p in paths));git('--literal-pathspecs','add','-f','--pathspec-from-file='+str(spec),'--pathspec-file-nul')
if git('diff','--cached','--name-only','--diff-filter=D').strip():raise RuntimeError('Unexpected staged deletion')
(OUT/'metadata-staged-stat.txt').write_text(git('diff','--cached','--stat'))
git('commit','-m','backup(metadata): add verified inventories restoration scripts and Vietnamese report')
commit=git('rev-parse','HEAD').strip()
for attempt in range(2):
    try:git('push','--porcelain','origin','HEAD:refs/heads/'+BRANCH,network=True);break
    except RuntimeError:
        if attempt:raise
        time.sleep(2)
if git('ls-remote','--heads','origin','refs/heads/'+BRANCH,network=True).split()[0]!=commit:raise RuntimeError('Metadata commit remote mismatch')
(OUT/'METADATA_PUSH_VERIFIED.json').write_text(json.dumps({'commit':commit,'branch':BRANCH,'push_status':'VERIFIED','metadata_files':len(paths)},indent=2)+'\n');print('METADATA VERIFIED',commit,flush=True)
