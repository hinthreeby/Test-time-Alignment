import os,json,hashlib,subprocess,time,tarfile,shutil
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');STAGE=OUT/'staging';META=STAGE/'backup_metadata';CLONE=OUT/'verification-clone';BRANCH='backup/20261208-postmaster'
while not (META/'FINAL_CLONE_VERIFICATION.json').exists():
    if (OUT/'verify_clone.log').exists() and 'Traceback' in (OUT/'verify_clone.log').read_text():raise SystemExit('Clone verification failed; inspect log')
    time.sleep(10)
verified=json.loads((META/'FINAL_CLONE_VERIFICATION.json').read_text())
def git(*args,network=False,cwd=STAGE):
    cmd=['git']
    if network:cmd+=['-c','credential.helper=','-c','credential.helper=!gh auth git-credential']
    p=subprocess.run(cmd+list(args),cwd=cwd,capture_output=True)
    if p.returncode:raise RuntimeError((p.stdout+p.stderr).decode(errors='replace')[-4000:])
    return p.stdout.decode(errors='replace')
report=(STAGE/'BACKUP_REPORT.md').read_text();old='Clone độc lập và so sánh SHA snapshot sẽ được ghi trong FINAL_CLONE_VERIFICATION.json sau commit metadata. Xem bản cập nhật báo cáo cuối để biết kết quả thực tế.'
new=f"Clone GitHub độc lập (--reference rồi --dissociate, không còn alternates) tại commit `{verified['commit']}`: {verified['github_snapshot_files_sha256_verified']:,} file snapshot gốc + {verified['recovered_files_sha256_verified']:,} file phục hồi đã khớp SHA-256; {verified['metadata_files_sha256_verified']} file metadata đã khớp checksum; không gitlink và không thiếu/mismatch. Bốn symlink tuyệt đối được chuyển sang root clone để kiểm tra độc lập. Clone dùng object tham chiếu cục bộ để giảm truyền mạng, sau đó tự chứa toàn bộ object; không phải tải mới mọi weight qua mạng. Xem FINAL_CLONE_VERIFICATION.json."
assert old in report;report=report.replace(old,new);(STAGE/'BACKUP_REPORT.md').write_text(report)
progress=json.loads((META/'BACKUP_PROGRESS.json').read_text());progress['metadata_pushes']=[json.loads((OUT/'METADATA_PUSH_VERIFIED.json').read_text())];progress['clone_verification']='PASS';(META/'BACKUP_PROGRESS.json').write_text(json.dumps(progress,indent=2)+'\n')
paths=[p for p in META.rglob('*') if p.is_file() and p.name not in ('BACKUP_MANIFEST.csv','METADATA_SHA256SUMS')]
paths += [STAGE/'RESTORE.md',STAGE/'BACKUP_REPORT.md',STAGE/'.env.example']+[STAGE/'scripts'/n for n in ('verify_backup.py','restore_environment.sh','download_dependencies.sh','restore_artifacts.sh')]
(META/'METADATA_SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(STAGE))+'\n' for p in sorted(paths)))
git('add','-f','--','BACKUP_REPORT.md','backup_metadata/FINAL_CLONE_VERIFICATION.json','backup_metadata/BACKUP_PROGRESS.json','backup_metadata/METADATA_SHA256SUMS');git('commit','-m','backup(verification): record independent clone checksums and final partial status')
head=git('rev-parse','HEAD').strip()
for attempt in range(2):
    try:git('push','--porcelain','origin','HEAD:refs/heads/'+BRANCH,network=True);break
    except RuntimeError:
        if attempt:raise
        time.sleep(2)
remote=git('ls-remote','--heads','origin','refs/heads/'+BRANCH,network=True).split()[0]
if remote!=head:raise RuntimeError('Final remote commit mismatch')
git('fetch','--no-auto-gc','origin','refs/heads/'+BRANCH,network=True,cwd=CLONE);git('switch','--detach','FETCH_HEAD',cwd=CLONE)
final_metadata_checked=0
for line in (CLONE/'backup_metadata/METADATA_SHA256SUMS').read_text().splitlines():
    expected,rel=line.split('  ',1)
    if hashlib.sha256((CLONE/rel).read_bytes()).hexdigest()!=expected:raise RuntimeError('Final metadata checksum mismatch '+rel)
    final_metadata_checked+=1
result={'repository':'https://github.com/hinthreeby/Test-time-Alignment.git','branch':BRANCH,'commit':head,'remote_commit':remote,'clone_commit':git('rev-parse','HEAD',cwd=CLONE).strip(),'original_head':git('rev-parse','HEAD',cwd=Path('/home/jupyter-iec2024se10/Test-time-Alignment')).strip(),'original_origin':git('remote','get-url','origin',cwd=Path('/home/jupyter-iec2024se10/Test-time-Alignment')).strip(),'status':'PARTIAL','external_artifacts':'PENDING_TRANSFER','final_metadata_files_verified':final_metadata_checked,'data_verification':verified,'all_new_main_branch_commits':git('rev-list','--count','9f8107893391cdcae1704c1588041fb0809259cd..HEAD').strip(),'source_branch_commits':git('rev-list','--count','9f8107893391cdcae1704c1588041fb0809259cd..refs/remotes/origin/backup/20261208-source').strip()}
(OUT/'FINAL_REMOTE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
# Companion archive preserves the original complete Git history and recovery metadata separately.
archive=OUT/'transfer/history-recovery-and-metadata.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as tf:
    tf.add(OUT/'private/original-history.bundle',arcname='history/original-history.bundle')
    for folder in ('recovered_external','recovered_git'):
        tf.add(STAGE/folder,arcname=folder)
    for p in paths:
        tf.add(p,arcname=str(p.relative_to(STAGE)),recursive=False)
    tf.add(META/'METADATA_SHA256SUMS',arcname='backup_metadata/METADATA_SHA256SUMS')
    tf.add(OUT/'FINAL_REMOTE_VERIFICATION.json',arcname='FINAL_REMOTE_VERIFICATION.json')
sums=[]
for p in sorted((OUT/'transfer').glob('*.tar.gz')):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    sums.append(h.hexdigest()+'  '+p.name+'\n')
(OUT/'transfer/SHA256SUMS').write_text(''.join(sums));shutil.copy2(OUT/'FINAL_REMOTE_VERIFICATION.json',OUT/'transfer/FINAL_REMOTE_VERIFICATION.json')
result['companion_archive_size_bytes']=archive.stat().st_size;result['transfer_sha256sums']=''.join(sums);(OUT/'FINAL_REMOTE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
