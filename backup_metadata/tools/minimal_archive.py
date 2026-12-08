import csv,json,hashlib,subprocess,tarfile
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');META=OUT/'staging/backup_metadata';ROOT=Path('/home/jupyter-iec2024se10/Test-time-Alignment')
large=list(csv.DictReader((META/'LARGE_FILES.csv').open()));pending=[r for r in large if r['backup_status']=='PENDING_TRANSFER'];parents={str(Path(r['relative_path']).parent) for r in pending}
with (META/'BACKUP_MANIFEST.csv').open(newline='') as f:
    selected=[r for r in csv.DictReader(f) if str(Path(r['relative_path']).parent) in parents and r['backup_status'] not in ('REPRODUCIBLE','EXCLUDED_SECRET','REDOWNLOADABLE')]
with (META/'MINIMAL_EXTERNAL_ARCHIVE_MANIFEST.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
spec=OUT/'minimal-archive-files.nul';spec.write_bytes(b''.join(r['relative_path'].encode()+b'\0' for r in selected));archive=OUT/'transfer/critical-large-artifacts.tar.gz'
subprocess.run(['tar','--create','--file='+str(archive),'--use-compress-program=gzip -1','--directory='+str(ROOT),'--no-recursion','--null','--verbatim-files-from','--files-from='+str(spec)],check=True)
expected={r['relative_path']:r for r in selected};seen=set()
with tarfile.open(archive,'r|gz') as tf:
    for m in tf:
        h=hashlib.sha256()
        if m.issym():h.update(m.linkname.encode())
        else:
            with tf.extractfile(m) as f:
                for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
        if h.hexdigest()!=expected[m.name]['sha256']:raise RuntimeError('Minimal archive mismatch '+m.name)
        seen.add(m.name)
if seen!=set(expected):raise RuntimeError('Minimal archive members missing')
h=hashlib.sha256()
with archive.open('rb') as f:
    for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
sha=h.hexdigest();(OUT/'transfer/CRITICAL_LARGE_SHA256SUMS').write_text(sha+'  '+archive.name+'\n')
result={'archive':str(archive),'size_bytes':archive.stat().st_size,'sha256':sha,'files':len(selected),'pending_large_files':len(pending),'all_selected_bytes_verified':True,'backup_status':'PENDING_TRANSFER','purpose':'minimum external payload required in addition to complete Git snapshot; includes all pending >95 MiB files and same-directory checkpoint/tokenizer/config components. Full project archive remains optional redundancy.'}
(META/'MINIMAL_EXTERNAL_ARCHIVE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
