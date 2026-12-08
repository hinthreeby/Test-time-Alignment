import csv,json,tarfile,hashlib,os,time
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');META=OUT/'staging/backup_metadata';archive=OUT/'transfer/critical-project-snapshot.tar.gz'
with (META/'BACKUP_MANIFEST.csv').open(newline='') as f:expected={r['relative_path']:r for r in csv.DictReader(f)}
required=set(json.loads((OUT/'archive-files.json').read_text()));seen=set();mismatch=[];total=0;start=time.time()
with tarfile.open(archive,'r|gz') as tf:
    for member in tf:
        if member.name not in required:raise RuntimeError('unexpected member '+member.name)
        row=expected[member.name];h=hashlib.sha256()
        if member.issym():h.update(member.linkname.encode())
        elif member.isfile():
            with tf.extractfile(member) as f:
                for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
        else:raise RuntimeError('unexpected member type '+member.name)
        if h.hexdigest()!=row['sha256']:mismatch.append(member.name)
        seen.add(member.name);total+=member.size
        if len(seen)%30000==0:print('archive entries verified',len(seen),flush=True)
h=hashlib.sha256()
with archive.open('rb') as f:
    for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
sha=h.hexdigest();(OUT/'transfer/SHA256SUMS').write_text(sha+'  '+archive.name+'\n')
result={'archive':str(archive),'archive_size_bytes':archive.stat().st_size,'sha256':sha,'entries':len(seen),'original_content_bytes':total,'missing':sorted(required-seen),'mismatch':mismatch,'verified_against':'original audited SHA-256 manifest; symlinks hashed as original link text','external_transfer_status':'PENDING_TRANSFER','duration_seconds':time.time()-start}
(META/'ARCHIVE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
if result['missing'] or mismatch:raise SystemExit(1)
