#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
archive="${1:?Usage: restore_artifacts.sh ARCHIVE SHA256}"
expected="${2:?Expected SHA-256 required}"
python3 - "$root" "$archive" "$expected" <<'PY'
import hashlib,os,shutil,sys,tarfile
from pathlib import Path,PurePosixPath
root=Path(sys.argv[1]).resolve();archive=Path(sys.argv[2]);expected=sys.argv[3]
h=hashlib.sha256()
with archive.open('rb') as src:
    for b in iter(lambda:src.read(8*1024**2),b''):h.update(b)
if h.hexdigest()!=expected:raise SystemExit('Archive SHA-256 mismatch; nothing extracted.')
old=Path('/home/jupyter-iec2024se10/Test-time-Alignment');added=0;skipped=0
with tarfile.open(archive,'r|gz') as tf:
    for member in tf:
        rel=PurePosixPath(member.name)
        if rel.is_absolute() or '..' in rel.parts:raise SystemExit('Unsafe archive path')
        dest=root/str(rel)
        if not dest.parent.resolve().is_relative_to(root):raise SystemExit('Parent escapes restore directory')
        if os.path.lexists(dest):
            if member.issym() and dest.is_symlink() and os.readlink(dest)==member.linkname:
                target=Path(member.linkname)
                if target.is_absolute() and target.is_relative_to(old):
                    relocated=os.path.relpath(root/target.relative_to(old),dest.parent)
                    temporary=dest.with_name(dest.name+'.backup-relocation')
                    if os.path.lexists(temporary):raise SystemExit('Relocation temporary already exists; left unchanged')
                    temporary.symlink_to(relocated);temporary.replace(dest)
            skipped+=1;continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        if member.isfile():
            with tf.extractfile(member) as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst)
            dest.chmod(member.mode & 0o777)
        elif member.issym():
            target=Path(member.linkname)
            if target.is_absolute():
                if not target.is_relative_to(old):raise SystemExit('External symlink requires manual relocation')
                target=Path(os.path.relpath(root/target.relative_to(old),dest.parent))
            if not (dest.parent/target).resolve().is_relative_to(root):raise SystemExit('Symlink escapes restore directory')
            dest.symlink_to(target)
        else:raise SystemExit('Unexpected archive member type')
        added+=1
print('Restored',added,'entries; kept',skipped,'existing entries. Run verify_backup.py --all after downloads.')
PY
