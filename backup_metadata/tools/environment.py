import sys, os, json, csv, hashlib, base64, subprocess, shutil, platform
from pathlib import Path
sys.path.insert(0,'/tmp/mord-backup-20261208')
# Do not import audit.py: it executes a complete audit.
import re
BASE=Path('/tmp/mord-backup-20261208/staging/backup_metadata/environment')
HOME=Path('/home/jupyter-iec2024se10')
def scrub(s):
    s=re.sub(r'(https?://)[^/@\s]+:[^/@\s]+@',r'\1[REDACTED]@',s)
    s=re.sub(r'(?:hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{25,}|AKIA[A-Z0-9]{16})','[REDACTED]',s)
    return s
def capture(args,path):
    try:
        p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
        path.write_text(scrub(p.stdout.decode(errors='replace')))
        if p.returncode or p.stderr:(path.parent/(path.name+'.stderr')).write_text(scrub(p.stderr.decode(errors='replace')))
        return p.returncode
    except Exception as e:path.write_text('UNAVAILABLE: '+str(e)+'\n');return 1
BASE.mkdir(parents=True,exist_ok=True)
conda=HOME/'miniforge3/bin/conda'
envs=[HOME/'.conda/envs/genarm',HOME/'.conda/envs/seat',HOME/'miniforge3']
allrevs=[]; modifications=[]; edits=[]
for env in envs:
    name=env.name if env.name!='miniforge3' else 'base'
    dest=BASE/name;dest.mkdir(exist_ok=True)
    py=env/'bin/python'
    capture([str(py),'--version'],dest/'python-version.txt')
    capture([str(py),'-m','pip','freeze','--all'],dest/'pip-freeze.txt')
    capture([str(py),'-m','pip','list','--format=json'],dest/'pip-list.json')
    capture([str(conda),'env','export','--prefix',str(env),'--no-builds'],dest/'environment.yml')
    capture([str(conda),'list','--prefix',str(env),'--explicit'],dest/'conda-explicit.txt')
    for site in env.glob('lib/python*/site-packages'):
        for info in site.glob('*.dist-info'):
            meta=info/'METADATA'; version='';package=info.name
            if meta.exists():
                for l in meta.read_text(errors='replace').splitlines():
                    if l.startswith('Name: '):package=l[6:]
                    if l.startswith('Version: '):version=l[9:]
            direct={}
            try:direct=json.loads(scrub((info/'direct_url.json').read_text()))
            except (OSError,ValueError):pass
            allrevs.append({'environment':name,'package':package,'version':version,'direct_url':direct})
            if direct.get('dir_info',{}).get('editable'):
                edits.append({'environment':name,'package':package,'source':direct.get('url'),'exists':Path(direct.get('url','').removeprefix('file://')).exists()})
            record=info/'RECORD'
            if not record.exists():continue
            with record.open(newline='') as f:
                for row in csv.reader(f):
                    if len(row)<2 or not row[0].endswith(('.py','.pyi','.json','.yaml','.yml','.toml','.sh')):continue
                    if not row[1].startswith('sha256='):continue
                    p=(site/row[0]).resolve()
                    if not p.is_relative_to(env) or not p.is_file():continue
                    actual=hashlib.sha256(p.read_bytes()).digest()
                    expected=row[1].split('=',1)[1].rstrip('=')
                    if base64.urlsafe_b64encode(actual).decode().rstrip('=')!=expected:
                        destpath=BASE/'modified_packages'/name/str(p.relative_to(env))
                        destpath.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,destpath)
                        modifications.append({'environment':name,'package':package,'original_path':str(p),'restore_relative_to_prefix':str(p.relative_to(env)),'saved_path':str(destpath.relative_to(BASE)),'sha256':actual.hex()})
    print('environment complete',name,flush=True)
(BASE/'dependency-revisions.json').write_text(json.dumps(allrevs,indent=2)+'\n')
(BASE/'editable-installations.json').write_text(json.dumps(edits,indent=2)+'\n')
(BASE/'modified-packages.json').write_text(json.dumps(modifications,indent=2)+'\n')
for n in ('pip-freeze.txt','environment.yml','conda-explicit.txt'):
    shutil.copy2(BASE/'genarm'/n,BASE/n)
shutil.copy2(BASE/'genarm/pip-freeze.txt',BASE/'requirements-backup.txt')
capture(['uname','-a'],BASE/'system-info.txt')
with (BASE/'system-info.txt').open('a') as f:
    f.write('\nExecution Python: '+sys.version+'\nPlatform: '+platform.platform()+'\n')
    if Path('/etc/os-release').exists():f.write(Path('/etc/os-release').read_text())
capture(['nvidia-smi'],BASE/'gpu-info.txt')
capture(['ps','-u','jupyter-iec2024se10','-o','pid,comm'],BASE/'visible-processes.txt')
(BASE/'ENVIRONMENT_LIMITATIONS.md').write_text('GPU driver is not accessible from this execution namespace. Process list may be namespace-limited; no training/evaluation jobs were stopped. No environment variable values were exported. Dependency versions are from installed metadata; model imports and GPU execution have not been tested. RECORD checks cover installed text source/config files; binary library modifications and unrecorded files need separate review.\n')
print('modified package files',len(modifications),'editable',len(edits),flush=True)
