import subprocess,json,collections
from pathlib import Path
ROOT=Path('/home/jupyter-iec2024se10/Test-time-Alignment');META=Path('/tmp/mord-backup-20261208/staging/backup_metadata')
objects=subprocess.check_output(['git','cat-file','--batch-all-objects','--batch-check=%(objectname) %(objecttype) %(objectsize)'],cwd=ROOT).decode().splitlines();trees=[l.split()[0] for l in objects if l.split()[1]=='tree']
parents=collections.defaultdict(list);children={};p=subprocess.Popen(['git','cat-file','--batch'],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
for oid in trees:
    p.stdin.write((oid+'\n').encode());p.stdin.flush();header=p.stdout.readline().split();n=int(header[2]);data=p.stdout.read(n);p.stdout.read(1);i=0;entries=[]
    while i<len(data):
        sp=data.index(b' ',i);nul=data.index(b'\0',sp);mode=data[i:sp].decode();name=data[sp+1:nul].decode(errors='replace');child=data[nul+1:nul+21].hex();i=nul+21
        parents[child].append((oid,name,mode));entries.append((mode,name,child))
    children[oid]=entries
p.stdin.close();p.wait()
def paths(oid,seen=None):
    seen=set() if seen is None else seen
    if oid in seen:return []
    links=parents.get(oid,[])
    if not links:return [(oid,'')]
    result=[]
    for par,name,mode in links:
        for root,path in paths(par,seen|{oid}):
            result.append((root,(path+'/' if path else '')+name))
            if len(result)>=100:return result
    return result
targets=json.loads((META/'PREF_VERA_RECOVERABLE_BLOBS.json').read_text());found=[];package_trees={}
for t in targets:
    result=paths(t['oid']);found.append(dict(t,tree_paths=[{'root_tree':r,'path':s} for r,s in result]))
for oid in trees:
    for root,path in paths(oid):
        if path.endswith(('/VARM','/varm')) or path in ('VARM','varm'):
            package_trees[oid]={'root_tree':root,'path':path}
(META/'GIT_RESCUE_PATHS.json').write_text(json.dumps(found,indent=2)+'\n');(META/'GIT_RESCUE_VARM_TREES.json').write_text(json.dumps(package_trees,indent=2)+'\n')
print('mapped source targets',len(found),'VARM trees',json.dumps(package_trees),flush=True)
for t in found:
    if any('PrefVeraLayer' in d or 'PrefVeraModel' in d or 'PrefVeraConfig' in d for d in t['definitions']):print(t['oid'],t['tree_paths'],flush=True)
