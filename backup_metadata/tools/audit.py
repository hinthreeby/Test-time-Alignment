import os, sys, json, csv, re, hashlib, subprocess, stat, collections, time
from pathlib import Path

ROOT=Path('/home/jupyter-iec2024se10/Test-time-Alignment')
OUT=Path('/tmp/mord-backup-20261208')
META=OUT/'staging/backup_metadata'
LIMIT=95*1024**2
HOME=ROOT.parent
TEXT={'.py','.sh','.md','.txt','.json','.jsonl','.yaml','.yml','.toml','.cfg','.ini','.log','.ipynb','.csv','.tsv','.xml','.html','.js','.env','.rst'}
WEIGHTS={'.safetensors','.bin','.pt','.pth','.ckpt','.pkl','.pickle','.npz','.npy','.gguf','.msgpack','.h5'}
PAT=re.compile(rb'(?:hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{25,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|(?i:(?:api[_-]?key|access[_-]?token|password|secret[_-]?key)\s*[=:]\s*[\x22\x27][A-Za-z0-9_+/=.-]{16,}[\x22\x27]))')
PATHPAT=re.compile(r'/(?:home|mnt|data|scratch|opt|tmp|workspace|raid|media)/[^\s\x22\x27<>`;,\]\[(){}\\]+')
def run(args,cwd=ROOT):
    p=subprocess.run(args,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return p.returncode,p.stdout.decode('utf8','replace'),p.stderr.decode('utf8','replace')
def safe(s):
    s=re.sub(r'https?://[^\s/@]+:[^\s/@]+@','https://[REDACTED]@',s)
    return PAT.sub(b'[REDACTED]',s.encode()).decode('utf8','replace')
def writecsv(name,rows,fields):
    with (META/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def dump(name,obj): (META/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def method(p):
    parts=Path(p).parts
    return parts[1] if len(parts)>1 and parts[0] in ('Method','test','models') else (parts[0] if parts else '')
def seed(p):
    m=re.search(r'(?:seed[_-]?|seed/)(\d+)',p,re.I);return m.group(1) if m else ''

META.mkdir(parents=True,exist_ok=True)
errors=[]; rows=[]; links=[]; secrets=[]; external=collections.defaultdict(set); envvars=set(); dirs={}; gitdirs=[]
tracked=set(run(['git','ls-files','-z'])[1].split('\0'))
ignored=set(run(['git','ls-files','--others','--ignored','--exclude-standard','-z'])[1].split('\0'))
untracked=set(run(['git','ls-files','--others','--exclude-standard','-z'])[1].split('\0'))
for name,args in {
 'git-status.txt':['git','status','--porcelain=v1','--untracked-files=all'],
 'git-remotes.txt':['git','remote','-v'], 'git-branches.txt':['git','branch','-avv'],
 'git-log.txt':['git','log','-30','--oneline'], 'git-diff-stat.txt':['git','diff','--stat'],
 'git-staged-stat.txt':['git','diff','--cached','--stat'], 'git-count-objects.txt':['git','count-objects','-vH'],
 'git-submodules.txt':['git','submodule','status'], 'git-lfs-files.txt':['git','lfs','ls-files'],
}.items():
    rc,out,err=run(args); (META/name).write_text(safe(out+err));
    if rc:errors.append({'operation':name,'error':safe(err)})

start=time.time()
for base,ds,fs in os.walk(ROOT,followlinks=False):
    bp=Path(base); relbase=bp.relative_to(ROOT)
    if '.git' in ds: gitdirs.append(str(bp));ds.remove('.git')
    # Session/account control folders are outside research scope; enumerate names only.
    control=bool(relbase.parts and relbase.parts[0] in ('.aws','.codex','.agents'))
    for d in ds[:]:
        p=bp/d
        if p.is_symlink():fs.append(d);ds.remove(d)
    for name in fs:
        p=bp/name; rel=p.relative_to(ROOT).as_posix()
        try: st=p.lstat()
        except OSError as e:errors.append({'path':rel,'error':str(e)});continue
        link=stat.S_ISLNK(st.st_mode); category='research_other';priority='P1';reason='';secret=False
        if p.suffix.lower() in WEIGHTS:category='weights_or_training_state';priority='P0'
        elif rel.startswith('dataset/') or p.suffix in ('.arrow','.parquet'):category='dataset_or_processed_data';priority='P0'
        elif re.search(r'(results|outputs|runs|logs|experiments|artifacts|evidence)',rel,re.I):
            category='experimental_evidence';priority='P0' if p.suffix in ('.json','.jsonl','.csv','.npz') else 'P2'
        elif p.suffix in ('.py','.sh','.ipynb','.yaml','.yml','.toml','.cfg'):category='source_or_configuration'
        elif p.suffix in ('.md','.pdf','.png','.svg','.tex','.bib'):category='research_documentation';priority='P2'
        sha='';changed=False
        if link:
            target=os.readlink(p);sha=hashlib.sha256(target.encode()).hexdigest()
            resolved=p.resolve(); inside=resolved.is_relative_to(ROOT)
            links.append({'path':rel,'target':target,'resolved':str(resolved),'exists':resolved.exists(),'inside_project':inside})
            if not inside:external[str(resolved)].add(rel)
            category='symlink';reason='relocate absolute symlink on new host' if target.startswith('/') else ''
        elif stat.S_ISREG(st.st_mode):
            h=hashlib.sha256();tail=b''
            try:
                with p.open('rb') as f:
                    for chunk in iter(lambda:f.read(8*1024**2),b''):
                        h.update(chunk)
                        # Scan text and small unknown payloads; never unpickle artifacts.
                        if (p.suffix.lower() in TEXT or st.st_size<4*1024**2) and not control:
                            if PAT.search(tail+chunk):secret=True
                            tail=chunk[-512:]
                sha=h.hexdigest();now=p.stat();changed=(now.st_size!=st.st_size or now.st_mtime_ns!=st.st_mtime_ns)
            except OSError as e:errors.append({'path':rel,'error':str(e)})
        else:category='special_file';reason='requires manual handling'
        if control or name in ('credentials','id_rsa','id_ed25519','.netrc','.git-credentials','token','stored_tokens') or name=='.env' or (name.startswith('.env.') and name!='.env.example'):
            secret=True
        if secret:
            category='secret_or_account_control';priority='P1';reason='potential credential or account data; no upload';secrets.append(rel)
        if '__pycache__' in p.parts or p.suffix=='.pyc':
            category='python_bytecode';priority='P3';reason='CPython bytecode; regenerated by interpreter'
        status='EXCLUDED_SECRET' if secret else ('REPRODUCIBLE' if category=='python_bytecode' else 'PENDING_TRANSFER')
        if changed:status='FAILED';reason='changed while hashing';errors.append({'path':rel,'error':reason})
        row={'relative_path':rel,'original_path':str(p),'size_bytes':st.st_size,'sha256':sha,'category':category,'priority':priority,'method':method(rel),'experiment_id':str(p.parent.relative_to(ROOT)),'seed':seed(rel),'backup_status':status,'backup_destination':'NOT_YET_EXTERNAL','restore_path':rel,'reason_if_excluded':reason,'git_state':'tracked' if rel in tracked else 'ignored' if rel in ignored else 'untracked','is_symlink':link,'mtime_ns':st.st_mtime_ns}
        rows.append(row);dirs[str(relbase)]=dirs.get(str(relbase),0)+st.st_size
        if not link and not secret and p.suffix in ('.py','.sh','.md','.yaml','.yml','.toml','.cfg','.json') and st.st_size<5*1024**2 and '.venv' not in p.parts:
            try:
                s=p.read_text(errors='replace')
                for match in PATHPAT.findall(s):
                    if not match.startswith(str(ROOT)):external[match.rstrip('.:')].add(rel)
                envvars.update(re.findall(r'(?:getenv|environ\.get)\([\x22\x27]([A-Z][A-Z0-9_]+)',s))
                envvars.update(re.findall(r'os\.environ\[[\x22\x27]([A-Z][A-Z0-9_]+)',s))
            except OSError:pass
    if len(rows)%1000<20:print('audit',len(rows),'files',round(sum(r['size_bytes'] for r in rows)/1024**3,2),'GiB',flush=True)

fields=['relative_path','original_path','size_bytes','sha256','category','priority','method','experiment_id','seed','backup_status','backup_destination','restore_path','reason_if_excluded','git_state','is_symlink','mtime_ns']
writecsv('BACKUP_MANIFEST.csv',rows,fields)
writecsv('LARGE_FILES.csv',[dict(r,backup_plan='external archive; LFS quota not verified') for r in rows if r['size_bytes']>=LIMIT],fields+['backup_plan'])
dump('SYMLINKS.json',links);dump('SECRET_EXCLUSIONS.json',secrets)
dump('DIRECTORY_SIZES.json',dirs)
dump('git-nested-repositories.json',gitdirs)
dump('environment/external-paths.json',[{'path':p,'exists':Path(p).exists(),'referenced_by':sorted(v)} for p,v in sorted(external.items())])
dump('ENVIRONMENT_VARIABLE_NAMES.json',sorted(envvars))

# File-level inference/resume evidence; do not load pickle or models.
groups=collections.defaultdict(list)
for r in rows:
    if Path(r['relative_path']).suffix.lower() in WEIGHTS:groups[str(Path(r['relative_path']).parent)].append(r)
checkpoints=[]
for folder,items in sorted(groups.items()):
    p=ROOT/folder; names={x.name for x in p.iterdir() if x.is_file()}; files=sorted(names)
    cfg={}
    for n in ('adapter_config.json','config.json'):
        try:cfg.update(json.loads((p/n).read_text()))
        except (OSError,ValueError):pass
    state={}
    try:state=json.loads((p/'trainer_state.json').read_text())
    except (OSError,ValueError):pass
    weightfiles=[x for x in files if Path(x).suffix in WEIGHTS]
    modelweights=[x for x in weightfiles if re.search(r'(adapter_model|pytorch_model|model-|model\.safetensors)',x)]
    optimizer=[x for x in files if 'optim' in x];scheduler=[x for x in files if 'scheduler' in x];rng=[x for x in files if 'rng' in x]
    issues=[]
    for index in p.glob('*.index.json'):
        try:
            for shard in set(json.loads(index.read_text()).get('weight_map',{}).values()):
                if not (p/shard).exists():issues.append('missing shard '+shard)
        except (OSError,ValueError) as e:issues.append('invalid index '+index.name)
    if cfg.get('peft_type')=='VERA' and not cfg.get('save_projection',True):issues.append('VeRA save_projection=false: verify projection reconstruction seed and implementation')
    ready=bool(modelweights) and bool(cfg) and not issues
    resume=ready and bool(optimizer) and bool(scheduler) and bool(rng) and 'trainer_state.json' in names
    m=re.search(r'checkpoint-(\d+)',folder)
    checkpoints.append({'checkpoint_path':folder,'method':method(folder),'base_model':cfg.get('base_model_name_or_path',cfg.get('_name_or_path','UNKNOWN')),'seed':seed(folder),'training_step':state.get('global_step',m.group(1) if m else ''),'model_weights':json.dumps(modelweights),'adapter_weights':json.dumps([x for x in weightfiles if 'adapter' in x]),'all_tensor_files':json.dumps(weightfiles),'optimizer_states':json.dumps(optimizer),'scheduler_states':json.dumps(scheduler),'rng_states':json.dumps(rng),'configuration':json.dumps([x for x in files if 'config' in x or 'tokenizer' in x or 'index.json' in x]),'required_dependencies':'custom PEFT at test/PARM/peft or Method/PARM/peft; exact family must match adapter','inference_readiness':'FILES_PRESENT_NOT_LOAD_TESTED' if ready else 'UNKNOWN_OR_INCOMPLETE','resume_training_readiness':'STATES_PRESENT_NOT_TESTED' if resume else 'INCOMPLETE_OR_NOT_TRAINER_CHECKPOINT','issues':'; '.join(issues),'backup_status':'PENDING_TRANSFER'})
writecsv('CHECKPOINT_INVENTORY.csv',checkpoints,list(checkpoints[0]) if checkpoints else ['checkpoint_path'])

experiments=collections.defaultdict(list)
for r in rows:
    rel=r['relative_path']
    if r['category']=='experimental_evidence':experiments[str(Path(rel).parent)].append(r)
exp=[]
for folder,items in sorted(experiments.items()):
    cfgs=[r['relative_path'] for r in items if re.search(r'(config|protocol|manifest|metadata|input|hyperparam)',r['relative_path'],re.I)]
    exp.append({'experiment_path':folder,'method':method(folder),'dataset':'SEE_CONFIGURATION_FILES','seed':seed(folder),'hyperparameters':json.dumps(cfgs),'preference_grid':'SEE_PROTOCOL_AND_RAW_RECORDS','evaluator':','.join(x for x in ('A','B') if any('evaluator_'+x in r['relative_path'] for r in items)),'checkpoint':'SEE_PROTOCOL_AND_CHECKPOINT_INVENTORY','raw_results':json.dumps([r['relative_path'] for r in items if Path(r['relative_path']).suffix in ('.jsonl','.parquet','.arrow')]),'aggregated_metrics':json.dumps([r['relative_path'] for r in items if re.search(r'(metric|summary|paired|hv|mip|pareto)',r['relative_path'],re.I)]),'logs':json.dumps([r['relative_path'] for r in items if Path(r['relative_path']).suffix in ('.log','.txt')]),'experiment_status':'PRESERVED_AS_FOUND; completion must be read from protocol/logs','backup_status':'PENDING_TRANSFER'})
writecsv('EXPERIMENT_INVENTORY.csv',exp,list(exp[0]) if exp else ['experiment_path'])

missing=sorted(p for p in tracked if p and not os.path.lexists(ROOT/p))
dump('TRACKED_MISSING_FROM_WORKTREE.json',missing)
dump('AUDIT_ERRORS.json',errors)
dump('AUDIT_SUMMARY.json',{'root':str(ROOT),'files':len(rows),'bytes':sum(r['size_bytes'] for r in rows),'large_files':sum(r['size_bytes']>=LIMIT for r in rows),'large_bytes':sum(r['size_bytes'] for r in rows if r['size_bytes']>=LIMIT),'checkpoints_or_tensor_directories':len(checkpoints),'experiment_directories':len(exp),'potential_secret_files':len(secrets),'tracked_missing':len(missing),'git_tracked':len(tracked)-1,'git_ignored':len(ignored)-1,'git_untracked':len(untracked)-1,'duration_seconds':time.time()-start,'errors':len(errors)})
print((META/'AUDIT_SUMMARY.json').read_text(),flush=True)
