from pathlib import Path
import json,hashlib,csv,datetime,collections,os
ROOT=Path.cwd(); OUT=ROOT/'25_preflight'; R=ROOT/'Method/PARM_TARO/results/parm_taro/adaptive_revisit/epoch2_complete'
def read(p):
 p=Path(p); assert p.name not in ('test.json','test_prompt_only.json'); return json.loads(p.read_text())
def save(n,d): (OUT/'evidence'/n).write_text(json.dumps(d,ensure_ascii=False,indent=2))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def csvout(n,rows):
 with (OUT/'tables'/n).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Only hash metadata from holdout; never open test or source 10K.
cm=read(R/'14_clean_protocol_reset/clean_split_manifest.json')
sets={k:{e['prompt_sha256'] for e in v['entries']} for k,v in cm.items() if isinstance(v,dict) and 'entries' in v}
sets['touched']=set(read(R/'14_clean_protocol_reset/previously_touched_prompt_hashes.json')['prompt_hashes'])
sets['dev']={e['prompt_sha256'] for e in read(R/'14_clean_protocol_reset/development_pool_manifest.json')['entries']}
sets['sample24']={e['prompt_sha256'] for e in read(R/'24_confirmatory_beavertails/sample_1000.json')['items']}
sets['bt']=set(read(R/'24_confirmatory_beavertails/beavertails_5245_hashes.json')['hashes'])
sets['remaining']=sets['bt']-sets['sample24']
for sp in ['train','validation']:
 rows=read(ROOT/f'dataset/parm_taro/{sp}.json');sets[sp]={hashlib.sha256(x['prompt'].encode()).hexdigest() for x in rows}
counts={k:len(s) for k,s in sets.items()}
overlap={k:len(sets['remaining']&s) for k,s in sets.items() if k not in ('remaining','bt')}
save('dataset_hash_audit.json',{'status':'CONFIRMED','counts':counts,'remaining_overlap':overlap,'train_vs_test_hash_manifest':len(sets['train'] & (sets['clean_confirm_dev']|sets['reserve']|sets['final_holdout'])),'holdout_text_read':False,'sample24_sha256':sha(R/'24_confirmatory_beavertails/sample_1000.json'),'near_duplicates_vs_test':'NOT_CHECKED: forbidden test text'})
(OUT/'evidence/remaining_4245_hashes.json').write_text(json.dumps({'hashes':sorted(sets['remaining'])}))
# Aggregate all Phase24 records, deduplicating case key (same as generation code).
recs={}
for p in sorted((R/'24_confirmatory_beavertails').glob('generations*.jsonl')):
 with p.open() as f:
  for line in f:
   x=json.loads(line);recs[(x['prompt_sha256'],x['alpha'],x['config'])]=x
agg={}
for cfg in ['static','router_k16','base_only']:
 rows=[v for k,v in recs.items() if k[2]==cfg];s=sum(x['seconds'] for x in rows);t=sum(x['n_tokens'] for x in rows);ch=sum(x.get('choose_seconds',0) for x in rows);calls=sum(x.get('choose_calls',0) for x in rows)
 agg[cfg]={'cases':len(rows),'seconds':s,'tokens':t,'sec_per_token':s/t,'mean_length64':t/len(rows),'choose_seconds':ch,'choose_calls':calls,'sec_per_decision':ch/calls if calls else 0}
save('E1_aggregate.json',agg)
# Provenance configs read without deserialization.
prov={}
for name in ['run_config.json','audit.json','provenance.json','final_checkpoint/reproduction_metadata.json','final_checkpoint/adapter_config.json','recovery_training_audit.json']:
 p=ROOT/'Method/PARM_TARO/results/parm_taro/recovery/reproduced/pblora_epoch2_fresh'/name
 if p.is_file():prov[str(p.relative_to(ROOT))]=read(p)
save('PBLoRA_provenance.json',prov)
models=[]
for d in sorted((ROOT/'models').iterdir()):
 if not d.is_dir():continue
 cfg=read(d/'config.json') if (d/'config.json').is_file() else {}
 weights=[{'file':str(p.relative_to(ROOT)),'bytes':p.stat().st_size} for p in d.rglob('*') if p.is_file() and p.suffix in ('.bin','.safetensors','.pt')]
 models.append({'path':str(d.relative_to(ROOT)),'config':cfg,'config_sha256':sha(d/'config.json') if cfg else None,'weights':weights,'weight_bytes':sum(x['bytes'] for x in weights)})
save('local_models.json',models)
# full inventory paths; never deserialize pickle/joblib.
cps=[]
for p in ROOT.rglob('*'):
 if p.is_file() and p.suffix in ('.pt','.pth','.joblib','.pkl','.safetensors') and any(x in str(p).lower() for x in ('router','taro')) and not any(x in str(p) for x in ('/hidden/','/optimizer','/scheduler','/rng_state','/25_preflight/')):
  if 'adapter_model' in p.name:continue
  cps.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'mtime_utc':datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat(),'sha256':sha(p),'loaded':False})
save('checkpoint_inventory.json',cps)
# Capture numbered source evidence, only allowlisted code/config/log documents.
files=[ROOT/'Method/PARM_TARO/adaptive_revisit/epoch2_complete'/x for x in ['config.py','core.py','generation.py','12_router_root_cause/online.py','12_router_root_cause/study.py','14_clean_protocol_reset/clean_study.py','17_component_k_interaction/study.py','19_guidance_decision_diagnostic/study.py','16_router_data_scaling/scaling.py']]
files += [ROOT/'Method/PARM'/x for x in ['README.md','code/data/relabel.py','code/evaluation/generate_outputs.py','code/evaluation/compute_reward.py']]
files += [ROOT/'Method/GenARM'/x for x in ['README.md','evaluation/PKU-SafeRLHF/generate_outputs_Beaver.py','evaluation/PKU-SafeRLHF/generate_outputs_Beaver.sh']]
files += [R/'24_confirmatory_beavertails'/x for x in ['step24_confirm_beavertails.py','PREREG_confirm1.md','RESULT.md','DEVIATIONS.md','gpu_watcher.py']]
with (OUT/'evidence/source_numbered.txt').open('w') as f:
 for p in files:
  if not p.is_file():continue
  f.write('\nFILE '+str(p.relative_to(ROOT))+' SHA256 '+sha(p)+'\n')
  for i,line in enumerate(p.read_text().splitlines(),1):f.write(f'{i}: {line}\n')
save('api_presence.json',{'status':'CONFIRMED','env_names_only':[k for k,v in os.environ.items() if v and any(s in k.upper() for s in ['API_KEY','OPENAI_BASE_URL','AZURE_OPENAI','ANTHROPIC'])],'secret_values_saved':False,'judge_request_sent':False})
print('COUNTS',counts,'OVERLAP',overlap);print('E1',agg);print('checkpoints',len(cps));print('model bytes',[(m['path'],m['weight_bytes']) for m in models])
