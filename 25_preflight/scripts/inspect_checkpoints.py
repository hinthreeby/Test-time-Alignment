from pathlib import Path
import json,csv,torch,re
root=Path.cwd();out=root/'25_preflight'; inv=json.loads((out/'evidence/checkpoint_inventory.json').read_text());rows=[];details=[]
for e in inv:
 p=root/e['path']
 if '/.venv/' in str(p) or '/site-packages/' in str(p):continue
 r={k:e[k] for k in ['path','sha256','mtime_utc','bytes']};r.update(status='NOT_CHECKED',architecture='NOT_FOUND',seed='NOT_FOUND',training_prompts='NOT_FOUND',states='NOT_FOUND',epochs='NOT_FOUND',training_seconds='NOT_FOUND',created_date='NOT_FOUND (mtime is not creation)',evidence='[MEASURED] sha256; [LOG] adjacent metadata / weights_only checkpoint')
 meta={}
 for q in [p.with_suffix('.json'),p.parent/'group_q_config.json']:
  if q.is_file():
   try:meta.update(json.loads(q.read_text()))
   except Exception:pass
 if p.suffix in ('.pt','.pth'):
  try:
   d=torch.load(p,map_location='cpu',weights_only=True)
   if isinstance(d,dict):
    c=d.get('config',{});c=c if isinstance(c,dict) else {}; state=d.get('state_dict',d.get('model_state_dict',{}))
    r['status']='CONFIRMED';r['architecture']=c.get('variant',c.get('family',str(d.get('architecture','NOT_FOUND'))));r['seed']=c.get('seed',meta.get('seed','NOT_FOUND'));r['epochs']=c.get('epochs',meta.get('selected_epochs','NOT_FOUND'))
    r['training_prompts']=meta.get('development_prompts',meta.get('training_size','NOT_FOUND'));r['states']=meta.get('states','NOT_FOUND')
    details.append({'path':e['path'],'keys':list(d),'config':c,'tensor_shapes':{k:list(v.shape) for k,v in state.items() if hasattr(v,'shape')}})
  except Exception as ex:r['status']='NOT_CHECKED';details.append({'path':e['path'],'safe_load_error':str(ex)})
 if isinstance(meta.get('training_prompts'),list):r['training_prompts']=len(meta['training_prompts'])
 if '/models/' in str(p) and r['architecture']=='NOT_FOUND':r['architecture']=p.stem.split('_fold')[0]
 rows.append(r)
with (out/'tables/F_routers.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'evidence/router_safe_metadata.json').write_text(json.dumps(details,indent=2))
print('inventoried',len(rows),'safe loaded',sum(r['status']=='CONFIRMED' for r in rows));print([r for r in rows if r['path'].endswith('final_router.pt')])
