import csv,json,re,gzip,hashlib
from pathlib import Path
ROOT=Path('/tmp/mord-backup-20261208/staging');META=ROOT/'backup_metadata'
csv.field_size_limit(16*1024**2)
with (META/'EXPERIMENT_INVENTORY.csv').open(newline='') as f:rows=list(csv.DictReader(f));fields=list(rows[0])
fields += ['metadata_sources','aggregated_metric_values','large_field_lists']
filled=0
params={'learning_rate','batch_size','max_steps','num_train_epochs','lora_r','lora_r2','lora_alpha','mu','lambda','strength','beta','beta_help','beta_safe','alpha_order','max_new_tokens','decoding','quantization','training_seeds','selection_seed','optimizer','scheduler','weight_decay','warmup_steps','gradient_accumulation_steps','per_device_train_batch_size'}
for row in rows:
    if '/.venv' in row['experiment_path']:continue
    paths=[]
    try:paths=json.loads(row['hyperparameters'])
    except ValueError:pass
    folder=ROOT/row['experiment_path']
    for name in ('protocol.json','config.json','metadata.json','summary.json','run_metadata.json','training_config.json','method_config.json'):
        p=folder/name
        if p.is_file() and str(p.relative_to(ROOT)) not in paths:paths.append(str(p.relative_to(ROOT)))
    sources=[];hp={};metrics={};grids=[];datasets=[];checkpoints=[];evaluators=[]
    for rel in paths[:12]:
        p=ROOT/rel
        if not p.is_file() or p.stat().st_size>1024**2:continue
        try:d=json.loads(p.read_text())
        except (OSError,ValueError):continue
        if not isinstance(d,dict):continue
        sources.append(rel)
        for key in params:
            if key in d:hp[key]=d[key]
        if isinstance(d.get('hyperparameters'),dict):hp.update(d['hyperparameters'])
        for key in ('dataset','dataset_id','dataset_path','split','source'):
            if key in d:datasets.append({key:d[key]})
        for key in ('alpha_helpfulness','alpha_grid','alphas','preference_grid','preference_vectors'):
            if key in d:grids.append({key:d[key]})
        for key in ('adapter','checkpoint','checkpoint_path','base_model','model_name_or_path'):
            if key in d:checkpoints.append({key:d[key]})
        for key in ('evaluator','evaluators','evaluator_name'):
            if key in d:evaluators.append(d[key])
        for key in ('point_estimates','metrics','hv','mip','utility','hypervolume','latency','tokens_per_second'):
            if key in d:metrics[key]=d[key]
        if d.get('method') and isinstance(d['method'],str):row['method']=d['method']
        if d.get('seed') is not None:row['seed']=str(d['seed'])
        if isinstance(d.get('status'),str):row['experiment_status']='RECORDED_STATUS: '+d['status']
    if sources:
        filled+=1;row['metadata_sources']=json.dumps(sources,ensure_ascii=False)
        if hp:row['hyperparameters']=json.dumps(hp,ensure_ascii=False)
        if datasets:row['dataset']=json.dumps(datasets,ensure_ascii=False)
        if grids:row['preference_grid']=json.dumps(grids,ensure_ascii=False)
        if checkpoints:row['checkpoint']=json.dumps(checkpoints,ensure_ascii=False)
        if evaluators:row['evaluator']=json.dumps(evaluators,ensure_ascii=False)
        if metrics:row['aggregated_metric_values']=json.dumps(metrics,ensure_ascii=False)
    large={}
    for key,value in list(row.items()):
        if value and len(value.encode())>64000:
            large[key]=value;row[key]='SEE_COMPRESSED_FIELD_LIST'
    if large:
        identifier=hashlib.sha256(row['experiment_path'].encode()).hexdigest()[:24]
        rel=Path('backup_metadata/experiment_file_lists')/(identifier+'.json.gz');p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(p,'wt') as f:json.dump(large,f,ensure_ascii=False)
        row['large_field_lists']=str(rel)
with (META/'EXPERIMENT_INVENTORY.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
(META/'EXPERIMENT_METADATA_EXTRACTION.json').write_text(json.dumps({'directories_with_parsed_metadata':filled,'total_directory_records_before_venv_filter':len(rows),'scope':'up to 12 small directly referenced config/protocol/summary JSON files per experiment; recorded statuses copied without inferring completed/failed from absence'},indent=2)+'\n')
print('parsed experiment metadata directories',filled)
