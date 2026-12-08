import os,json,importlib.util,math
from pathlib import Path
ROOT=Path('/home/jupyter-iec2024se10/Test-time-Alignment');META=Path('/tmp/mord-backup-20261208/staging/backup_metadata')
spec=importlib.util.spec_from_file_location('backup_pair_metrics',ROOT/'test/PGC-PARM/compare_paired.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
results=[]
for evaluator in ('A','B'):
    base=ROOT/'test/PGC-PARM/results/grid11_full200'
    baseline=module.load_records(base/f'parm/scored_records_evaluator_{evaluator}.jsonl')
    candidate=module.load_records(base/f'pgc_lam025/scored_records_evaluator_{evaluator}.jsonl')
    prompts,alphas=module.validate_pairing(baseline,candidate)
    expected=json.loads((base/f'paired_{evaluator}/summary.json').read_text())['point_estimates']
    actual={'baseline':module.metrics(baseline),'candidate':module.metrics(candidate)}
    ok=all(math.isclose(actual[k][metric],expected[k][metric],abs_tol=1e-12) for k in actual for metric in ('hv','mip'))
    results.append({'evaluator':evaluator,'prompts':len(prompts),'alphas':len(alphas),'records_per_method':len(baseline),'actual':actual,'matches_saved_point_estimates':ok})
(META/'METRIC_SMOKE_TEST.json').write_text(json.dumps({'scope':'CPU-only recomputation of HV/MIP point estimates from existing full200 raw results; no generation, model scoring, training or bootstrap rerun','results':results},indent=2)+'\n')
assert all(x['matches_saved_point_estimates'] for x in results)
print('PASS: full200 A/B HV and MIP reproduced exactly from 4 raw score files')
