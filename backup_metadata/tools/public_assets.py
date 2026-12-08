import json, csv, hashlib, urllib.request, urllib.error, time
from pathlib import Path
ROOT=Path('/home/jupyter-iec2024se10/Test-time-Alignment');HOME=ROOT.parent;META=Path('/tmp/mord-backup-20261208/staging/backup_metadata')
hub=HOME/'.cache/huggingface/hub'
mapping={'alpaca-7b-reproduced':'PKU-Alignment/alpaca-7b-reproduced','beaver-7b-v1.0-cost':'PKU-Alignment/beaver-7b-v1.0-cost','beaver-7b-v1.0-reward':'PKU-Alignment/beaver-7b-v1.0-reward','tulu-2-7b':'allenai/tulu-2-7b','gpt2-xl':'openai-community/gpt2-xl','gpt2-large':'openai-community/gpt2-large','gpt2-small':'openai-community/gpt2','distilbert-sst2':'distilbert/distilbert-base-uncased-finetuned-sst-2-english','helpfulness-deberta-v3-large':'OpenAssistant/reward-model-deberta-v3-large','helpfulness-deberta-v3-large-v2':'OpenAssistant/reward-model-deberta-v3-large-v2','sentiment-roberta-large-english':'siebert/sentiment-roberta-large-english','toxic-bert':'unitary/toxic-bert'}
assets=[]
for local,rid in mapping.items():
    cache=hub/('models--'+rid.replace('/','--')); revisions=[]
    if (cache/'snapshots').exists():revisions=[p.name for p in (cache/'snapshots').iterdir()]
    localdir=ROOT/'models'/local
    if not localdir.exists():continue
    if not revisions:
        revisions=sorted({p.read_text().splitlines()[0] for p in localdir.glob('.cache/huggingface/download/**/*.metadata') if p.read_text().splitlines()})
    assets.append({'repo_type':'model','repo_id':rid,'local_path':str(localdir),'revisions':revisions,'source':'explicit project model directory matched to public upstream; file hashes must verify'})
for cache in sorted(hub.glob('*--*')):
    if not cache.is_dir() or not (cache/'snapshots').exists():continue
    kind='dataset' if cache.name.startswith('datasets--') else 'model'
    rid=cache.name.split('--',1)[1].replace('--','/')
    revisions=[p.name for p in (cache/'snapshots').iterdir()]
    assets.append({'repo_type':kind,'repo_id':rid,'local_path':str(cache),'revisions':revisions,'source':'external HF cache'})
for asset in assets:
    asset['verified_revisions']=[];asset['errors']=[]
    # If local copied model has no exact revision, record current upstream only as a candidate.
    revisions=asset['revisions'] or ['main']
    for revision in revisions:
        url=f"https://huggingface.co/api/{'datasets' if asset['repo_type']=='dataset' else 'models'}/{asset['repo_id']}/revision/{revision}?blobs=true"
        try:
            with urllib.request.urlopen(url,timeout=25) as r:data=json.load(r)
            asset['verified_revisions'].append({'revision':data['sha'],'requested_revision':revision,'private':data.get('private'),'gated':data.get('gated'),'license':data.get('cardData',{}).get('license'),'files':data.get('siblings',[])})
        except Exception as e:asset['errors'].append({'revision':revision,'error':str(e)})
    asset['url']=f"https://huggingface.co/{'datasets/' if asset['repo_type']=='dataset' else ''}{asset['repo_id']}"
    print(asset['repo_id'],len(asset['verified_revisions']),'verified metadata revisions',flush=True)
(META/'PUBLIC_ASSET_PROVENANCE.json').write_text(json.dumps(assets,indent=2)+'\n')
