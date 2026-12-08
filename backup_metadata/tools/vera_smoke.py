import os,sys,json,hashlib,tempfile
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
OUT=Path('/tmp/mord-backup-20261208');VARM=OUT/'source-staging/recovered_git/VARM/62a2fc13f3eecc7b2ba962ea0b8473b7a680642d'
sys.path.insert(0,str(VARM/'peft/src'))
import torch
torch.set_num_threads(1)
from transformers import LlamaConfig,LlamaForCausalLM
from peft import PrefVeraConfig,get_peft_model,PeftModel
from safetensors.torch import load_file
cfg=LlamaConfig(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=32)
torch.manual_seed(42);base=LlamaForCausalLM(cfg)
adapter=PrefVeraConfig(r=4,obj_num=2,target_modules=['q_proj','k_proj','v_proj'],task_type='CAUSAL_LM',projection_prng_key=0)
model=get_peft_model(base,adapter);model.set_preference([0.5,0.5]);model.eval()
with torch.no_grad():out=model(input_ids=torch.tensor([[1,2,3]])).logits
assert out.shape==(1,3,64) and torch.isfinite(out).all()
temp=Path(tempfile.mkdtemp(prefix='mord-vera-smoke-',dir='/tmp'));model.save_pretrained(temp)
torch.manual_seed(42);loaded=PeftModel.from_pretrained(LlamaForCausalLM(cfg),temp);loaded.set_preference([0.5,0.5]);loaded.eval()
with torch.no_grad():again=loaded(input_ids=torch.tensor([[1,2,3]])).logits
assert torch.allclose(out,again)
cache=Path('/home/jupyter-iec2024se10/Test-time-Alignment/test/results/varm_alpaca_pku_test_hv_mip_200_4bit/adapter_cache')
files=list(cache.glob('*/adapter_model.safetensors'));hashes={hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
tensors=load_file(str(files[0]),device='cpu');projection={k:list(v.shape) for k,v in tensors.items() if 'pref_vera_A' in k or 'pref_vera_B' in k}
assert len(projection)==2 and all(torch.isfinite(t).all() for t in tensors.values())
result={'status':'PASS','custom_source':str(VARM.relative_to(OUT/'source-staging')),'tiny_cpu_forward':True,'tiny_cpu_adapter_save_reload_logits_equal':True,'trained_cached_adapter_files':len(files),'distinct_cached_weight_sha256':sorted(hashes),'trained_projection_tensors':projection,'trained_tensor_count':len(tensors),'trained_tensors_finite':True,'scope':'tiny randomly initialized CPU Llama smoke and inspection of real cached trained adapter tensors; no 7B model load, no real generation/evaluation/training resume tested'}
(OUT/'staging/backup_metadata/PREF_VERA_SMOKE_TEST.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
