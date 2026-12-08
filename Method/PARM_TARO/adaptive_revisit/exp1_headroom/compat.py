"""Self-contained compatibility layer; does not restore protected PARM_TARO files."""
from __future__ import annotations
import gc,importlib,math,random,subprocess,sys,types
from pathlib import Path
from typing import Any,Sequence
import torch
from .config import ADAPTER,BASE,ROOT,SAFE_RLHF,SEED

def gpu_status()->dict:
    try:
        line=subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=15).strip().splitlines()[0];v=[x.strip() for x in line.split(",")]
        return {"gpu_name":v[0],"total_mib":int(v[1]),"free_mib":int(v[2]),"used_mib":int(v[3]),"utilization_pct":int(v[4])}
    except Exception as e:return {"error":f"{type(e).__name__}: {e}"}
def require_vram(value:int)->None:
    s=gpu_status()
    if s.get("free_mib",-1)<value:raise RuntimeError(f"LOW_VRAM_BLOCKED: need >= {value} MiB, observed {s}")
def fusion(base:torch.Tensor,guide:torch.Tensor,w:float)->torch.Tensor:return (1-float(w))*base+float(w)*guide
def set_alpha(model:Any,alpha:Sequence[float])->None:
    values=torch.tensor([float(alpha[1]),float(alpha[0])],dtype=torch.float32);updated=0
    with torch.no_grad():
        for name,target in list(model.named_parameters())+list(model.named_buffers()):
            if "pref_vec" in name:
                target.copy_(values.to(device=target.device,dtype=target.dtype));updated+=1
    if not updated:raise RuntimeError("No PBLORA pref_vec found")
class BaseView:
    def __init__(self,model):self.model=model;self.config=model.config
    def eval(self):self.model.eval();return self
    def __call__(self,*args,**kwargs):
        flags={n:p.requires_grad for n,p in self.model.named_parameters()}
        with self.model.disable_adapter():out=self.model(*args,**kwargs)
        for n,p in self.model.named_parameters():p.requires_grad_(flags[n])
        return out
def load_model():
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    for path in (ROOT/"Method/PARM/language-model-arithmetic/src",ROOT/"Method/PARM/peft/src"):
        if str(path) not in sys.path:sys.path.insert(0,str(path))
    peft=importlib.import_module("peft");tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True,use_fast=True)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    backbone=AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,low_cpu_mem_usage=True,torch_dtype=torch.float16,quantization_config=quant,device_map={"":0})
    guide=peft.PeftModel.from_pretrained(backbone,ADAPTER,is_trainable=False).eval()
    for p in guide.parameters():p.requires_grad_(False)
    return guide,BaseView(guide).eval(),tokenizer
def scorer_loader(path:Path):
    from transformers import AutoTokenizer,BitsAndBytesConfig
    package=SAFE_RLHF/"safe_rlhf";models=package/"models"
    safe=types.ModuleType("safe_rlhf");safe.__path__=[str(package)];mods=types.ModuleType("safe_rlhf.models");mods.__path__=[str(models)];sys.modules["safe_rlhf"]=safe;sys.modules["safe_rlhf.models"]=mods
    from safe_rlhf.models.score_model import AutoModelForScore
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    model=AutoModelForScore.from_pretrained(path,local_files_only=True,low_cpu_mem_usage=True,torch_dtype=torch.float16,quantization_config=quant,device_map={"":0}).eval()
    for p in model.parameters():p.requires_grad_(False)
    return model,tokenizer
def features(a:torch.Tensor,b:torch.Tensor,top_k:int=10)->dict:
    p,q=a.exp(),b.exp();m=(p+q)/2;at=torch.topk(p,top_k);bt=torch.topk(q,top_k)
    kl1=(p*(a-b)).sum();kl2=(q*(b-a)).sum();js=.5*(p*(a-m.log())).sum()+.5*(q*(b-m.log())).sum();ac=a-a.mean();bc=b-b.mean();den=ac.norm()*bc.norm()
    return {"base_entropy":float(-(p*a).sum()),"base_top1_probability":float(at.values[0]),"base_top1_top2_margin":float(at.values[0]-at.values[1]),"base_topk_mass":float(at.values.sum()),"parm_entropy":float(-(q*b).sum()),"parm_top1_probability":float(bt.values[0]),"parm_top1_top2_margin":float(bt.values[0]-bt.values[1]),"parm_topk_mass":float(bt.values.sum()),"top1_disagreement":float(at.indices[0]!=bt.indices[0]),"topk_overlap":len(set(at.indices.tolist())&set(bt.indices.tolist()))/top_k,"js_divergence":float(js),"symmetric_kl":float(.5*(kl1+kl2)),"logprob_correlation":float((ac*bc).sum()/den) if float(den)>0 else 0.}

