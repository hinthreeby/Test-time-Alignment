#!/usr/bin/env python3
from __future__ import annotations
import fcntl,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
for entry in (ROOT/"Method/Router_Apdative",ROOT/"Method/PARM_TARO",ROOT):
    if str(entry) not in sys.path:sys.path.insert(0,str(entry))
from PARM_TARO.adaptive_revisit.epoch2_complete.config import OUT,PYTHON

def main()->int:
    threshold=int(os.environ.get("MIN_FREE_MIB","15000"));interval=int(os.environ.get("CHECK_INTERVAL","15"));OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/"watcher.lock").open("w")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return 2
    command=[str(PYTHON),str(Path(__file__).with_name("run_study.py")),"--phase","all","--resume","--min-free-mib",str(threshold)]
    while True:
        free=int(subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip().splitlines()[0])
        print(f"GPU free={free} MiB; required={threshold}",flush=True)
        if free>=threshold:
            env=os.environ.copy();env.update({"CUDA_VISIBLE_DEVICES":"0","TOKENIZERS_PARALLELISM":"false","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"});return subprocess.run(command,cwd=ROOT,env=env).returncode
        time.sleep(interval)
if __name__=="__main__":raise SystemExit(main())
