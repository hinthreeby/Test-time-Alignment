#!/usr/bin/env python3
from __future__ import annotations
import fcntl,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent;OUT=ROOT/"results/parm_taro/adaptive_revisit/epoch2_complete/14_clean_protocol_reset";PYTHON="/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10"
def main():
    threshold=int(os.environ.get("MIN_FREE_MIB","15000"));interval=int(os.environ.get("CHECK_INTERVAL","30"));OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/"watcher.lock").open("w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        free=int(subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip().splitlines()[0]);print(f"GPU free={free} MiB; required={threshold}",flush=True)
        if free>=threshold:
            env=os.environ.copy();env.update({"CUDA_VISIBLE_DEVICES":"0","TOKENIZERS_PARALLELISM":"false","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True","PYTHONPATH":f"{ROOT}/Method/Router_Apdative:{ROOT}/Method/PARM_TARO:{HERE}:{ROOT}"});cmd=[PYTHON,str(HERE/"run_clean_study.py"),"--phase","all","--resume","--min-free-mib",str(threshold)];return subprocess.run(cmd,cwd=ROOT,env=env).returncode
        time.sleep(interval)
if __name__=="__main__":raise SystemExit(main())
