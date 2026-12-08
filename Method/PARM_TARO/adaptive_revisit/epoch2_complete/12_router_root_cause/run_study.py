#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5]
for p in (ROOT/"Method/Router_Apdative",ROOT/"Method/PARM_TARO",ROOT,Path(__file__).parent):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from study import run_group_train,run_h1,run_h2
from online import run_generation,run_scoring
from analyze import run_analysis
def main():
    p=argparse.ArgumentParser();p.add_argument("--phase",choices=("h1","h2","group_train","generate","reward","cost","analyze"),required=True);p.add_argument("--resume",action="store_true");p.add_argument("--min-free-mib",type=int,default=15000);a=p.parse_args()
    if a.phase=="h1":result=run_h1()
    elif a.phase=="h2":result=run_h2()
    elif a.phase=="group_train":result=run_group_train()
    elif a.phase=="generate":result=run_generation(resume=a.resume,min_free_mib=a.min_free_mib)
    elif a.phase in {"reward","cost"}:result=run_scoring(a.phase,resume=a.resume,min_free_mib=a.min_free_mib)
    else:result=run_analysis()
    print(json.dumps(result,indent=2,sort_keys=True));return 0
if __name__=="__main__":raise SystemExit(main())
