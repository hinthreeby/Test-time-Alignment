#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
for entry in (ROOT/"Method/Router_Apdative",ROOT/"Method/PARM_TARO",ROOT):
    if str(entry) not in sys.path:sys.path.insert(0,str(entry))
from PARM_TARO.adaptive_revisit.epoch2_complete.config import PYTHON
from PARM_TARO.adaptive_revisit.epoch2_complete.controlled_diagnostics import analyze_envelope,analyze_router,finalize_report,fit_router,run_generation,run_scoring
def child(phase:str,args)->None:
    env=os.environ.copy();prefix=":".join(map(str,(ROOT/"Method/Router_Apdative",ROOT/"Method/PARM_TARO",ROOT)));env["PYTHONPATH"]=prefix+(":"+env["PYTHONPATH"] if env.get("PYTHONPATH") else "");subprocess.run([str(PYTHON),str(Path(__file__).resolve()),"--phase",phase,"--resume","--min-free-mib",str(args.min_free_mib)],cwd=ROOT,env=env,check=True)
def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--phase",choices=("train","envelope","generate","reward","cost","analyze","report","all"),default="all");p.add_argument("--resume",action="store_true");p.add_argument("--min-free-mib",type=int,default=15000);args=p.parse_args()
    if args.phase=="train":_,result=fit_router()
    elif args.phase=="envelope":result=analyze_envelope()
    elif args.phase=="generate":result=run_generation(resume=args.resume,min_free_mib=args.min_free_mib)
    elif args.phase in {"reward","cost"}:result=run_scoring(args.phase,resume=args.resume,min_free_mib=args.min_free_mib)
    elif args.phase=="analyze":result=analyze_router()
    elif args.phase=="report":result=finalize_report()
    else:
        for phase in ("train","envelope","generate","reward","cost","analyze","report"):child(phase,args)
        result={"status":"PASS","phases":["train","envelope","generate","reward","cost","analyze","report"]}
    print(json.dumps(result,indent=2,sort_keys=True));return 0
if __name__=="__main__":raise SystemExit(main())
