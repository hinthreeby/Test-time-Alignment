#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,os,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
for entry in (ROOT/"Method/Router_Apdative",ROOT/"Method/PARM_TARO",ROOT):
    if str(entry) not in sys.path:sys.path.insert(0,str(entry))
from PARM_TARO.adaptive_revisit.epoch2_complete.config import FULL_PROMPTS,OUT,PILOT_PROMPTS,PYTHON
from PARM_TARO.adaptive_revisit.epoch2_complete.manifest import build_manifest,subset
from PARM_TARO.adaptive_revisit.epoch2_complete.preflight import run as run_preflight

def _child(phase:str,prompts:int,args)->None:
    env=os.environ.copy();env["PYTHONPATH"]="{}:{}:{}{}".format(ROOT/"Method/Router_Apdative",ROOT/"Method/PARM_TARO",ROOT,(":"+env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")
    subprocess.run([str(PYTHON),str(Path(__file__).resolve()),"--phase",phase,"--num-prompts",str(prompts),"--resume","--min-free-mib",str(args.min_free_mib)],cwd=ROOT,env=env,check=True)

def main()->int:
    parser=argparse.ArgumentParser();parser.add_argument("--phase",choices=("preflight","parity","generate","reward","cost","analyze","pilot","full","all"),default="preflight");parser.add_argument("--num-prompts",type=int,default=PILOT_PROMPTS);parser.add_argument("--resume",action="store_true");parser.add_argument("--min-free-mib",type=int,default=15000);args=parser.parse_args()
    audit=run_preflight()
    if args.phase=="preflight":result=audit
    else:
        master=build_manifest();available=len({r["prompt_sha256"] for r in master});target=args.num_prompts
        if target not in {PILOT_PROMPTS,min(FULL_PROMPTS,available)}:raise SystemExit(f"--num-prompts must be {PILOT_PROMPTS} or {min(FULL_PROMPTS,available)}")
        cases=subset(master,target)
        if args.phase=="parity":
            from PARM_TARO.adaptive_revisit.epoch2_complete.generation import run_parity;result=run_parity(cases,min_free_mib=args.min_free_mib)
        elif args.phase=="generate":
            from PARM_TARO.adaptive_revisit.epoch2_complete.generation import run_dataset;result=run_dataset(cases,resume=args.resume,min_free_mib=args.min_free_mib)
        elif args.phase in {"reward","cost"}:
            from PARM_TARO.adaptive_revisit.epoch2_complete.scoring import run;result=run(args.phase,resume=args.resume,min_free_mib=args.min_free_mib)
        elif args.phase=="analyze":
            from PARM_TARO.adaptive_revisit.epoch2_complete.analysis import run;result=run(pilot=target==PILOT_PROMPTS)
        elif args.phase in {"pilot","full"}:
            if args.phase=="pilot":_child("parity",PILOT_PROMPTS,args)
            for phase in ("generate","reward","cost","analyze"):_child(phase,target,args)
            result=json.loads((OUT/("01_pilot/summary.json" if target==PILOT_PROMPTS else "04_one_step_headroom/summary.json")).read_text())
        else:
            _child("parity",PILOT_PROMPTS,args);_child("pilot",PILOT_PROMPTS,args);pilot=json.loads((OUT/"01_pilot/summary.json").read_text())
            if pilot["pilot_scale_recommended"]:_child("full",min(FULL_PROMPTS,available),args)
            result={"status":"PASS","pilot":pilot,"scaled":bool(pilot["pilot_scale_recommended"]),"long_pipeline_resume_safe":True}
    print(json.dumps(result,indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
