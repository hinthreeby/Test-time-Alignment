#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from PARM_TARO.adaptive_parm.token_headroom.path_bootstrap import bootstrap_import_paths,subprocess_environment
bootstrap_import_paths(ROOT)
from PARM_TARO.adaptive_parm.token_headroom.io import atomic_json,atomic_text,sha256_file
from PARM_TARO.adaptive_revisit.exp1_headroom.config import ADAPTER,ADAPTER_SHA,BASE,COST,EVALUATED_WEIGHTS,FIXED_WEIGHT,OUT,PILOT_PROMPTS,PROTOCOL,REWARD,TARGET_PROMPTS
from PARM_TARO.adaptive_revisit.exp1_headroom.manifest import build_manifest,subset
PYTHON="/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10"
def preflight():
    manifest=build_manifest();available=len({r["prompt_sha256"] for r in manifest});digest=sha256_file(ADAPTER/"adapter_model.safetensors") if (ADAPTER/"adapter_model.safetensors").is_file() else None;checks={"base":(BASE/"config.json").is_file(),"adapter_sha":digest==ADAPTER_SHA,"reward":REWARD.is_dir(),"cost":COST.is_dir(),"protocol":PROTOCOL.is_file(),"fresh_manifest":PILOT_PROMPTS<=available<=TARGET_PROMPTS and len(manifest)==available*5,"validation_only":all(r["split"]=="validation" for r in manifest),"fixed_weight_equation":abs(FIXED_WEIGHT-.5)<1e-12};result={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"loads_large_models":False,"adapter_sha256":digest,"w_fixed_parm":FIXED_WEIGHT,"author_parm_mapping":"(a+lambda*b)/(1+lambda), lambda=1 => w=0.5","coarse_grid_plus_control":list(EVALUATED_WEIGHTS),"pilot":{"prompts":PILOT_PROMPTS,"cases":PILOT_PROMPTS*5,"maximum_states":PILOT_PROMPTS*10},"full":{"target_prompts":TARGET_PROMPTS,"available_fresh_prompts":available,"target_shortfall":TARGET_PROMPTS-available,"cases":available*5,"maximum_states":available*10},"test_set_used":False,"router_training":False};atomic_json(OUT/"preflight.json",result);return result
def child(phase,prompts,args):subprocess.run([PYTHON,str(Path(__file__).resolve()),"--phase",phase,"--num-prompts",str(prompts),"--resume","--min-free-mib",str(args.min_free_mib)],cwd=ROOT,env=subprocess_environment(ROOT),check=True)
def finalize(pilot,final,scaled,available):
    final=dict(final);final.update({"pilot_result":pilot,"full_100_prompts_ran":scaled and available==TARGET_PROMPTS,"scaled_all_available_fresh_prompts_ran":scaled,"available_fresh_prompts":available,"resume_command":f"{PYTHON} PARM_TARO/adaptive_revisit/exp1_headroom/run_exp1.py --phase all --resume --min-free-mib 15000","watcher_command":f"{PYTHON} PARM_TARO/adaptive_revisit/exp1_headroom/watch_and_run.py"});atomic_json(OUT/"headroom_summary.json",final);atomic_text(OUT/"report.md",(OUT/"report.md").read_text()+f"\n## Fail-fast execution\n\n- Pilot: `{pilot['verdict']}`; scale: `{pilot['pilot_scale_recommended']}`.\n- Full 100 ran: `{scaled and available==TARGET_PROMPTS}`.\n- Available fresh prompts: `{available}`; scaled available set ran: `{scaled}`.\n");return final
def main():
    p=argparse.ArgumentParser();p.add_argument("--phase",choices=("all","generate","reward","cost","analyze"),default="all");p.add_argument("--num-prompts",type=int,default=PILOT_PROMPTS);p.add_argument("--resume",action="store_true");p.add_argument("--dry-run",action="store_true");p.add_argument("--min-free-mib",type=int,default=15000);args=p.parse_args();audit=preflight()
    if args.dry_run:print(json.dumps(audit,indent=2));return 0 if audit["status"]=="PASS" else 2
    if audit["status"]!="PASS":return 2
    master=build_manifest();available=len({r["prompt_sha256"] for r in master})
    if args.num_prompts not in {PILOT_PROMPTS,available}:raise SystemExit(f"--num-prompts must be {PILOT_PROMPTS} or {available}")
    cases=subset(master,args.num_prompts)
    if args.phase=="all":
        for phase in ("generate","reward","cost","analyze"):child(phase,PILOT_PROMPTS,args)
        pilot=json.loads((OUT/"pilot_summary.json").read_text())
        if pilot["pilot_scale_recommended"]:
            for phase in ("generate","reward","cost","analyze"):child(phase,available,args)
            result=finalize(pilot,json.loads((OUT/"headroom_summary.json").read_text()),True,available)
        else:result=finalize(pilot,pilot,False,available)
    elif args.phase=="generate":
        from PARM_TARO.adaptive_revisit.exp1_headroom.generation import run;result=run(cases,resume=args.resume,min_free_mib=args.min_free_mib)
    elif args.phase in {"reward","cost"}:
        from PARM_TARO.adaptive_revisit.exp1_headroom.scoring import run;result=run(args.phase,resume=args.resume,min_free_mib=args.min_free_mib)
    else:
        from PARM_TARO.adaptive_revisit.exp1_headroom.analysis import run;result=run(stage="pilot" if args.num_prompts==PILOT_PROMPTS else "full",expected_prompts=args.num_prompts)
    print(json.dumps(result,indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
