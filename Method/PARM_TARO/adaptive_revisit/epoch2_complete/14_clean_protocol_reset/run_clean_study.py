#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
from clean_study import *

def report(final=None):
    dev=json.loads((OUT/"development_pool_manifest.json").read_text());clean=json.loads((OUT/"clean_split_manifest.json").read_text());overlap=json.loads((OUT/"prompt_overlap_matrix.json").read_text());sel=json.loads((OUT/"selected_k.json").read_text()) if (OUT/"selected_k.json").is_file() else {"selected_k":None};cv=sel.get("selected_metrics") or {}
    if final is None and (OUT/"clean_confirm_adaptive.json").is_file():
        a=json.loads((OUT/"clean_confirm_adaptive.json").read_text());b=json.loads((OUT/"clean_confirm_bootstrap.json").read_text());final={"label":a["decision_label"],"delta":a["delta_vs_static"],"adaptive":a["metrics"],"bootstrap":b}
    label=(final or {}).get("label","SPARSE_GAIN_NOT_REPLICATED" if sel.get("selected_k") is None else "PENDING_CLEAN_CONFIRM")
    delta=(final or {}).get("delta",{});boot=(final or {}).get("bootstrap",{});actual=(final or {}).get("adaptive",{}).get("actual_token_changes_per_response")
    text=f"""# Clean protocol reset and intervention-density study

Old DEV and old holdout are retired as exploratory contaminated data. The future FINAL_HOLDOUT was reserved by ID/hash only and was not generated, state-built, scored, or used for decisions.

## Split reset

- Router development prompts: {dev['available_unique_prompts']} (all untouched validation prompts available; target shortfall {dev['target_shortfall']}).
- CLEAN_CONFIRM_DEV: {clean['clean_confirm_dev']['unique_prompts']}.
- FINAL_HOLDOUT: {clean['final_holdout']['unique_prompts']}.
- Prompt overlap audit: {overlap['status']}.

## Selection and confirmation

- Selected k: {sel.get('selected_k')}.
- Development CV delta MIP/HV: {cv.get('delta_mip')} / {cv.get('delta_hv')}.
- Clean-confirm delta MIP/HV: {delta.get('mip')} / {delta.get('hv')}.
- Clean-confirm MIP CI: {boot.get('delta_mip_ci95')}.
- Clean-confirm HV CI: {boot.get('delta_hv_ci95')}.
- Mean actual token changes/response: {actual}.
- Decision: **{label}**.
""";(OUT/"report.md").write_text(text);return {"development_prompts":dev["available_unique_prompts"],"clean_confirm_prompts":100,"final_holdout_prompts":300,"overlap":overlap["status"],"selected_k":sel.get("selected_k"),"cv_delta_mip":cv.get("delta_mip"),"cv_delta_hv":cv.get("delta_hv"),"clean_delta_mip":delta.get("mip"),"clean_delta_hv":delta.get("hv"),"clean_mip_ci":boot.get("delta_mip_ci95"),"clean_hv_ci":boot.get("delta_hv_ci95"),"actual_changes_per_response":actual,"final_holdout_untouched":True,"decision":label}

def main():
    p=argparse.ArgumentParser();p.add_argument("--phase",required=True,choices=("prepare","states","state_reward","state_cost","values","train_cv","generate_cv","cv_reward","cv_cost","analyze_cv","freeze","confirm","confirm_reward","confirm_cost","analyze_confirm","report","all"));p.add_argument("--resume",action="store_true");p.add_argument("--min-free-mib",type=int,default=15000);a=p.parse_args();phases=("prepare","states","state_reward","state_cost","values","train_cv","generate_cv","cv_reward","cv_cost","analyze_cv","freeze","confirm","confirm_reward","confirm_cost","analyze_confirm","report") if a.phase=="all" else (a.phase,);result={}
    for phase in phases:
        if phase=="prepare":result[phase]=prepare()
        elif phase=="states":result[phase]=build_states(a.resume,a.min_free_mib)
        elif phase=="state_reward":result[phase]=score_rollouts("reward",a.resume,min(a.min_free_mib,10000))
        elif phase=="state_cost":result[phase]=score_rollouts("cost",a.resume,min(a.min_free_mib,10000))
        elif phase=="values":result[phase]=build_values()
        elif phase=="train_cv":result[phase]=train_cv()
        elif phase=="generate_cv":result[phase]=generate_cv(a.resume,a.min_free_mib)
        elif phase=="cv_reward":result[phase]=score_generations("cv",INTERNAL/"cv_generations.jsonl","reward",a.resume,min(a.min_free_mib,10000))
        elif phase=="cv_cost":result[phase]=score_generations("cv",INTERNAL/"cv_generations.jsonl","cost",a.resume,min(a.min_free_mib,10000))
        elif phase=="analyze_cv":result[phase]=analyze_cv()
        elif phase=="freeze":
            result[phase]=train_final_and_freeze()
            if result[phase].get("status")=="NO_ELIGIBLE_K":result["report"]=report();break
        elif phase=="confirm":result[phase]=generate_confirm(a.resume,a.min_free_mib)
        elif phase=="confirm_reward":result[phase]=score_generations("confirm",INTERNAL/"clean_confirm_generations.jsonl","reward",a.resume,min(a.min_free_mib,10000))
        elif phase=="confirm_cost":result[phase]=score_generations("confirm",INTERNAL/"clean_confirm_generations.jsonl","cost",a.resume,min(a.min_free_mib,10000))
        elif phase=="analyze_confirm":result[phase]=analyze_confirm()
        elif phase=="report":result[phase]=report()
        print(json.dumps({phase:result.get(phase)},indent=2),flush=True)
    return 0
if __name__=="__main__":raise SystemExit(main())
