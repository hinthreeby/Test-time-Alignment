#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from scaling import *

PHASES=("prepare","states","state_reward","state_cost","values","audit","train","select","freeze","confirm","confirm_reward","confirm_cost","confirm_analyze","confirm_states","confirm_state_reward","confirm_state_cost","confirm_values","confirm_quality","finalize","report")
def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--phase",required=True,choices=(*PHASES,"all"));p.add_argument("--resume",action="store_true");p.add_argument("--min-free-mib",type=int,default=15000);a=p.parse_args();phases=PHASES if a.phase=="all" else (a.phase,)
    for phase in phases:
        if phase=="prepare":r=prepare()
        elif phase=="states":r=build_dev_states(resume=a.resume,min_free_mib=a.min_free_mib)
        elif phase=="state_reward":r=score_dev_states("reward",resume=a.resume,min_free_mib=min(a.min_free_mib,10000))
        elif phase=="state_cost":r=score_dev_states("cost",resume=a.resume,min_free_mib=min(a.min_free_mib,10000))
        elif phase=="values":r=build_dev_values()
        elif phase=="audit":r=data_audit()
        elif phase=="train":r=train_and_evaluate(resume=a.resume)
        elif phase=="select":r=select_size()
        elif phase=="freeze":r=freeze_before_confirm2()
        elif phase=="confirm":r=generate_confirm2(resume=a.resume,min_free_mib=a.min_free_mib)
        elif phase=="confirm_reward":r=score_confirm2("reward",resume=a.resume,min_free_mib=min(a.min_free_mib,10000))
        elif phase=="confirm_cost":r=score_confirm2("cost",resume=a.resume,min_free_mib=min(a.min_free_mib,10000))
        elif phase=="confirm_analyze":r=analyze_confirm2()
        elif phase=="confirm_states":r=build_confirm2_states(resume=a.resume,min_free_mib=a.min_free_mib)
        elif phase=="confirm_state_reward":r=score_confirm2_states("reward",resume=a.resume,min_free_mib=min(a.min_free_mib,10000))
        elif phase=="confirm_state_cost":r=score_confirm2_states("cost",resume=a.resume,min_free_mib=min(a.min_free_mib,10000))
        elif phase=="confirm_values":r=build_confirm2_values()
        elif phase=="confirm_quality":r=confirm2_quality()
        elif phase=="finalize":r=finalize()
        elif phase=="report":r=report()
        print(json.dumps({phase:r},indent=2),flush=True)
    return 0
if __name__=="__main__":raise SystemExit(main())

