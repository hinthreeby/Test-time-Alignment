import json, hashlib, subprocess, sys, platform
from pathlib import Path
H=Path(__file__).resolve().parent; E=H.parent
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<22),b""): h.update(b)
    return h.hexdigest()
inputs=["02_state_dataset/states.csv","04_one_step_headroom/action_values.csv","02_state_dataset/counterfactual_rollouts.jsonl","19_guidance_decision_diagnostic/counterfactual_q_diagnostic.csv","19_guidance_decision_diagnostic/run.log","14_clean_protocol_reset/previously_touched_prompt_hashes.json","14_clean_protocol_reset/development_pool_manifest.json","14_clean_protocol_reset/clean_split_manifest.json"]
scripts=["step1_headroom_analysis.py","step1b_top10_entropy.py","step2_sparse_static_parm.py","step2_score.py","step2_analysis.py","gpu_watcher.py","run_phase.sh","common20.py","make_report_step1.py"]
conda="/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10"
vers=subprocess.run([conda,"-c","import torch,transformers,peft,numpy,pandas;print({'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'numpy':numpy.__version__,'pandas':pandas.__version__})"],capture_output=True,text=True).stdout.strip().splitlines()[-1]
m={"phase":"20_sparse_guidance_diagnostic","prereg_sha256":(H/"PREREG.sha256").read_text().split()[0],"prereg_file_sha256_now":sha(H/"PREREG.md"),
 "seeds":{"bootstrap":20260101,"permutations":"same rng stream","random_gate":[1,2],"torch":20260101},"bootstrap_reps":5000,
 "inputs_sha256":{p:sha(E/p) for p in inputs},"scripts_sha256":{p:sha(H/p) for p in scripts},"adapter_sha256":"d02c327c22dc106499b3ee035ee18380b8ee4c9a79a7627fdbd9efbf808e1987",
 "python_conda":conda,"versions_conda":vers,"platform":platform.platform(),"final_holdout_touched":False,
 "commands_run":["python step1_headroom_analysis.py [--top10 step1/top10_entropy.csv]","gpu_watcher.py ... step1b_top10_entropy.py --smoke / --resume","gpu_watcher.py ... step2_sparse_static_parm.py --phase calib|2a|2b --smoke","gpu_watcher.py --min-free-mb 22000 ... ./run_phase.sh calib 4","chain_2a.sh (run_phase.sh 2a 4; step2_score.py --resume)"]}
(H/"manifest.json").write_text(json.dumps(m,indent=1))
