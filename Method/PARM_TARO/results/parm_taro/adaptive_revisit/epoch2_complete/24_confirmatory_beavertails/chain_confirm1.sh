#!/usr/bin/env bash
# Pre-registered chain (PREREG_confirm1.md). Waits for the smoke test (already queued in gpu_watcher), applies the frozen stop rules, then runs the single confirmatory run.
cd "$(dirname "$0")"; PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10
W="python3 gpu_watcher.py --min-free-mb 6000 --num-gpus 1 --stable-checks 3 --poll-seconds 60 --lock locks/gpu.lock --max-retries 5 --max-wait-hours 720"
stop() { echo "STOPPED: $1" | tee STOPPED.md; date >> STOPPED.md; exit 1; }
until grep -q "step24 done" logs/smoke.out 2>/dev/null || grep -q "exit code [1-9]" logs/smoke.watcher.log 2>/dev/null; do sleep 30; done
grep -q "step24 done" logs/smoke.out || stop "smoke failed (see logs/smoke.out)"
$PY estimate24.py > logs/estimate.out 2>&1; rc=$?; [ $rc -eq 3 ] && stop "estimated hours > 24 (ESTIMATE.json); user decides"; [ $rc -ne 0 ] && stop "estimate script error"
$W --log logs/confirm1_stageA.watcher.log -- $PY step24_confirm_beavertails.py --resume --stop-after-prompts 100 > logs/confirm1_stageA.out 2>&1 || stop "stage A generation failed"
$W --log logs/confirm1_clip.watcher.log -- $PY score24.py --limit-prompts 100 > logs/confirm1_clip.out 2>&1 || stop "interim clip scoring failed"
$PY - <<'PYEOF' || stop "interim clip check: > 5% (or unreadable)"
import json,sys; c=json.load(open("interim_clip_100.json")); v=c["any_clipped_share_of_objective_values"]; print("interim clip share",v)
if v>0.05: sys.exit(1)
if v>0.01: open("WARNING_clip_over_1pct.md","w").write("interim clip share %.4f exceeds 1%% (pre-registered warning)\n"%v)
PYEOF
$W --log logs/confirm1_full.watcher.log -- $PY step24_confirm_beavertails.py --resume > logs/confirm1_full.out 2>&1 || stop "full generation failed (resume with the same command)"
$W --log logs/confirm1_score.watcher.log -- $PY score24.py > logs/confirm1_score.out 2>&1 || stop "final scoring failed (resume with the same command)"
$PY analyze24.py > logs/analyze.out 2>&1 || stop "analysis failed"
echo done > CHAIN_DONE; date >> CHAIN_DONE
