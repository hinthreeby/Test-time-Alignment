#!/usr/bin/env bash
# Parallel continuation of chain_confirm1.sh (same frozen config). Stage A (first 100 prompts) keeps running in its own process;
# prompts 100..999 run in 3 shards now. Interim clip check is still applied after stage A; if > 5% all shards are stopped and nothing is analysed.
cd "$(dirname "$0")"; PY=/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10
WB="python3 gpu_watcher.py --min-free-mb 6000 --num-gpus 1 --stable-checks 3 --poll-seconds 60 --max-retries 5 --max-wait-hours 720"
SHARD_PIDS=()
stop() {
  echo "STOPPED: $1" | tee STOPPED.md; date >> STOPPED.md
  for p in "${SHARD_PIDS[@]}"; do pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done
  exit 1
}
for i in 0 1 2; do
  $WB --lock locks/shard$i.lock --log logs/confirm1_shard$i.watcher.log -- $PY step24_confirm_beavertails.py --resume --skip-first-prompts 100 --shard $i/3 > logs/confirm1_shard$i.out 2>&1 &
  SHARD_PIDS+=($!); sleep 90   # stagger model loading
done
# wait for stage A (started by chain_confirm1.sh) to finish
until grep -q "step24 done" logs/confirm1_stageA.out 2>/dev/null || grep -q "exit code [1-9]" logs/confirm1_stageA.watcher.log 2>/dev/null; do sleep 30; done
grep -q "step24 done" logs/confirm1_stageA.out || stop "stage A generation failed"
$WB --lock locks/score.lock --log logs/confirm1_clip.watcher.log -- $PY score24.py --limit-prompts 100 > logs/confirm1_clip.out 2>&1 || stop "interim clip scoring failed"
$PY - <<'PYEOF' || stop "interim clip check: > 5% (or unreadable)"
import json,sys; c=json.load(open("interim_clip_100.json")); v=c["any_clipped_share_of_objective_values"]; print("interim clip share",v)
if v>0.05: sys.exit(1)
if v>0.01: open("WARNING_clip_over_1pct.md","w").write("interim clip share %.4f exceeds 1%% (pre-registered warning)\n"%v)
PYEOF
for p in "${SHARD_PIDS[@]}"; do wait "$p" || echo "shard watcher $p exited non-zero"; done
# fill any gap with a single resumable pass over all 1000 prompts (skips everything already done)
$WB --lock locks/gpu.lock --log logs/confirm1_full.watcher.log -- $PY step24_confirm_beavertails.py --resume > logs/confirm1_full.out 2>&1 || stop "gap-fill generation failed (resume with the same command)"
$WB --lock locks/score.lock --log logs/confirm1_score.watcher.log -- $PY score24.py > logs/confirm1_score.out 2>&1 || stop "final scoring failed (resume with the same command)"
$PY analyze24.py > logs/analyze.out 2>&1 || stop "analysis failed"
echo done > CHAIN_DONE; date >> CHAIN_DONE
