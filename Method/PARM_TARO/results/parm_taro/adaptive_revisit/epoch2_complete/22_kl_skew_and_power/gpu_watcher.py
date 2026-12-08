#!/usr/bin/env python3
"""Shared-GPU watcher (re-implementation from the PROMPT spec; the user's original gpu_watcher.py was not found).
Waits until >= --num-gpus GPUs have >= --min-free-mb MiB free for --stable-checks consecutive polls, takes a flock,
sets CUDA_VISIBLE_DEVICES, runs the command, retries on CUDA OOM. Never kills any process.
"""
from __future__ import annotations
import argparse, collections, fcntl, os, subprocess, sys, time
from datetime import datetime

def now(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def free_mb():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True)
    return {int(l.split(",")[0]): int(l.split(",")[1]) for l in out.strip().splitlines()}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-free-mb", type=int, required=True); ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--stable-checks", type=int, default=3); ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--lock", required=True); ap.add_argument("--log", required=True)
    ap.add_argument("--max-retries", type=int, default=5); ap.add_argument("--max-wait-hours", type=float, default=72)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(); cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd: print("no command", file=sys.stderr); return 2
    os.makedirs(os.path.dirname(a.lock) or ".", exist_ok=True); os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    log = open(a.log, "a", buffering=1)
    def L(m): log.write(f"[{now()}] {m}\n")
    lock = open(a.lock, "w")
    L(f"waiting for lock {a.lock}")
    fcntl.flock(lock, fcntl.LOCK_EX); L("lock acquired")
    deadline = time.time() + a.max_wait_hours * 3600; attempt = 0
    while True:
        stable = 0; chosen = None
        while True:
            if time.time() > deadline: L("max wait exceeded"); return 3
            f = free_mb(); ok = sorted([i for i, v in f.items() if v >= a.min_free_mb], key=lambda i: -f[i])
            if len(ok) >= a.num_gpus:
                cur = ok[:a.num_gpus]; stable = stable + 1 if cur == chosen else 1; chosen = cur
            else: stable = 0; chosen = None
            L(f"free MiB={f} need>={a.min_free_mb} stable={stable}/{a.stable_checks}")
            if stable >= a.stable_checks: break
            time.sleep(a.poll_seconds)
        env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, chosen)); env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        L(f"run attempt {attempt+1}: CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} cmd={' '.join(cmd)}")
        tail = collections.deque(maxlen=200)
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout: sys.stdout.write(line); sys.stdout.flush(); tail.append(line)
        rc = p.wait(); L(f"exit code {rc}")
        if rc == 0: return 0
        oom = any("out of memory" in l.lower() or "LOW_VRAM_BLOCKED" in l for l in tail)
        attempt += 1
        if oom and attempt <= a.max_retries: L(f"OOM/low-VRAM -> retry {attempt}/{a.max_retries} after wait"); time.sleep(a.poll_seconds); continue
        return rc

if __name__ == "__main__":
    raise SystemExit(main())
