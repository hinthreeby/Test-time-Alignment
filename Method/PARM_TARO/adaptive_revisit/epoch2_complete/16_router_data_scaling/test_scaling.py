from __future__ import annotations
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent;spec=importlib.util.spec_from_file_location("scaling",HERE/"scaling.py");scaling=importlib.util.module_from_spec(spec);assert spec.loader is not None;spec.loader.exec_module(scaling)

def test_frozen_allocation_arithmetic():
    assert scaling.TRAIN_UNIVERSE+scaling.COMMON_VAL+scaling.CONFIRM2==483
    assert scaling.TRAIN_UNIVERSE+scaling.COMMON_VAL==400
    assert scaling.SIZES[-1]==350

def test_prepare_freezes_disjoint_sets_without_final_content():
    result=scaling.prepare();assert result["overlap_audit"]=="PASS"
    split=__import__('json').loads((scaling.OUT/"split_freeze_before_generation.json").read_text())
    sets=[{r["prompt_sha256"] for r in split[k]["entries"]} for k in ("router_train_universe","router_common_validation","fresh_confirm_dev_2","final_holdout")]
    assert all(not sets[i]&sets[j] for i in range(len(sets)) for j in range(i+1,len(sets)))
    assert all("prompt" not in r for r in split["final_holdout"]["entries"])

def test_nested_sizes():
    m=__import__('json').loads((scaling.OUT/"training_size_manifest.json").read_text());nested=m["prompt_hashes_by_size"]
    for a,b in zip(scaling.SIZES,scaling.SIZES[1:]):assert nested[str(a)]==nested[str(b)][:a]

def test_historical_schedule_and_fixed_k():
    assert scaling.FIXED_K=="12"
    assert scaling.clean.schedule_positions("5",64)==[0,16,32,47,63]

def test_size_bootstrap_uses_frozen_seed_and_handles_best(monkeypatch,tmp_path):
    monkeypatch.setattr(scaling,"OUT",tmp_path)
    prediction_dir=tmp_path/"04_offline_eval/predictions";prediction_dir.mkdir(parents=True)
    for n,offset in ((50,0.0),(150,0.1)):
        for seed in scaling.SEEDS:
            scaling.atomic_csv(prediction_dir/f"n{n}_seed{seed}.csv",[
                {"prompt_sha256":"p0","selected_true_advantage":offset+seed/10000},
                {"prompt_sha256":"p1","selected_true_advantage":offset+0.01+seed/10000},
            ])
    same=scaling._bootstrap_size_difference(150,150,reps=20)
    different=scaling._bootstrap_size_difference(50,150,reps=20)
    assert same["ci95"]==[0.0,0.0]
    assert different["mean_difference"]<0
    assert same["replicates"]==20

def test_gpu_status_queries_visible_gpu_without_id_filter(monkeypatch):
    seen={}
    def fake_check_output(command,**kwargs):
        seen["command"]=command
        return "0, GPU-test, Test GPU, 24576, 18300, 6276, 7\n"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","0")
    monkeypatch.setattr(scaling.subprocess,"check_output",fake_check_output)
    status=scaling.get_gpu_status()
    assert "--id=0" not in seen["command"]
    assert status["index"]==0
    assert status["free_mib"]==18300

def test_gpu_wait_recovers_from_nvml_failure_and_low_memory(monkeypatch):
    statuses=iter((
        {"error":"CalledProcessError: transient NVML failure"},
        {"index":0,"free_mib":12000},
        {"index":0,"free_mib":18000},
    ))
    sleeps=[]
    monkeypatch.setenv("PHASE16_GPU_WAIT_INTERVAL_SECONDS","5")
    monkeypatch.setenv("PHASE16_GPU_WAIT_TIMEOUT_SECONDS","0")
    monkeypatch.setattr(scaling,"get_gpu_status",lambda:next(statuses))
    monkeypatch.setattr(scaling.time,"sleep",lambda seconds:sleeps.append(seconds))
    status=scaling.require_free_vram(15000)
    assert status["free_mib"]==18000
    assert sleeps==[5,5]

