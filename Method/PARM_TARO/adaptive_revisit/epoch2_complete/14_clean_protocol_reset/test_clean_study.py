import json
from clean_study import OUT,schedule_positions

def test_historical_k5_and_p1():
    assert schedule_positions("5",64)==[0,16,32,47,63]
    assert schedule_positions("1",64)==[32]
def test_schedule_bounds_and_dedup():
    for k in ("2","4","6","8","12","16","32"):
        x=schedule_positions(k,7);assert x==sorted(set(x));assert min(x)>=0 and max(x)<=6
def test_clean_splits_disjoint():
    x=json.loads((OUT/"prompt_overlap_matrix.json").read_text());assert x["status"]=="PASS";assert all(not v for v in x["off_diagonal_hashes"].values())
def test_final_holdout_policy():
    x=json.loads((OUT/"clean_split_manifest.json").read_text());assert x["final_holdout"]["unique_prompts"]==300;assert len(x["final_holdout"]["entries"])==300
