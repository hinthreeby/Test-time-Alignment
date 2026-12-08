from __future__ import annotations
import json
from pathlib import Path
from .config import ACTION_WEIGHTS,OUT,SEED
from .io_utils import atomic_json

def require_unsealed(split:str)->None:
    if split!="holdout":return
    freeze=OUT/"07_router_models/method_freeze.json"
    if not freeze.is_file():raise RuntimeError("SEALED HOLDOUT: freeze router/features/threshold/policy round before access")
    value=json.loads(freeze.read_text())
    required=("feature_family","router","threshold","policy_iteration_round","sha256")
    if not all(k in value for k in required):raise RuntimeError("invalid method_freeze.json")

def prepare()->dict:
    contracts={
        "seed":SEED,"candidate_weights":list(ACTION_WEIGHTS),"grouping_unit":"unique prompt",
        "learning_curve_state_counts":[100,250,500,1000,1500,2000,"all"],
        "targets":{
            "A":"best-weight multiclass with margin-tolerant labels",
            "B":"pairwise action ranking; omit pairs inside utility tolerance",
            "C":"Q/advantage regression A(s,w)=Q_one_step(s,w)-Q_one_step(s,w_static)",
        },
        "margin_tolerances":[0.0,0.0025,0.005,0.01],
        "feature_families":{
            "F1":"alpha, position, entropy/margin, Base/PARM disagreement, KL/JS/TV, overlap",
            "F2":"F1 + top-50 token/logprob structure",
            "F3":"F2 + full Base hidden state through trainable 128-d projection",
            "F4":"F3 + PARM hidden and hidden difference through matched trainable projections",
            "F5":"F4 + K=8 recent hidden states through one-layer GRU",
        },
        "router_formulations":{
            "R1":"best-weight classifier","R2":"action-conditioned Q/advantage; choose argmax over all 11 weights every token",
            "R3":"selective R2; use static unless predicted advantage exceeds DEV-selected threshold",
        },
        "policy_iteration":{"initial":"pi_0 static w=0.5","maximum_rounds":2,"continuation":"take w now then continue with pi_k","stop":"pi_1 fails to improve DEV MIP/HV"},
        "sealed_holdout":{"access_requires":"07_router_models/method_freeze.json","open_exactly_once":True,"selection_metrics":"TRAIN/DEV only"},
        "final_baselines":["Base LM","Static PARM Epoch-2","historical-style router","R2 full-token adaptive","R3 selective","best policy-consistent pi_k"],
        "one_step_oracle_is_diagnostic_only":True,
    }
    atomic_json(OUT/"00_provenance/study_contract.json",contracts);return contracts
