from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/parm_taro/adaptive_revisit/exp1_headroom"
VALIDATION = ROOT / "dataset/parm_taro/validation.json"
PROTOCOL = ROOT / "results/parm_taro/evaluation/protocol/protocol_lock.json"
BASE = ROOT / "models/tulu-2-7b"
ADAPTER = ROOT / "results/parm_taro/recovery/reproduced/pblora_epoch2_control/final_checkpoint"
ADAPTER_SHA = "73c91f162a970cc41c3b0b8ef83ede36ebd6fcda100a6712320482b4b657100b"
REWARD = ROOT / "models/beaver-7b-v1.0-reward"
COST = ROOT / "models/beaver-7b-v1.0-cost"
ALPHAS = ((0., 1.), (.25, .75), (.5, .5), (.75, .25), (1., 0.))
COARSE_WEIGHTS = (0., .2, .4, .6, .8, 1.)
FIXED_WEIGHT = .5  # author lambda=1 => w=lambda/(1+lambda)
EVALUATED_WEIGHTS = tuple(sorted(set(COARSE_WEIGHTS + (FIXED_WEIGHT,))))
EPSILONS = (0., .0025, .005, .01)
PILOT_PROMPTS = 25
TARGET_PROMPTS = 100
MAX_NEW_TOKENS = 64
TOP_K = 10
SEED = 42
GENERATION_STATE = OUT / "generation_state"
HIDDEN_STATE = OUT / "hidden_state"
SCORE_STATE = OUT / "score_state"
