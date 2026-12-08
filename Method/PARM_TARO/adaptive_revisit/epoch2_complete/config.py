from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/parm_taro/adaptive_revisit/epoch2_complete"
VALIDATION = ROOT / "dataset/parm_taro/validation.json"
PROTOCOL = ROOT / "results/parm_taro/evaluation/protocol/protocol_lock.json"
BASE = ROOT / "models/tulu-2-7b"
ADAPTER = ROOT / "results/parm_taro/recovery/reproduced/pblora_epoch2_fresh/final_checkpoint"
ADAPTER_SHA256 = "d02c327c22dc106499b3ee035ee18380b8ee4c9a79a7627fdbd9efbf808e1987"
REWARD = ROOT / "models/beaver-7b-v1.0-reward"
COST = ROOT / "models/beaver-7b-v1.0-cost"
PYTHON = Path("/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10")

ALPHAS = ((0.0, 1.0), (0.25, 0.75), (0.5, 0.5), (0.75, 0.25), (1.0, 0.0))
ACTION_WEIGHTS = tuple(round(i / 10, 1) for i in range(11))
STATIC_WEIGHT = 0.5
PILOT_PROMPTS = 25
FULL_PROMPTS = 100
POSITIONS_PER_CASE = 5
MAX_NEW_TOKENS = 64
TOP_K = 50
SEED = 42
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)

PHASE_DIRS = (
    "00_provenance", "01_pilot", "02_state_dataset",
    "03_same_token_distribution", "04_one_step_headroom",
    "05_learning_curve", "06_feature_ablation", "07_router_models",
    "08_policy_iteration", "09_e2e_holdout",
)
