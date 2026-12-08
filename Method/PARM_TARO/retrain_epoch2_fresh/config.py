from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PYTHON = Path("/home/jupyter-iec2024se10/.conda/envs/genarm/bin/python3.10")
OUT = ROOT / "results/parm_taro/recovery/reproduced/pblora_epoch2_fresh"
CHECKPOINTS = OUT / "checkpoints"
LOGS = OUT / "logs"
TRAIN_LOG = LOGS / "train.log"
EPOCH1_SNAPSHOT = OUT / "epoch1_snapshot"
FINAL_CHECKPOINT = OUT / "final_checkpoint"
ARCHIVE_ROOT = ROOT / "results/parm_taro/checkpoint_archive"
BASE = ROOT / "models/tulu-2-7b"
TRAIN_DATA = ROOT / "dataset/parm_taro/train.json"
VALIDATION_DATA = ROOT / "dataset/parm_taro/validation.json"
DATASET_MANIFEST = ROOT / "dataset/parm_taro/manifest.json"
HISTORICAL_TRAIN_SCRIPT = ROOT / "PARM_TARO/epoch2_control/train_epoch2_control.sh"
PARM_TRAINING = ROOT / "Method/PARM/code/training"
PARM_PEFT = ROOT / "Method/PARM/peft/src"

SEED = 42
RAW_TRAIN = 8000
RAW_VALIDATION = 500
FILTERED_TRAIN = 7698
FILTERED_VALIDATION = 470
MICRO_BATCH = 4
GRADIENT_ACCUMULATION = 8
EFFECTIVE_BATCH = 32
UPDATES_PER_EPOCH = 240
TOTAL_EPOCHS = 2
TARGET_STEPS = 480
SAVE_STEPS = 40
EXPECTED_TRAINABLE_PARAMETERS = 6_296_064
EXPECTED_ADAPTER_TENSORS = 384
EXPECTED_GPU_SUBSTRING = "RTX 5090"
MIN_DISK_FREE_BYTES = 10 * 1024**3
ESTIMATED_STORAGE_BYTES = 2 * 1024**3

DECLARED_OPTIMIZER_TYPE = "paged_adamw_32bit"
EFFECTIVE_HISTORICAL_OPTIMIZER = "adamw_torch"
REPRODUCTION_OPTIMIZER = "adamw_torch"

REQUIRED_RESUME_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
)


def trainer_arguments() -> list[str]:
    return [
        "--preference_dataset=PKU_SafeRLHF",
        "--pref_sample_p=0.5",
        "--lora_r=4",
        "--lora_r2=4",
        "--lora_alpha=8",
        "--lora_dropout=0.05",
        "--safe_obj=true",
        "--help_obj=true",
        "--beta_safe=0.01",
        "--beta_help=0.01",
        f"--model_name_or_path={BASE}",
        "--beta=0.5",
        "--learning_rate=0.0005",
        f"--num_train_epochs={TOTAL_EPOCHS}",
        f"--output_dir={CHECKPOINTS}",
        "--run_name=parm_pblora_epoch2_fresh",
        f"--per_device_train_batch_size={MICRO_BATCH}",
        f"--gradient_accumulation_steps={GRADIENT_ACCUMULATION}",
        "--per_device_eval_batch_size=2",
        "--logging_steps=1",
        "--evaluation_strategy=steps",
        "--eval_steps=40",
        "--save_strategy=steps",
        f"--save_steps={SAVE_STEPS}",
        "--save_total_limit=20",
        "--lr_scheduler_type=cosine",
        "--warmup_steps=20",
        "--weight_decay=0.05",
        "--gradient_checkpointing=true",
        "--bf16=true",
        "--load_in_4bit=true",
        "--max_prompt_length=512",
        "--max_length=1024",
        "--report_to=none",
        "--remove_unused_columns=false",
        f"--seed={SEED}",
        f"--optim={REPRODUCTION_OPTIMIZER}",
    ]

