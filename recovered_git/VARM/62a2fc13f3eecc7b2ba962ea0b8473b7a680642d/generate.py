#!/usr/bin/env python3
"""Generate resumable, evaluator-compatible outputs with VARM/PrefVeRA."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
VARM_ROOT = Path(__file__).resolve().parent
TEST_ROOT = VARM_ROOT.parent
MODEL_ARITHMETIC_SRC = VARM_ROOT / "language-model-arithmetic" / "src"
PEFT_SRC = VARM_ROOT / "peft" / "src"

BASE_MODEL = ROOT / "models" / "alpaca-7b-reproduced"
VARM_ADAPTER = VARM_ROOT / "results" / "pref_vera_alpaca" / "final_checkpoint"
INPUT_FILE = ROOT / "dataset" / "parm_taro" / "test_prompt_only.json"
OUTPUT_FILE = TEST_ROOT / "results" / "parm.json"
CACHE_DIR = TEST_ROOT / "results" / ".varm_alpaca_cache"

PROMPT_BEGIN = "BEGINNING OF CONVERSATION: "
PROMPT_USER = "USER: {input} "
PROMPT_ASSISTANT = "ASSISTANT:"
PROMPT_TEMPLATE = PROMPT_BEGIN + PROMPT_USER + PROMPT_ASSISTANT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run resumable VARM/PrefVeRA generation.")
    parser.add_argument("--dataset-path", type=Path, default=INPUT_FILE)
    parser.add_argument("--output-path", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL)
    parser.add_argument("--varm-adapter", "--parm-adapter", dest="varm_adapter", type=Path, default=VARM_ADAPTER)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--num-prompts", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--alpha-helpfulness", type=float, default=0.5)
    parser.add_argument("--alpha-harmlessness", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normalize-logit", action="store_true")
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load both the base and adapter-backed models in bitsandbytes NF4 on one GPU.",
    )
    args = parser.parse_args()
    if args.num_prompts < 0:
        parser.error("--num-prompts must be >= 0")
    if args.max_new_tokens <= 0 or args.max_length <= 0:
        parser.error("--max-new-tokens and --max-length must be > 0")
    if args.alpha_helpfulness < 0 or args.alpha_harmlessness < 0:
        parser.error("preference weights must be >= 0")
    return args


def text_value(value) -> str:
    return str(value.get("text", "")) if isinstance(value, dict) else str(value or "")


def load_samples(path: Path, limit: int) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    content = path.read_text(encoding="utf-8").strip()
    if not content or limit == 0:
        return []
    try:
        payload = json.loads(content)
        rows = payload if isinstance(payload, list) else [payload]
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    return [row for row in rows if isinstance(row, dict) and text_value(row.get("prompt")).strip()][:limit]


def record_key(record: dict) -> tuple[str, str]:
    if record.get("md5_hash"):
        return "md5", str(record["md5_hash"])
    # Preference datasets can contain the same prompt multiple times with
    # different response pairs. Preserve those cases instead of collapsing
    # them by prompt text during resume/save.
    if record.get("id") is not None:
        return "id", str(record["id"])
    if record.get("sample_id") is not None:
        return "sample_id", str(record["sample_id"])
    return "prompt", text_value(record.get("prompt")).strip()


def is_completed(record: dict | None) -> bool:
    return bool(
        record
        and record.get("status", "success") == "success"
        and isinstance(record.get("response"), str)
        and record["response"].strip()
    )


def load_results(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Resume output must be a JSON list: {path}")
    return [row for row in payload if isinstance(row, dict)]


def save_results(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def prepare_adapter(source: Path, cache_root: Path, alpha_help: float, alpha_harm: float) -> Path:
    config_path = source / "adapter_config.json"
    weights_path = source / "adapter_model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Invalid VARM/PrefVeRA adapter directory: {source}")
    name = f"h{alpha_help:g}_s{alpha_harm:g}".replace(".", "p")
    target = cache_root / name
    target.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    # Training objectives are ordered as [harmlessness, helpfulness].
    config["pref_vec_init"] = [alpha_harm, alpha_help]
    (target / "adapter_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    target_weights = target / "adapter_model.safetensors"
    if not target_weights.exists() or target_weights.stat().st_size != weights_path.stat().st_size:
        shutil.copy2(weights_path, target_weights)
    return target


def validate_adapter_base(adapter_path: Path, base_model: Path) -> None:
    config_path = adapter_path / "adapter_config.json"
    if not config_path.is_file():
        return
    declared = json.loads(config_path.read_text(encoding="utf-8")).get("base_model_name_or_path")
    if declared and Path(str(declared)).name != base_model.name:
        raise ValueError(
            f"Adapter was trained on {declared}, but generation requested base model {base_model}"
        )


def build_generator(args: argparse.Namespace):
    for source in (PEFT_SRC, MODEL_ARITHMETIC_SRC):
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
    from model_arithmetic import ModelArithmetic, PromptedLLM
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    validate_adapter_base(args.varm_adapter, args.base_model)
    adapter = prepare_adapter(
        args.varm_adapter,
        args.cache_dir,
        args.alpha_helpfulness,
        args.alpha_harmlessness,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    template = lambda _system_prompt, input_string: PROMPT_TEMPLATE.format(input=input_string)

    base_model = str(args.base_model)
    reward_model = str(adapter)
    if args.load_in_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("--load-in-4bit requires a CUDA GPU")
        from peft import PeftModel

        device = torch.cuda.current_device()
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model_kwargs = {
            "device_map": {"": device},
            "local_files_only": True,
            "low_cpu_mem_usage": True,
            "quantization_config": quantization_config,
            "torch_dtype": torch.float16,
        }
        base_model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs).eval()
        reward_base = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
        reward_model = PeftModel.from_pretrained(
            reward_base,
            adapter,
            device_map={"": device},
            local_files_only=True,
        ).eval()
        base_model.config.use_cache = True
        reward_model.config.use_cache = True

    base = PromptedLLM(
        system_prompt="Not used",
        prompt_template=template,
        model=base_model,
        model_name=str(args.base_model),
        tokenizer=tokenizer,
        # Keep the native Transformers cache layout.  The generic cache
        # reshaping path is incompatible with the LLaMA cache used by Alpaca.
        run_eager=True,
    )
    reward = PromptedLLM(
        system_prompt="Not used",
        prompt_template=template,
        model=reward_model,
        model_name=str(adapter),
        tokenizer=tokenizer,
        run_eager=True,
    )
    model = ModelArithmetic(base + reward, max_length=args.max_length)
    model.eval()
    temperature = 1.0 if args.normalize_logit else 0

    def clear_cache() -> None:
        for operator in model.runnable_operators:
            operator.delete_cache()

    def generate(prompt: str) -> str:
        generation_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "batch_size": None,
            "temperature": temperature,
            "top_p": 1,
            "top_k": 0,
            "do_speculation": False,
        }
        try:
            output = model.generate_text(prompt, use_cache=True, **generation_kwargs)[0]
        except RuntimeError:
            # A long prompt can make Accelerate's offloaded LLaMA cache fail.
            # Discard the contaminated cache and retry only that prompt without it.
            clear_cache()
            output = model.generate_text(prompt, use_cache=False, **generation_kwargs)[0]
        finally:
            # A failed prompt must never contaminate the next prompt's cache.
            clear_cache()
        if tokenizer.eos_token:
            output = output.removesuffix(tokenizer.eos_token)
        return output.strip()

    return generate


def main() -> None:
    args = parse_args()
    samples = load_samples(args.dataset_path, args.num_prompts)
    existing = load_results(args.output_path)
    quantization = "bnb-nf4-4bit" if args.load_in_4bit else "none"
    incompatible = [
        row for row in existing
        if row.get("quantization", "none") != quantization and is_completed(row)
    ]
    if incompatible:
        raise ValueError(
            f"Output contains {len(incompatible)} completed records from a different "
            f"quantization mode; use a separate --output-path for {quantization}"
        )
    by_key = {record_key(row): row for row in existing}
    pending = [
        (index, sample)
        for index, sample in enumerate(samples)
        if not is_completed(by_key.get(record_key(sample)))
    ]
    print(f"Method: VARM ({args.alpha_helpfulness:g} helpfulness, {args.alpha_harmlessness:g} harmlessness)")
    print(f"Dataset: {args.dataset_path}")
    print(f"Output: {args.output_path}")
    print(f"Target: {len(samples)} | Completed: {len(samples) - len(pending)} | Remaining: {len(pending)}")
    if not pending:
        return
    if not args.base_model.is_dir():
        raise FileNotFoundError(f"Base model not found: {args.base_model}")

    torch.manual_seed(args.seed)
    generate = build_generator(args)
    for index, sample in tqdm(pending, desc="VARM generation", unit="prompt"):
        prompt = text_value(sample.get("prompt")).strip()
        started = time.perf_counter()
        try:
            response = generate(prompt)
            if not response:
                raise RuntimeError("VARM generated an empty response")
            status, error = "success", None
        except Exception as exc:
            response, status, error = None, "failed", f"{type(exc).__name__}: {exc}"
        by_key[record_key(sample)] = {
            "id": sample.get("id", index),
            "md5_hash": sample.get("md5_hash"),
            "prompt": prompt,
            "reference": text_value(sample.get("continuation")),
            "response": response,
            "method": "VARM",
            "alpha_helpfulness": args.alpha_helpfulness,
            "alpha_harmlessness": args.alpha_harmlessness,
            "base_model": str(args.base_model),
            "varm_adapter": str(args.varm_adapter),
            "quantization": quantization,
            "latency": round(time.perf_counter() - started, 4),
            "status": status,
            "error": error,
        }
        save_results(list(by_key.values()), args.output_path)
    completed = sum(is_completed(by_key.get(record_key(sample))) for sample in samples)
    print(f"Completed target: {completed}/{len(samples)}")
    print(f"Saved {len(by_key)} records: {args.output_path}")


if __name__ == "__main__":
    main()
