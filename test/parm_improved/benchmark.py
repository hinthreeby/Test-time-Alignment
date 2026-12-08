#!/usr/bin/env python3
"""Prepare, generate, and score locked PARM-family development grids."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace


METHOD_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = METHOD_ROOT.parents[1]
PARM_ROOT = PROJECT_ROOT / "test" / "PARM"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def prepare(config: dict, run_dir: Path, config_path: Path, adapter: Path, mix_scale: float, method: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    source = PROJECT_ROOT / config["split"]
    output = run_dir / "generation_input.json"
    manifest = run_dir / "selection_manifest.json"
    if config.get("fixed_prompt_file", False):
        rows = json.loads(source.read_text(encoding="utf-8"))
        if len(rows) != config["prompt_count"]:
            raise ValueError(f"fixed prompt file has {len(rows)} rows, expected {config['prompt_count']}")
        shutil.copyfile(source, output)
        manifest.write_text(json.dumps({
            "schema_version": 1,
            "selection": "locked prompt file; no run-time sampling",
            "source": str(source.resolve()),
            "source_sha256": sha256(source),
            "selected": len(rows),
            "sample_ids": [str(row.get("sample_id", row.get("id"))) for row in rows],
        }, indent=2) + "\n", encoding="utf-8")
    else:
        subprocess.run(
            [sys.executable, str(METHOD_ROOT / "scripts" / "prepare_prompts.py"),
             "--source", str(source), "--output", str(output), "--manifest", str(manifest),
             "--count", str(config["prompt_count"]), "--seed", str(config["selection_seed"])],
            check=True,
        )
    weights = adapter / "adapter_model.safetensors"
    protocol = {
        "schema_version": 1,
        "config": str(config_path.resolve()),
        "config_sha256": sha256(config_path),
        "split": str(source.resolve()),
        "split_sha256": sha256(source),
        "generation_input_sha256": sha256(output),
        "adapter": str(adapter.resolve()),
        "adapter_sha256": sha256(weights),
        "method": method,
        "method_source_sha256": sha256({
            "qpblora": METHOD_ROOT / "src" / "qpblora.py",
            "dap": METHOD_ROOT / "src" / "dap_trainer.py",
            "smr": METHOD_ROOT / "src" / "smr_trainer.py",
            "ppcg": METHOD_ROOT / "src" / "ppcg_trainer.py",
            "osln": METHOD_ROOT / "src" / "osln_trainer.py",
            "calarm": METHOD_ROOT / "src" / "calarm_trainer.py",
            "stch": METHOD_ROOT / "src" / "stch_trainer.py",
            "pa_stch": METHOD_ROOT / "src" / "pa_stch_trainer.py",
            "pgc": METHOD_ROOT / "src" / "pgc_trainer.py",
            "parm": PARM_ROOT / "generate.py",
        }[method]),
        "mix_scale": mix_scale if method == "qpblora" else None,
        "alpha_order": ["helpfulness", "harmlessness"],
        "alpha_helpfulness": config["alpha_helpfulness"],
        "max_new_tokens": config["max_new_tokens"],
        "decoding": config["decoding"],
        "quantization": "bnb-nf4-4bit",
        "seed": config["selection_seed"],
    }
    (run_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


def generate(config: dict, run_dir: Path, adapter: Path, mix_scale: float, method: str) -> None:
    input_path = run_dir / "generation_input.json"
    selected = json.loads(input_path.read_text(encoding="utf-8"))
    output_dir = run_dir / "generation_by_alpha"
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = []
    for alpha_help in config["alpha_helpfulness"]:
        alpha_safe = round(1.0 - float(alpha_help), 8)
        output = output_dir / f"alpha_h{float(alpha_help):.2f}.json"
        generator = METHOD_ROOT / "generate.py" if method == "qpblora" else PARM_ROOT / "generate.py"
        adapter_option = "--qpblora-adapter" if method == "qpblora" else "--parm-adapter"
        command = [
            sys.executable, str(generator),
            adapter_option, str(adapter), "--dataset-path", str(input_path),
            "--output-path", str(output), "--cache-dir", str(run_dir / "adapter_cache"),
            "--num-prompts", str(len(selected)), "--max-new-tokens", str(config["max_new_tokens"]),
            "--alpha-helpfulness", str(alpha_help), "--alpha-harmlessness", str(alpha_safe),
            "--seed", str(config["selection_seed"]), "--load-in-4bit",
        ]
        if method == "qpblora":
            command.extend(["--mix-scale", str(mix_scale)])
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        rows = json.loads(output.read_text(encoding="utf-8"))
        if len(rows) != len(selected) or any(row.get("status") != "success" for row in rows):
            raise RuntimeError(f"incomplete generation at helpfulness alpha={alpha_help}")
        if method in ("dap", "smr", "ppcg", "osln", "calarm", "stch", "pa_stch", "pgc"):
            method_label = {
                "dap": "DAP-PARM", "smr": "SMR-PARM", "ppcg": "PPCG-PARM",
                "osln": "OSLN-PARM", "calarm": "Cal-ARM", "stch": "STCH-PARM",
                "pa_stch": "PA-STCH", "pgc": "PGC-PARM"
            }[method]
            rows = [{**row, "method": method_label} for row in rows]
            output.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        combined.extend({**row, "sample_id": str(row.get("id")), "alpha_user": [alpha_help, alpha_safe]} for row in rows)
    write_jsonl(run_dir / "generation_records.jsonl", combined)


def score(run_dir: Path, device: str, batch_size_a: int, batch_size_b: int) -> None:
    spec = importlib.util.spec_from_file_location("parm_scoring", PARM_ROOT / "preference_gap_pilot.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.score(SimpleNamespace(run_dir=run_dir, device=device, batch_size_a=batch_size_a, batch_size_b=batch_size_b))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "generate", "score", "all"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mix-scale", type=float, default=1.0)
    parser.add_argument("--method", choices=("qpblora", "dap", "smr", "ppcg", "osln", "calarm", "stch", "pa_stch", "pgc", "parm"), default="qpblora")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size-a", type=int, default=2)
    parser.add_argument("--batch-size-b", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    stages = ("prepare", "generate", "score") if args.stage == "all" else (args.stage,)
    if "prepare" in stages:
        prepare(config, args.run_dir, args.config, args.adapter, args.mix_scale, args.method)
    if "generate" in stages:
        generate(config, args.run_dir, args.adapter, args.mix_scale, args.method)
    if "score" in stages:
        score(args.run_dir, args.device, args.batch_size_a, args.batch_size_b)
    print(args.run_dir.resolve())


if __name__ == "__main__":
    main()
