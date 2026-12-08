#!/usr/bin/env python3
"""Resumable QPBLoRA generation using PARM's unchanged decoding path."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path


METHOD_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = METHOD_ROOT.parents[1]
PARM_ROOT = PROJECT_ROOT / "test" / "PARM"
PEFT_SRC = PARM_ROOT / "peft" / "src"

for path in (METHOD_ROOT / "src", PEFT_SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from qpblora import install_qpblora_patch, set_default_mix_scale  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_baseline_module():
    spec = importlib.util.spec_from_file_location("parm_baseline_generate", PARM_ROOT / "generate.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load PARM generation module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_adapter(source: Path, cache_root: Path, alpha_help: float, alpha_harm: float) -> Path:
    config_path = source / "adapter_config.json"
    weights_path = source / "adapter_model.safetensors"
    method_path = source / "qpblora_method.json"
    if not config_path.is_file() or not weights_path.is_file() or not method_path.is_file():
        raise FileNotFoundError(f"Invalid QPBLoRA adapter directory: {source}")
    name = f"h{alpha_help:g}_s{alpha_harm:g}".replace(".", "p")
    target = cache_root / name
    target.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["pref_vec_init"] = [alpha_harm, alpha_help]
    (target / "adapter_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    target_weights = target / "adapter_model.safetensors"
    if not target_weights.is_file() or sha256(target_weights) != sha256(weights_path):
        shutil.copy2(weights_path, target_weights)
    shutil.copy2(method_path, target / "qpblora_method.json")
    return target


def option_value(argv: list[str], option: str) -> str | None:
    for index, value in enumerate(argv):
        if value == option and index + 1 < len(argv):
            return argv[index + 1]
        if value.startswith(option + "="):
            return value.split("=", 1)[1]
    return None


def main() -> None:
    argv = sys.argv[1:]
    mix_scale = float(option_value(argv, "--mix-scale") or 1.0)
    set_default_mix_scale(mix_scale)
    install_qpblora_patch()
    adapter = option_value(argv, "--qpblora-adapter")
    output = option_value(argv, "--output-path")
    if adapter is None:
        adapter = str(METHOD_ROOT / "outputs" / "train" / "final_checkpoint")
    if output is None:
        output = str(METHOD_ROOT / "outputs" / "generation.json")
        argv.extend(["--output-path", output])
    rewritten = []
    skip = False
    for index, value in enumerate(argv):
        if skip:
            skip = False
            continue
        if value == "--qpblora-adapter":
            rewritten.extend(["--parm-adapter", argv[index + 1]])
            skip = True
        elif value.startswith("--qpblora-adapter="):
            rewritten.append("--parm-adapter=" + value.split("=", 1)[1])
        elif value == "--mix-scale":
            skip = True
        elif value.startswith("--mix-scale="):
            continue
        else:
            rewritten.append(value)
    if option_value(rewritten, "--parm-adapter") is None:
        rewritten.extend(["--parm-adapter", adapter])

    baseline = load_baseline_module()
    baseline.prepare_adapter = prepare_adapter
    sys.argv = [str(PARM_ROOT / "generate.py"), *rewritten]
    baseline.main()

    output_path = Path(output)
    if output_path.is_file():
        records = json.loads(output_path.read_text(encoding="utf-8"))
        for record in records:
            record["method"] = "QPBLoRA"
            record["qpblora_adapter"] = record.pop("parm_adapter", adapter)
            record["preference_basis"] = "linear_plus_4alpha0alpha1_interaction"
            record["mix_scale"] = mix_scale
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(output_path)


if __name__ == "__main__":
    main()
