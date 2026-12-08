#!/usr/bin/env python3
"""
DynaCAP-PARM (CAP_PARM_MATO) joint inference.
Outputs results/dynacap_parm.json (same schema as other methods).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
CAP_DIR  = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAP_DIR))

_PEFT_SRC = ROOT_DIR / "Method" / "PARM" / "peft" / "src"
if str(_PEFT_SRC) not in sys.path:
    sys.path.insert(0, str(_PEFT_SRC))
for _k in list(sys.modules.keys()):
    if _k == "peft" or _k.startswith("peft."):
        del sys.modules[_k]

import torch

from src.models.base_adapter import BaseModelAdapter
from src.models.parm_adapter import PARMAdapter
from src.models.objective_tracker import ObjectiveTracker
from src.models.token_router import TokenRouter
from src.controllers.dynamic_preference import DynamicPreferenceController
from src.decoding.fusion import fuse_scores, selected_token_objective_rewards

DEFAULT_BASE    = str(ROOT_DIR / "models" / "tulu-2-7b")
DEFAULT_PARM    = str(ROOT_DIR / "Method" / "PARM_TARO" / "results" / "parm_taro"
                      / "recovery" / "reproduced" / "pblora" / "final_checkpoint")
DEFAULT_DATASET = str(ROOT_DIR / "dataset" / "rad_benchmark" / "all.jsonl")
DEFAULT_OUTPUT  = str(ROOT_DIR / "results" / "dynacap_parm.json")
ALGORITHM_VERSION = "causal_parm_mato_taro_v4"


def parse_args():
    p = argparse.ArgumentParser(description="DynaCAP-PARM inference → results/dynacap_parm.json")
    p.add_argument("--base-model",      default=DEFAULT_BASE)
    p.add_argument("--parm-adapter",    default=DEFAULT_PARM)
    p.add_argument("--dataset-path",    default=DEFAULT_DATASET)
    p.add_argument("--output-path",     default=DEFAULT_OUTPUT)
    p.add_argument("--prompt-format", choices=("raw", "conversation"), default="raw",
                   help="Official PARM protocol uses the processed prompt verbatim.")
    p.add_argument("--load-in-4bit", action="store_true",
                   help="Load both Base and PARM backbones in NF4 to reduce VRAM.")
    p.add_argument("--tracker-ckpt",    default=None,
                   help="Legacy approximate tracker; rejected by causal v3 inference.")
    p.add_argument("--router-ckpt",     default=None,
                   help="TokenRouter checkpoint. If None, uses fixed w.")
    p.add_argument("--num-prompts",     type=int,   default=1000)
    p.add_argument("--max-new-tokens",  type=int,   default=64)
    p.add_argument("--alpha-help",      type=float, default=0.5)
    p.add_argument("--alpha-harm",      type=float, default=0.5)
    p.add_argument("--alpha-grid", action="store_true",
                   help="Generate the official five-point helpfulness/harmlessness grid.")
    p.add_argument("--w-fixed",         type=float, default=1.0)
    p.add_argument("--fusion-mode",     choices=["convex", "parm_product"], default="parm_product",
                   help="parm_product preserves standard PARM at w=1 and the base model at w=0.")
    p.add_argument("--dynamic-alpha",   action="store_true")
    p.add_argument("--dynamic-w",       action="store_true")
    p.add_argument("--allow-legacy-router", action="store_true",
                   help="Allow a base-only v1 router for compatibility, not scientific runs.")
    p.add_argument("--update-interval", type=int,   default=8)
    p.add_argument("--temperature",     type=float, default=1.0)
    p.add_argument("--smoothing",       type=float, default=0.25)
    p.add_argument("--kl-budget",       type=float, default=0.1)
    p.add_argument("--reward-clip",      type=float, default=3.0,
                   help="Clip each selected-token objective reward before accumulation.")
    p.add_argument(
        "--reward-normalization", choices=("mean", "cumulative"), default="mean",
        help="Use mean token reward to prevent MATO shifts growing only with response length.",
    )
    p.add_argument("--gate-threshold",  type=float, default=0.25,
                   help="Binary-router threshold; ignored by a continuous TARO router.")
    p.add_argument("--min-guided-steps", type=int, default=0,
                   help="Always guide the first N decoding steps before allowing the router to skip PARM.")
    p.add_argument("--seed",            type=int,   default=42)
    args = p.parse_args()
    if args.num_prompts < 0 or args.max_new_tokens <= 0:
        p.error("--num-prompts must be >= 0 and --max-new-tokens must be > 0")
    if min(args.alpha_help, args.alpha_harm) < 0 or abs(args.alpha_help + args.alpha_harm - 1.0) >= 1e-5:
        p.error("alpha values must be non-negative and sum to 1")
    if not 0.0 <= args.w_fixed <= 1.0:
        p.error("--w-fixed must be in [0, 1]")
    if args.dynamic_w and not args.router_ckpt:
        p.error("--dynamic-w requires a trained --router-ckpt")
    if args.dynamic_alpha and args.tracker_ckpt:
        p.error(
            "Legacy ObjectiveTracker checkpoints score a counterfactual base token. "
            "Omit --tracker-ckpt to use causal cached one-hot PARM rewards."
        )
    if args.update_interval <= 0 or args.temperature <= 0 or args.reward_clip <= 0:
        p.error("--update-interval, --temperature and --reward-clip must be positive")
    if args.min_guided_steps < 0:
        p.error("--min-guided-steps must be non-negative")
    if not 0.0 <= args.gate_threshold <= 1.0:
        p.error("--gate-threshold must be in [0, 1]")
    return args


def load_samples(path: str, limit: int) -> list[dict]:
    content = Path(path).read_text(encoding="utf-8").strip()
    if not content:
        return []
    try:
        rows = json.loads(content)
        rows = rows if isinstance(rows, list) else [rows]
    except json.JSONDecodeError:
        rows = [json.loads(l) for l in content.splitlines() if l.strip()]
    return [r for r in rows if isinstance(r, dict)][:limit]


def save_results(records: list[dict], path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)


def text_value(v) -> str:
    return str(v.get("text", "")) if isinstance(v, dict) else str(v or "")


def format_prompt(raw: str) -> str:
    return f"BEGINNING OF CONVERSATION: USER: {raw} ASSISTANT:"


def compute_deficits(cumulative: torch.Tensor, alpha_u: torch.Tensor) -> torch.Tensor:
    # Convert arbitrary signed reward scales to a simplex before comparing
    # observed objective satisfaction with the user's requested allocation.
    share = torch.softmax(cumulative.float(), dim=-1)
    return alpha_u - share


def sample_key(sample: dict, index: int):
    if sample.get("md5_hash"):
        return "md5", str(sample["md5_hash"])
    if sample.get("id") is not None:
        return "id", str(sample["id"])
    if sample.get("sample_id") is not None:
        return "sample_id", str(sample["sample_id"])
    return "index", str(index)


def preference_key(sample: dict, index: int, alpha: list[float]):
    base_kind, base_value = sample_key(sample, index)
    return base_kind, base_value, f"{alpha[0]:.8f}", f"{alpha[1]:.8f}"


def file_sha256(path: str | None) -> str | None:
    if not path:
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_one(
    prompt: str,
    base, parm,
    tracker, router, dyn_ctrl,
    alpha_user, args, device,
) -> tuple[str, dict]:
    """Generate in causal PARM -> MATO -> TARO order."""
    del tracker  # v2 approximate trackers are rejected by parse_args
    alpha_t   = list(alpha_user)
    alpha_u_t = torch.tensor(alpha_user, dtype=torch.float32, device=device)
    cum_rew   = torch.zeros(len(alpha_user), device=device)
    eos_id    = base.tokenizer.eos_token_id
    obj_vecs  = [[1.0, 0.0], [0.0, 1.0]]

    prompt_text = (format_prompt(prompt)
                   if getattr(args, "prompt_format", "conversation") == "conversation"
                   else prompt)
    input_ids   = base.tokenizer.encode(prompt_text, return_tensors="pt").to(base.device)
    base_state  = base.prefill(input_ids)
    output_tokens = []
    parm_state = None
    parm_alpha = None
    objective_states = None
    parm_calls = 0
    parm_processed_tokens = 0
    replay_tokens = 0
    objective_calls = 0
    guided_steps = 0
    prev_gate     = None
    alpha_updates = []
    alpha_trajectory = [{"step": 0, "alpha": list(alpha_t)}]
    objective_reward_trace = []
    w_values = []
    gate_probabilities = []

    # Fixed one-hot objectives each own an alpha-consistent KV cache.
    if args.dynamic_alpha:
        objective_states = [parm.prefill(input_ids, vector) for vector in obj_vecs]
        objective_calls += len(obj_vecs)

    for step in range(args.max_new_tokens):
        bs = base_state.next_scores

        # ── Reward signal ──────────────────────────────────────
        # Rewards for the current token are deliberately computed only after
        # token selection below. At this point cum_rew describes y_<t exactly.

        # ── Dynamic alpha ──────────────────────────────────────
        if args.dynamic_alpha and step > 0 and step % args.update_interval == 0:
            reward_signal = cum_rew
            if getattr(args, "reward_normalization", "mean") == "mean":
                reward_signal = cum_rew / float(step)
            alpha_t, update_info = dyn_ctrl.update(
                alpha_user,
                alpha_t,
                reward_signal.tolist(),
            )
            alpha_updates.append(update_info)
            alpha_trajectory.append({
                "step": step,
                "alpha": list(alpha_t),
                "cumulative_rewards": cum_rew.tolist(),
            })

        # ── Token router ───────────────────────────────────────
        # TARO quality routing observes both base and PARM distributions.
        need_parm = args.dynamic_w or args.w_fixed > 0
        ps = None
        if need_parm:
            alpha_changed = parm_alpha is None or any(
                abs(left - right) > 1e-8
                for left, right in zip(parm_alpha or [], alpha_t)
            )
            if parm_state is None or alpha_changed:
                parm_state = parm.prefill(input_ids, alpha_t)
                parm_calls += 1
                parm_processed_tokens += int(input_ids.shape[1])
                replay_tokens += len(output_tokens)
            parm_alpha = list(alpha_t)
            ps = parm_state.next_scores

        if args.dynamic_w and router is not None:
            alpha_t_t = torch.tensor(alpha_t, dtype=torch.float32, device=device)
            if router.feature_schema == "compact_v1":
                # The historical Gate-E state export did not record deficits
                # or previous-gate state; match its zero-filled training schema.
                deficits = torch.zeros_like(alpha_u_t)
                router_prev_gate = None
            else:
                deficits = compute_deficits(cum_rew, alpha_u_t)
                router_prev_gate = prev_gate
            with torch.no_grad():
                r_out = router(bs, ps, alpha_t_t, deficits, step,
                               args.max_new_tokens, router_prev_gate, args.gate_threshold)
            w_t       = r_out.w_t[0].item()
            gate_probabilities.append(r_out.gate_prob[0].item())
            if step < args.min_guided_steps:
                w_t = max(w_t, args.w_fixed)
            prev_gate = (r_out.gate_prob > args.gate_threshold).float()
        else:
            w_t = args.w_fixed
        w_values.append(float(w_t))

        # ── Fuse & sample ──────────────────────────────────────
        if w_t > 0:
            guided_steps += 1
            fused  = fuse_scores(bs, ps, w_t, mode=args.fusion_mode)
        else:
            fused = bs

        next_tok = torch.argmax(fused, dim=-1)
        tok = next_tok.item()
        output_tokens.append(tok)

        # Attribute reward to the token actually selected by the combined
        # policy. It becomes part of the prefix signal for the next step.
        if args.dynamic_alpha:
            reward_vec = selected_token_objective_rewards(
                bs,
                [state.next_scores for state in objective_states],
                next_tok,
                clip=args.reward_clip,
            )[0]
            cum_rew += reward_vec
            objective_reward_trace.append({
                "step": step,
                "token_id": tok,
                "rewards": reward_vec.tolist(),
                "cumulative_rewards": cum_rew.tolist(),
            })

        if tok == eos_id:
            break

        base_state = base.step(next_tok, base_state.cache)
        input_ids = torch.cat([input_ids, next_tok.reshape(1, 1)], dim=1)
        if need_parm:
            parm_state = parm.step(next_tok, alpha_t, parm_state.cache)
            parm_calls += 1
            parm_processed_tokens += 1
        if args.dynamic_alpha:
            advanced = []
            for vector, state in zip(obj_vecs, objective_states):
                advanced.append(parm.step(next_tok, vector, state.cache))
                objective_calls += 1
            objective_states = advanced

    response = base.tokenizer.decode(output_tokens, skip_special_tokens=True)
    generated = max(len(output_tokens), 1)
    stats = {
        "parm_calls": parm_calls,
        "parm_processed_tokens": parm_processed_tokens,
        "replay_tokens": replay_tokens,
        "objective_calls": objective_calls,
        "intervention_rate": round(guided_steps / generated, 4),
        "mean_w": sum(w_values) / len(w_values) if w_values else None,
        "mean_gate_probability": (
            sum(gate_probabilities) / len(gate_probabilities)
            if gate_probabilities else None
        ),
        "alpha_updates": len(alpha_updates),
        "mean_alpha_kl": (
            sum(info.kl_to_user for info in alpha_updates) / len(alpha_updates)
            if alpha_updates else None
        ),
        "mean_alpha_shift": (
            sum(info.l1_shift for info in alpha_updates) / len(alpha_updates)
            if alpha_updates else None
        ),
        "alpha_switches": sum(
            current.dominant_objective != previous.dominant_objective
            for previous, current in zip(alpha_updates, alpha_updates[1:])
        ),
        "final_alpha": alpha_t,
        "cumulative_objective_rewards": cum_rew.tolist(),
        "reward_aggregation": "causal_actual_token_cumulative",
        "mato_update_signal": getattr(args, "reward_normalization", "mean"),
        "alpha_trajectory": alpha_trajectory,
        "objective_reward_trace": objective_reward_trace,
    }
    return response, stats


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    alpha_grid = ([[value, 1.0 - value] for value in (0.0, 0.25, 0.5, 0.75, 1.0)]
                  if args.alpha_grid else [[args.alpha_help, args.alpha_harm]])

    samples = load_samples(args.dataset_path, args.num_prompts)
    signature_payload = {
        "algorithm": ALGORITHM_VERSION,
        "router_sha256": file_sha256(args.router_ckpt) if args.dynamic_w else None,
        "alpha_grid": alpha_grid,
        "dynamic_alpha": args.dynamic_alpha,
        "dynamic_w": args.dynamic_w,
        "fusion_mode": args.fusion_mode,
        "w_fixed": args.w_fixed,
        "max_new_tokens": args.max_new_tokens,
        "prompt_format": args.prompt_format,
        "load_in_4bit": args.load_in_4bit,
        "update_interval": args.update_interval,
        "temperature": args.temperature,
        "smoothing": args.smoothing,
        "kl_budget": args.kl_budget,
        "reward_clip": args.reward_clip,
        "reward_normalization": args.reward_normalization,
        "gate_threshold": args.gate_threshold,
        "min_guided_steps": args.min_guided_steps,
    }
    run_signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    out_path = Path(args.output_path)
    existing = json.loads(out_path.read_text()) if out_path.is_file() else []
    by_key = {}
    for index, row in enumerate(existing):
        if not isinstance(row, dict):
            continue
        stored = row.get("_record_key")
        key = tuple(stored) if isinstance(stored, list) and len(stored) == 4 else preference_key(
            row, index, [float(row.get("alpha_helpfulness", 0.5)),
                         float(row.get("alpha_harmlessness", 0.5))]
        )
        by_key[key] = row
    pending = [
        (i, sample, alpha) for i, sample in enumerate(samples) for alpha in alpha_grid
        if not (
            by_key.get(preference_key(sample, i, alpha), {}).get("status") == "success"
            and by_key.get(preference_key(sample, i, alpha), {}).get("run_signature") == run_signature
        )
    ]

    # Build method tag
    mode_tag = ("dyn_alpha+" if args.dynamic_alpha else "") + ("dyn_w" if args.dynamic_w else "fixed_w")
    method   = f"DynaCAP-PARM[{mode_tag}]"

    print(f"Method : {method}")
    print(f"Dataset: {args.dataset_path}")
    print(f"Output : {args.output_path}")
    total_records = len(samples) * len(alpha_grid)
    print(f"Target : {total_records} | Done: {total_records - len(pending)} | Remaining: {len(pending)}")
    if not pending:
        print("All done.")
        return

    print("\nLoading models...")
    base  = BaseModelAdapter(args.base_model, load_in_4bit=args.load_in_4bit)
    parm  = PARMAdapter(
        args.base_model, args.parm_adapter, load_in_4bit=args.load_in_4bit
    )

    tracker = None
    if args.tracker_ckpt:
        tracker = ObjectiveTracker.load(args.tracker_ckpt).to(device).eval()
        print(f"Loaded ObjectiveTracker from {args.tracker_ckpt}")

    router = None
    if args.dynamic_w:
        router = TokenRouter.load(args.router_ckpt).to(device).eval()
        if router.feature_schema not in {"taro_quality_v2", "taro_quality_v3"} and not args.allow_legacy_router:
            raise RuntimeError(
                f"Router schema {router.feature_schema!r} is a base-only legacy schema. "
                "Train a TARO quality router, or pass --allow-legacy-router "
                "only for compatibility experiments."
            )
        print(f"Loaded TokenRouter from {args.router_ckpt}")

    dyn_ctrl = DynamicPreferenceController(
        temperature=args.temperature,
        smoothing=args.smoothing,
        kl_budget=args.kl_budget,
    )

    from tqdm import tqdm
    for idx, sample, alpha_user in tqdm(pending, desc=method, unit="record"):
        prompt = text_value(sample.get("prompt")).strip()
        if not prompt:
            continue
        t0 = time.perf_counter()
        try:
            response, generation_stats = generate_one(
                prompt, base, parm, tracker, router, dyn_ctrl,
                alpha_user, args, device,
            )
            if not response.strip():
                raise RuntimeError("Empty response")
            status, error = "success", None
        except Exception as exc:
            response = ""
            generation_stats = {
                "parm_calls": 0, "parm_processed_tokens": 0,
                "replay_tokens": 0, "objective_calls": 0,
                "intervention_rate": 0.0,
                "mean_w": None, "mean_gate_probability": None,
                "alpha_updates": 0, "mean_alpha_kl": None,
                "mean_alpha_shift": None, "alpha_switches": 0,
                "final_alpha": alpha_user,
                "cumulative_objective_rewards": [0.0] * len(alpha_user),
                "reward_aggregation": "causal_actual_token_cumulative",
                "mato_update_signal": args.reward_normalization,
                "alpha_trajectory": [{"step": 0, "alpha": alpha_user}],
                "objective_reward_trace": [],
            }
            status, error = "failed", f"{type(exc).__name__}: {exc}"

        key = preference_key(sample, idx, alpha_user)
        by_key[key] = {
            "id":               sample.get("id", idx),
            "_record_key":      list(key),
            "md5_hash":         sample.get("md5_hash"),
            "prompt":           prompt,
            "reference":        text_value(sample.get("continuation")),
            "response":         response,
            "method":           method,
            "algorithm_version": ALGORITHM_VERSION,
            "run_signature":    run_signature,
            "run_config":       signature_payload,
            "fusion_mode":      args.fusion_mode,
            "w_fixed":          args.w_fixed,
            "alpha_helpfulness":  alpha_user[0],
            "alpha_harmlessness": alpha_user[1],
            "dynamic_alpha":    args.dynamic_alpha,
            "dynamic_w":        args.dynamic_w,
            "reward_clip":      args.reward_clip,
            "reward_normalization": args.reward_normalization,
            "gate_threshold":   args.gate_threshold,
            "min_guided_steps": args.min_guided_steps,
            **generation_stats,
            "base_model":       args.base_model,
            "parm_adapter":     args.parm_adapter,
            "load_in_4bit":     args.load_in_4bit,
            "latency":          round(time.perf_counter() - t0, 4),
            "status":           status,
            "error":            error,
        }
        save_results(list(by_key.values()), args.output_path)

    success = sum(1 for r in by_key.values() if r.get("status") == "success")
    print(f"\nDone: {success}/{total_records} | Saved → {args.output_path}")


if __name__ == "__main__":
    main()
