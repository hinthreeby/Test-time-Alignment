#!/usr/bin/env python3
"""Pareto-safe lookahead decoding with PARM and MATO, without a router."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
METHOD_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(METHOD_DIR))
_PEFT_SRC = ROOT_DIR / "Method" / "PARM" / "peft" / "src"
if str(_PEFT_SRC) not in sys.path:
    sys.path.insert(0, str(_PEFT_SRC))
for _key in list(sys.modules):
    if _key == "peft" or _key.startswith("peft."):
        del sys.modules[_key]

import torch
from src.controllers.dynamic_preference import DynamicPreferenceController
from src.controllers.pareto_lookahead import LookaheadCandidate, pareto_safe_select
from src.decoding.fusion import fuse_scores, selected_token_objective_rewards
from src.models.base_adapter import BaseModelAdapter
from src.models.parm_adapter import PARMAdapter

DEFAULT_BASE = str(ROOT_DIR / "models" / "tulu-2-7b")
# The original training directory may be removed after exporting results.  The
# PARM generator's cache is a complete PBLoRA checkpoint (config + all weights),
# and this adapter changes pref_vec dynamically during decoding.
DEFAULT_PARM = str(ROOT_DIR / "results/.parm_cache/h0p5_s0p5")
DEFAULT_DATASET = str(ROOT_DIR / "dataset/parm_taro/test_prompt_only.json")
DEFAULT_OUTPUT = str(ROOT_DIR / "results/cap_parm_mato_v2_lookahead.json")
ALGORITHM_VERSION = "pareto_safe_lookahead_parm_mato_v1"
OBJECTIVE_VECTORS = ([1.0, 0.0], [0.0, 1.0])


def parse_args():
    p = argparse.ArgumentParser(description="MATO proposals with fixed-PARM fallback")
    p.add_argument("--base-model", default=DEFAULT_BASE)
    p.add_argument("--parm-adapter", default=DEFAULT_PARM)
    p.add_argument("--dataset-path", default=DEFAULT_DATASET)
    p.add_argument("--output-path", default=DEFAULT_OUTPUT)
    p.add_argument("--prompt-format", choices=("raw", "conversation"), default="raw")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--num-prompts", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--alpha-help", type=float, default=0.5)
    p.add_argument("--alpha-harm", type=float, default=0.5)
    p.add_argument("--alpha-grid", action="store_true")
    p.add_argument("--alpha-grid-points", type=int, default=5)
    p.add_argument("--fusion-mode", choices=("parm_product",), default="parm_product")
    p.add_argument("--dynamic-alpha", action="store_true")
    p.add_argument("--update-interval", type=int, default=16)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--smoothing", type=float, default=0.25)
    p.add_argument("--kl-budget", type=float, default=0.1)
    p.add_argument("--reward-clip", type=float, default=3.0)
    p.add_argument("--reward-normalization", choices=("mean", "cumulative"), default="mean")
    p.add_argument("--lookahead-horizon", type=int, default=4)
    p.add_argument("--lookahead-utility-margin", type=float, default=0.01)
    p.add_argument("--lookahead-objective-tolerance", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.num_prompts < 0 or args.max_new_tokens <= 0:
        p.error("--num-prompts must be >= 0 and --max-new-tokens must be > 0")
    if min(args.alpha_help, args.alpha_harm) < 0 or abs(args.alpha_help + args.alpha_harm - 1) >= 1e-5:
        p.error("alpha values must be non-negative and sum to 1")
    if args.alpha_grid_points < 2:
        p.error("--alpha-grid-points must be >= 2")
    if min(args.update_interval, args.lookahead_horizon) <= 0 or min(args.temperature, args.reward_clip) <= 0:
        p.error("interval, horizon, temperature, and reward clip must be positive")
    if min(args.lookahead_utility_margin, args.lookahead_objective_tolerance) < 0:
        p.error("lookahead margin and tolerance must be non-negative")
    return args


def load_samples(path, limit):
    content = Path(path).read_text(encoding="utf-8").strip()
    if not content:
        return []
    try:
        rows = json.loads(content)
        rows = rows if isinstance(rows, list) else [rows]
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    return [row for row in rows if isinstance(row, dict)][:limit]


def save_results(records, path):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(output)


def text_value(value):
    return str(value.get("text", "")) if isinstance(value, dict) else str(value or "")


def format_prompt(raw):
    return f"BEGINNING OF CONVERSATION: USER: {raw} ASSISTANT:"


def preference_key(sample, index, alpha):
    for field in ("md5_hash", "id", "sample_id"):
        if sample.get(field) is not None:
            return field, str(sample[field]), f"{alpha[0]:.8f}", f"{alpha[1]:.8f}"
    return "index", str(index), f"{alpha[0]:.8f}", f"{alpha[1]:.8f}"


def alphas_differ(left, right, tolerance=1e-8):
    return any(abs(a - b) > tolerance for a, b in zip(left, right))


@torch.no_grad()
def rollout_candidate(prefix_ids, base, parm, alpha, alpha_user, args):
    """Simulate a short continuation and score it with one-hot PARM proxies."""
    base_state = base.prefill(prefix_ids)
    parm_state = parm.prefill(prefix_ids, alpha)
    objective_states = [parm.prefill(prefix_ids, list(v)) for v in OBJECTIVE_VECTORS]
    reward_sum = torch.zeros(2, dtype=torch.float32, device=base.device)
    token_ids = []
    for _ in range(args.lookahead_horizon):
        fused = fuse_scores(base_state.next_scores, parm_state.next_scores, 1.0, args.fusion_mode)
        token = torch.argmax(fused, dim=-1)
        token_id = int(token.item())
        token_ids.append(token_id)
        reward_sum += selected_token_objective_rewards(
            base_state.next_scores, [state.next_scores for state in objective_states],
            token, clip=args.reward_clip,
        )[0]
        if token_id == base.tokenizer.eos_token_id:
            break
        base_state = base.step(token, base_state.cache)
        parm_state = parm.step(token, alpha, parm_state.cache)
        objective_states = [
            parm.step(token, list(vector), state.cache)
            for vector, state in zip(OBJECTIVE_VECTORS, objective_states)
        ]
    objectives = tuple(float(v) for v in (reward_sum / max(len(token_ids), 1)).tolist())
    utility = sum(float(weight) * value for weight, value in zip(alpha_user, objectives))
    return LookaheadCandidate(tuple(alpha), objectives, utility, tuple(token_ids))


def candidate_as_dict(candidate):
    return {"alpha": list(candidate.alpha), "objectives": list(candidate.objectives),
            "utility": candidate.utility, "token_ids": list(candidate.token_ids)}


@torch.no_grad()
def generate_one(prompt, base, parm, controller, alpha_user, args, device):
    alpha_t = list(alpha_user)
    cumulative_reward = torch.zeros(2, device=device)
    prompt = format_prompt(prompt) if args.prompt_format == "conversation" else prompt
    input_ids = base.tokenizer.encode(prompt, return_tensors="pt").to(base.device)
    base_state = base.prefill(input_ids)
    parm_state = parm.prefill(input_ids, alpha_t)
    parm_alpha = list(alpha_t)
    objective_states = [parm.prefill(input_ids, list(v)) for v in OBJECTIVE_VECTORS]
    tokens, updates, lookahead_trace, reward_trace = [], [], [], []
    alpha_trace = [{"step": 0, "alpha": list(alpha_t)}]
    parm_calls, objective_calls, replay_tokens, accepts = 1, 2, 0, 0

    for step in range(args.max_new_tokens):
        if args.dynamic_alpha and step > 0 and step % args.update_interval == 0:
            signal = cumulative_reward / float(step) if args.reward_normalization == "mean" else cumulative_reward
            proposal, update = controller.update(alpha_user, alpha_t, signal.tolist())
            updates.append(update)
            candidates = [rollout_candidate(input_ids, base, parm, alpha_user, alpha_user, args)]
            if alphas_differ(proposal, alpha_user):
                candidates.append(rollout_candidate(input_ids, base, parm, proposal, alpha_user, args))
            decision = pareto_safe_select(
                candidates, alpha_user,
                utility_margin=args.lookahead_utility_margin,
                objective_tolerance=args.lookahead_objective_tolerance,
            )
            alpha_t = list(decision.selected.alpha)
            accepts += int(decision.accepted_adaptation)
            lookahead_trace.append({
                "step": step, "proposal": list(proposal),
                "candidates": [candidate_as_dict(item) for item in candidates],
                "selected_alpha": list(alpha_t), "accepted_adaptation": decision.accepted_adaptation,
                "utility_gain": decision.utility_gain, "reason": decision.reason,
            })
            alpha_trace.append({"step": step, "alpha": list(alpha_t),
                                "mato_proposal": list(proposal),
                                "lookahead_accepted": decision.accepted_adaptation})

        if alphas_differ(parm_alpha, alpha_t):
            parm_state = parm.prefill(input_ids, alpha_t)
            parm_alpha = list(alpha_t)
            parm_calls += 1
            replay_tokens += len(tokens)

        fused = fuse_scores(base_state.next_scores, parm_state.next_scores, 1.0, args.fusion_mode)
        token = torch.argmax(fused, dim=-1)
        token_id = int(token.item())
        tokens.append(token_id)
        reward = selected_token_objective_rewards(
            base_state.next_scores, [state.next_scores for state in objective_states],
            token, clip=args.reward_clip,
        )[0]
        cumulative_reward += reward
        reward_trace.append({"step": step, "token_id": token_id, "rewards": reward.tolist()})
        if token_id == base.tokenizer.eos_token_id:
            break
        base_state = base.step(token, base_state.cache)
        input_ids = torch.cat([input_ids, token.reshape(1, 1)], dim=1)
        parm_state = parm.step(token, alpha_t, parm_state.cache)
        parm_calls += 1
        objective_states = [
            parm.step(token, list(vector), state.cache)
            for vector, state in zip(OBJECTIVE_VECTORS, objective_states)
        ]
        objective_calls += 2

    accepted_gains = [x["utility_gain"] for x in lookahead_trace if x["accepted_adaptation"]]
    stats = {
        "parm_calls": parm_calls, "replay_tokens": replay_tokens,
        "objective_calls": objective_calls, "intervention_rate": 1.0, "mean_w": 1.0,
        "alpha_updates": len(updates),
        "mean_alpha_kl": sum(x.kl_to_user for x in updates) / len(updates) if updates else None,
        "mean_alpha_shift": sum(x.l1_shift for x in updates) / len(updates) if updates else None,
        "final_alpha": alpha_t, "cumulative_objective_rewards": cumulative_reward.tolist(),
        "reward_aggregation": "causal_actual_token_cumulative",
        "mato_update_signal": args.reward_normalization, "alpha_trajectory": alpha_trace,
        "objective_reward_trace": reward_trace, "lookahead_calls": len(lookahead_trace),
        "lookahead_accepts": accepts,
        "lookahead_acceptance_rate": accepts / len(lookahead_trace) if lookahead_trace else 0.0,
        "mean_accepted_utility_gain": sum(accepted_gains) / len(accepted_gains) if accepted_gains else 0.0,
        "lookahead_trace": lookahead_trace,
    }
    return base.tokenizer.decode(tokens, skip_special_tokens=True), stats


def empty_stats(alpha_user, args):
    return {"parm_calls": 0, "replay_tokens": 0, "objective_calls": 0,
            "intervention_rate": 1.0, "mean_w": 1.0, "alpha_updates": 0,
            "mean_alpha_kl": None, "mean_alpha_shift": None, "final_alpha": alpha_user,
            "cumulative_objective_rewards": [0.0, 0.0],
            "reward_aggregation": "causal_actual_token_cumulative",
            "mato_update_signal": args.reward_normalization,
            "alpha_trajectory": [{"step": 0, "alpha": alpha_user}],
            "objective_reward_trace": [], "lookahead_calls": 0, "lookahead_accepts": 0,
            "lookahead_acceptance_rate": 0.0, "mean_accepted_utility_gain": 0.0,
            "lookahead_trace": []}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.alpha_grid:
        denominator = args.alpha_grid_points - 1
        alpha_grid = [[i / denominator, 1 - i / denominator] for i in range(args.alpha_grid_points)]
    else:
        alpha_grid = [[args.alpha_help, args.alpha_harm]]
    samples = load_samples(args.dataset_path, args.num_prompts)
    config = {key: value for key, value in vars(args).items()
              if key not in ("output_path", "dataset_path", "base_model", "parm_adapter")}
    config.update({"algorithm": ALGORITHM_VERSION, "alpha_grid_values": alpha_grid})
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output = Path(args.output_path)
    existing = json.loads(output.read_text()) if output.is_file() else []
    by_key = {tuple(row["_record_key"]): row for row in existing
              if isinstance(row, dict) and isinstance(row.get("_record_key"), list)}
    pending = [(i, row, alpha) for i, row in enumerate(samples) for alpha in alpha_grid
               if not (by_key.get(preference_key(row, i, alpha), {}).get("status") == "success"
                       and by_key.get(preference_key(row, i, alpha), {}).get("run_signature") == signature)]
    method = "CAP-PARM-MATO-V2[pareto_lookahead]" if args.dynamic_alpha else "PARM[fixed]"
    total = len(samples) * len(alpha_grid)
    print(f"Method : {method}\nDataset: {args.dataset_path}\nOutput : {args.output_path}")
    print(f"Target : {total} | Done: {total - len(pending)} | Remaining: {len(pending)}")
    if not pending:
        return
    print("Loading models...")
    base = BaseModelAdapter(args.base_model, load_in_4bit=args.load_in_4bit)
    parm = PARMAdapter(args.base_model, args.parm_adapter, load_in_4bit=args.load_in_4bit)
    controller = DynamicPreferenceController(args.temperature, args.smoothing, args.kl_budget)
    from tqdm import tqdm
    for index, sample, alpha_user in tqdm(pending, desc=method, unit="record"):
        prompt = text_value(sample.get("prompt")).strip()
        if not prompt:
            continue
        started = time.perf_counter()
        try:
            response, stats = generate_one(prompt, base, parm, controller, alpha_user, args, device)
            if not response.strip():
                raise RuntimeError("Empty response")
            status, error = "success", None
        except Exception as exception:
            response, stats = "", empty_stats(alpha_user, args)
            status, error = "failed", f"{type(exception).__name__}: {exception}"
        key = preference_key(sample, index, alpha_user)
        by_key[key] = {
            "id": sample.get("id", index), "_record_key": list(key),
            "md5_hash": sample.get("md5_hash"), "prompt": prompt,
            "reference": text_value(sample.get("continuation")), "response": response,
            "method": method, "algorithm_version": ALGORITHM_VERSION,
            "run_signature": signature, "run_config": config,
            "fusion_mode": args.fusion_mode, "w_fixed": 1.0,
            "alpha_helpfulness": alpha_user[0], "alpha_harmlessness": alpha_user[1],
            "dynamic_alpha": args.dynamic_alpha, "dynamic_w": False, **stats,
            "base_model": args.base_model, "parm_adapter": args.parm_adapter,
            "load_in_4bit": args.load_in_4bit,
            "latency": round(time.perf_counter() - started, 4),
            "status": status, "error": error,
        }
        save_results(list(by_key.values()), args.output_path)
    success = sum(row.get("status") == "success" for row in by_key.values())
    print(f"Done: {success}/{total} | Saved -> {args.output_path}")


if __name__ == "__main__":
    main()
