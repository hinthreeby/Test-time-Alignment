import torch
import torch.nn.functional as F
from typing import Sequence, Union

def fuse_scores(
    base_scores: torch.Tensor,
    parm_scores: torch.Tensor,
    weight: Union[float, torch.Tensor],
    mode: str = "convex"
) -> torch.Tensor:
    """
    Fuse base model scores and PARM scores.
    
    Args:
        base_scores: Tensor of shape (batch_size, vocab_size) representing base model logits/scores.
        parm_scores: Tensor of shape (batch_size, vocab_size) representing PARM logits/scores.
        weight: Scalar or Tensor of shape (batch_size, 1) representing the intervention weight w_t.
        mode: The fusion mode. 'convex' or 'parm_product'.
            - convex: (1 - weight) * base_scores + weight * parm_scores
            - parm_product: base_log_probs + weight * parm_log_probs (log space of pi_base * pi_parm^w)
            
    Returns:
        Fused scores of shape (batch_size, vocab_size).
    """
    if base_scores.shape != parm_scores.shape:
        raise ValueError(f"Shape mismatch: base_scores {base_scores.shape} != parm_scores {parm_scores.shape}")
        
    if isinstance(weight, torch.Tensor):
        if not torch.isfinite(weight).all() or (weight < 0).any() or (weight > 1).any():
            raise ValueError("weight tensor must be finite and in [0, 1]")
        if weight.dim() == 1:
            weight = weight.unsqueeze(-1)
        if weight.shape[0] != base_scores.shape[0] and weight.shape[0] != 1:
            raise ValueError(f"Batch size mismatch for weight: {weight.shape} vs {base_scores.shape}")

    elif not 0.0 <= float(weight) <= 1.0:
        raise ValueError("weight must be in [0, 1]")

    if mode == "convex":
        # Direct interpolation of scores (logits or probabilities depending on calibration step before this)
        return (1.0 - weight) * base_scores + weight * parm_scores
        
    elif mode == "parm_product":
        # parm_product: base_log_probs + weight * parm_log_probs
        # Convert logits to log probabilities first
        base_log_probs = F.log_softmax(base_scores, dim=-1)
        parm_log_probs = F.log_softmax(parm_scores, dim=-1)
        return base_log_probs + weight * parm_log_probs
        
    else:
        raise ValueError(f"Unknown fusion mode: {mode}")


def selected_token_objective_rewards(
    base_scores: torch.Tensor,
    objective_scores: Sequence[torch.Tensor],
    token_id: torch.Tensor,
    clip: float | None = None,
) -> torch.Tensor:
    """Score the token that was actually selected under every objective.

    The returned tensor has shape ``(batch, K)`` and implements the MATO-style
    token reward ``log p_k(y_t | prefix) - log p_base(y_t | prefix)``.  Calling
    this function *after* token selection is important: scoring the base
    model's counterfactual greedy token produces rewards for a different
    trajectory whenever guided decoding changes the next token.
    """
    if not objective_scores:
        raise ValueError("objective_scores must contain at least one objective")
    if token_id.dim() == 1:
        token_id = token_id.unsqueeze(-1)
    if token_id.dim() != 2 or token_id.shape[1] != 1:
        raise ValueError("token_id must have shape (batch,) or (batch, 1)")
    if token_id.shape[0] != base_scores.shape[0]:
        raise ValueError("token_id and scores must have the same batch size")

    base_lp = F.log_softmax(base_scores.float(), dim=-1).gather(-1, token_id).squeeze(-1)
    rewards = []
    for scores in objective_scores:
        if scores.shape != base_scores.shape:
            raise ValueError("all objective scores must match base_scores")
        objective_lp = F.log_softmax(scores.float(), dim=-1).gather(-1, token_id).squeeze(-1)
        rewards.append(objective_lp - base_lp)
    result = torch.stack(rewards, dim=-1)
    if clip is not None:
        if clip <= 0:
            raise ValueError("clip must be positive")
        result = result.clamp(min=-clip, max=clip)
    return result
