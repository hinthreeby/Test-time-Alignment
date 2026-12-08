# RECONSTRUCTED SOURCE
# Original file was lost because router_v2/cache was gitignored.
# Reconstructed from imports, documentation, schemas, and historical artifacts.
# Do not treat this file as byte-identical to the historical implementation.

"""Target-independent confidence and disagreement features for Router V2."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch


DERIVED_FEATURE_NAMES = (
    "base_entropy",
    "guide_entropy",
    "base_margin",
    "guide_margin",
    "js_divergence",
    "top1_agreement",
    "topk_overlap",
    "rank_correlation",
    "base_std",
    "guide_std",
    "base_range",
    "guide_range",
    "normalized_position",
)


@dataclass(frozen=True)
class ConfidenceDisagreementFeatures:
    base_entropy: torch.Tensor
    guide_entropy: torch.Tensor
    base_margin: torch.Tensor
    guide_margin: torch.Tensor
    js_divergence: torch.Tensor
    top1_agreement: torch.Tensor
    topk_overlap: torch.Tensor
    rank_correlation: torch.Tensor
    base_std: torch.Tensor
    guide_std: torch.Tensor
    base_range: torch.Tensor
    guide_range: torch.Tensor
    normalized_position: torch.Tensor

    def stacked(self) -> torch.Tensor:
        return torch.stack([getattr(self, item.name) for item in fields(self)], dim=-1)

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


def _validate_inputs(
    base_token_ids: torch.Tensor,
    base_logits: torch.Tensor,
    guide_token_ids: torch.Tensor,
    guide_logits: torch.Tensor,
    position: torch.Tensor,
    max_position: int,
) -> None:
    if base_logits.ndim < 2 or base_logits.shape[-1] <= 0:
        raise ValueError("Top-K logits must have at least two dimensions and non-empty K")
    if base_token_ids.shape != base_logits.shape:
        raise ValueError("base token IDs and logits must have identical shapes")
    if guide_token_ids.shape != guide_logits.shape:
        raise ValueError("guide token IDs and logits must have identical shapes")
    if guide_logits.shape != base_logits.shape:
        raise ValueError("base and guide Top-K tensors must have identical shapes")
    if position.shape != base_logits.shape[:-1]:
        raise ValueError("position must match Top-K leading dimensions")
    if max_position <= 0:
        raise ValueError("max_position must be positive")
    if base_token_ids.dtype != torch.long or guide_token_ids.dtype != torch.long:
        raise TypeError("candidate token IDs must use torch.long")
    if position.dtype != torch.long:
        raise TypeError("position must use torch.long")
    if bool((position < 0).any()) or bool((position > max_position).any()):
        raise ValueError("position must be in [0, max_position]")
    if not bool(torch.isfinite(base_logits).all()) or not bool(torch.isfinite(guide_logits).all()):
        raise ValueError("Top-K logits must be finite")
    for name, token_ids in (("base", base_token_ids), ("guide", guide_token_ids)):
        sorted_ids = token_ids.sort(dim=-1).values
        if sorted_ids.shape[-1] > 1 and bool((sorted_ids[..., 1:] == sorted_ids[..., :-1]).any()):
            raise ValueError(f"{name} candidate IDs must be unique per row")


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1)


def _margin(logits: torch.Tensor) -> torch.Tensor:
    if logits.shape[-1] == 1:
        return torch.zeros_like(logits[..., 0], dtype=torch.float32)
    top = logits.float().topk(2, dim=-1).values
    return top[..., 0] - top[..., 1]


def _union_features(
    base_ids: torch.Tensor,
    base_logits: torch.Tensor,
    guide_ids: torch.Tensor,
    guide_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute row-local JS, top-1 agreement, overlap, and rank correlation."""
    leading = base_logits.shape[:-1]
    k = base_logits.shape[-1]
    flat_bi = base_ids.reshape(-1, k)
    flat_bl = base_logits.float().reshape(-1, k)
    flat_gi = guide_ids.reshape(-1, k)
    flat_gl = guide_logits.float().reshape(-1, k)
    js_values: list[torch.Tensor] = []
    top1_values: list[float] = []
    overlap_values: list[float] = []
    rank_values: list[float] = []
    for bi, bl, gi, gl in zip(flat_bi, flat_bl, flat_gi, flat_gl):
        b_probs = torch.softmax(bl, dim=-1)
        g_probs = torch.softmax(gl, dim=-1)
        b_map = {int(token): b_probs[i] for i, token in enumerate(bi.tolist())}
        g_map = {int(token): g_probs[i] for i, token in enumerate(gi.tolist())}
        union = sorted(set(b_map) | set(g_map))
        zero = torch.zeros((), dtype=torch.float32, device=bl.device)
        p = torch.stack([b_map.get(token, zero) for token in union])
        q = torch.stack([g_map.get(token, zero) for token in union])
        m = 0.5 * (p + q)
        kl_p = torch.where(p > 0, p * (p.log() - m.log()), zero).sum()
        kl_q = torch.where(q > 0, q * (q.log() - m.log()), zero).sum()
        js_values.append((0.5 * (kl_p + kl_q)).clamp_min(0.0))
        top1_values.append(float(int(bi[int(bl.argmax())]) == int(gi[int(gl.argmax())])))
        common = set(b_map) & set(g_map)
        overlap_values.append(len(common) / float(k))
        if len(common) < 2:
            rank_values.append(0.0)
        else:
            b_order = {int(token): rank for rank, token in enumerate(bi[torch.argsort(bl, descending=True)].tolist())}
            g_order = {int(token): rank for rank, token in enumerate(gi[torch.argsort(gl, descending=True)].tolist())}
            tokens = sorted(common)
            x = torch.tensor([b_order[token] for token in tokens], dtype=torch.float64)
            y = torch.tensor([g_order[token] for token in tokens], dtype=torch.float64)
            x = x - x.mean()
            y = y - y.mean()
            denom = x.square().sum().sqrt() * y.square().sum().sqrt()
            rank_values.append(float((x * y).sum() / denom) if float(denom) else 1.0)
    device = base_logits.device
    dtype = torch.float32
    return (
        torch.stack(js_values).reshape(leading).to(device=device, dtype=dtype),
        torch.tensor(top1_values, device=device, dtype=dtype).reshape(leading),
        torch.tensor(overlap_values, device=device, dtype=dtype).reshape(leading),
        torch.tensor(rank_values, device=device, dtype=dtype).reshape(leading),
    )


def compute_confidence_disagreement(
    base_token_ids: torch.Tensor,
    base_logits: torch.Tensor,
    guide_token_ids: torch.Tensor,
    guide_logits: torch.Tensor,
    position: torch.Tensor,
    *,
    max_position: int,
) -> ConfidenceDisagreementFeatures:
    """Derive per-row features without accepting gold or sequence history."""
    _validate_inputs(base_token_ids, base_logits, guide_token_ids, guide_logits, position, max_position)
    base = base_logits.detach().float()
    guide = guide_logits.detach().float()
    js, top1, overlap, rank = _union_features(
        base_token_ids.detach(), base, guide_token_ids.detach(), guide
    )
    return ConfidenceDisagreementFeatures(
        base_entropy=_entropy(base),
        guide_entropy=_entropy(guide),
        base_margin=_margin(base),
        guide_margin=_margin(guide),
        js_divergence=js,
        top1_agreement=top1,
        topk_overlap=overlap,
        rank_correlation=rank,
        base_std=base.std(dim=-1, unbiased=False),
        guide_std=guide.std(dim=-1, unbiased=False),
        base_range=base.max(dim=-1).values - base.min(dim=-1).values,
        guide_range=guide.max(dim=-1).values - guide.min(dim=-1).values,
        normalized_position=position.detach().float() / float(max_position),
    )
