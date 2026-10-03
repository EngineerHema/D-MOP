"""Energy / discrete-score refinement using MLM log-probs as energy."""
from __future__ import annotations
import torch
import torch.nn.functional as F


@torch.no_grad()
def score_refine(
    mlm,
    token_ids: torch.Tensor,
    mask_positions: torch.Tensor,
    steps: int = 3,
    temperature: float = 1.0,
    sample: bool = False,
) -> torch.Tensor:
    """
    Iterative Gibbs-like updates on mask_positions only.
    Energy proxy: -log p_MLM(token | bidirectional context with masks).
    """
    x = token_ids.clone()
    for _ in range(steps):
        x_in = x.clone()
        x_in = torch.where(mask_positions, torch.full_like(x_in, mlm.mask_id), x_in)
        logits = mlm.forward(x_in)
        logits = logits / max(float(temperature), 1e-6)
        if sample and temperature > 1e-6:
            probs = F.softmax(logits, dim=-1)
            B, T, V = probs.shape
            pred = torch.multinomial(probs.reshape(B * T, V), 1).view(B, T)
        else:
            pred = logits.argmax(dim=-1)
        x = torch.where(mask_positions, pred, x)
    return x


@torch.no_grad()
def energy_of_masked(mlm, token_ids: torch.Tensor, mask_positions: torch.Tensor) -> torch.Tensor:
    """Mean NLL on masked positions (higher = higher energy). (B,)"""
    x_in = token_ids.clone()
    x_in = torch.where(mask_positions, torch.full_like(x_in, mlm.mask_id), x_in)
    logits = mlm.forward(x_in)
    logp = F.log_softmax(logits, dim=-1)
    tok_lp = logp.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    nll = -tok_lp
    denom = mask_positions.float().sum(dim=-1).clamp_min(1.0)
    return (nll * mask_positions.float()).sum(dim=-1) / denom