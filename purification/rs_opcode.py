"""
Opcode randomized ablation utilities (Gibert-style RS adapted to mnemonics).

Train: randomly replace non-pad tokens with pad_id (ablation).
Infer: L independent ablations → majority vote / mean softmax.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ablate_opcodes(ids: torch.Tensor, pad_id: int, p: float, generator=None) -> torch.Tensor:
    """
    ids: (B, T) long
    Replace each non-pad token independently with pad_id with probability p.
    """
    if p <= 0:
        return ids
    out = ids.clone()
    non_pad = ids != pad_id
    if generator is None:
        rand = torch.rand(ids.shape, device=ids.device)
    else:
        rand = torch.rand(ids.shape, device=ids.device, generator=generator)
    mask = non_pad & (rand < p)
    out[mask] = pad_id
    return out


@torch.no_grad()
def smoothed_predict(
    classifier,
    ids: torch.Tensor,
    pad_id: int,
    ablation_prob: float,
    n_votes: int,
    return_probs: bool = True,
):
    """
    Majority vote over n_votes ablated copies.
    ids: (1, T) or (B, T) — for B>1, votes are per-row independent.

    Returns:
      pred: (B,) long
      probs: (B, C) mean softmax if return_probs
      vote_frac: (B, C) fraction of votes per class
    """
    classifier.eval()
    B = ids.size(0)
    device = ids.device
    # accumulate softmax
    prob_sum = None
    vote_counts = None

    for _ in range(n_votes):
        x = ablate_opcodes(ids, pad_id, ablation_prob)
        logits = classifier(x)
        probs = F.softmax(logits, dim=-1)
        pred = logits.argmax(dim=-1)
        if prob_sum is None:
            C = probs.size(-1)
            prob_sum = probs.new_zeros(B, C)
            vote_counts = torch.zeros(B, C, device=device)
        prob_sum += probs
        vote_counts.scatter_add_(
            1, pred.unsqueeze(1), torch.ones(B, 1, device=device)
        )

    mean_probs = prob_sum / n_votes
    vote_frac = vote_counts / n_votes
    # decision by majority votes; tie-break by mean prob
    maj = vote_counts.argmax(dim=-1)
    return maj, mean_probs, vote_frac