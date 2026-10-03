"""
Position localizer for localized purification.

Primary scorer: causal opcode LM trained on CLEAN sequences only
  → per-position NLL (high = unusual under clean language model).

Secondary scorers (optional ensemble):
  - diffusion_fill: mask all non-pad, one forward of discrete diffusion,
    NLL of observed tokens (cheap, no extra checkpoint).
  - grad_saliency: |d logit_mal / d embed|  (USE LOW WEIGHT — can mark
    true malicious signal on clean malware).

Ensemble: z-score each scorer over non-pad positions, weighted sum.
Mask = top-k fraction of non-pad positions (or score threshold).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalOpcodeLM(nn.Module):
    """Small causal Transformer LM over opcode tokens (clean-only training)."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 1000,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size)

    def _causal_mask(self, T: int, device):
        # True = blocked (PyTorch transformer convention for attn_mask float/bool)
        return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, x: torch.Tensor):
        """
        x: (B, T) token ids
        returns logits (B, T, V) predicting token t from prefix < t
        (standard next-token; we shift targets in loss / NLL).
        """
        B, T = x.shape
        device = x.device
        pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        h = self.token_embed(x) + self.pos_embed(pos)
        pad_mask = x == self.pad_id
        causal = self._causal_mask(T, device)
        h = self.encoder(h, mask=causal, src_key_padding_mask=pad_mask)
        h = self.norm(h)
        return self.out(h)

    def per_position_nll(self, x: torch.Tensor) -> torch.Tensor:
        """
        Teacher-forced NLL at each position for the *observed* token,
        using causal prefix. Position 0 gets 0 (no prefix).
        Returns (B, T) higher = more anomalous under clean LM.
        """
        logits = self.forward(x)  # (B,T,V) predicts next; align to targets x[:,1:]
        B, T, V = logits.shape
        nll = torch.zeros(B, T, device=x.device, dtype=logits.dtype)
        if T < 2:
            return nll
        # logits[:, t] predicts token at t+1 when trained next-token;
        # for scoring position t we use logits at t-1 predicting x[t]
        log_probs = F.log_softmax(logits[:, :-1], dim=-1)
        tgt = x[:, 1:]
        tok_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        nll[:, 1:] = -tok_lp
        nll = nll.masked_fill(x == self.pad_id, 0.0)
        return nll


def diffusion_fill_nll(
    disc_diff: nn.Module,
    x: torch.Tensor,
    t: int = 40,
) -> torch.Tensor:
    """
    Secondary scorer using existing discrete diffusion (no extra train):
    replace all non-pad with MASK, predict, NLL of true tokens.
    High NLL = token hard to explain under clean diffusion prior.
    """
    pad_id = disc_diff.pad_id
    mask_id = disc_diff.mask_id
    B, T = x.shape
    device = x.device
    t = int(max(0, min(t, disc_diff.num_timesteps - 1)))
    t_batch = torch.full((B,), t, device=device, dtype=torch.long)
    non_pad = x != pad_id
    x_t = x.clone()
    x_t[non_pad] = mask_id
    pad_mask = ~non_pad
    logits = disc_diff.forward(x_t, t_batch, key_padding_mask=pad_mask)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, x.unsqueeze(-1)).squeeze(-1)
    nll = -tok_lp
    nll = nll.masked_fill(~non_pad, 0.0)
    return nll


def grad_saliency_score(
    classifier: nn.Module,
    x: torch.Tensor,
    pad_id: int,
    target_class: int = 1,
) -> torch.Tensor:
    """
    |d logit[target_class] / d embedding| aggregated per position.
    Prefer LOW ensemble weight — marks importance, not necessarily attack.
    """
    classifier.eval()
    # Need embeddings; try common patterns
    emb_layer = None
    for name in ("embed", "embedding", "token_embed", "encoder.embed"):
        mod = classifier
        ok = True
        for part in name.split("."):
            if hasattr(mod, part):
                mod = getattr(mod, part)
            else:
                ok = False
                break
        if ok and isinstance(mod, nn.Embedding):
            emb_layer = mod
            break
    if emb_layer is None:
        return torch.zeros_like(x, dtype=torch.float)

    was_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(True)
    emb_layer.weight.requires_grad_(True)
    try:
        # Recompute forward with grad
        logits = classifier(x)
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        score = logits[:, target_class].sum()
        score.backward()
        # Approximate per-position via embedding grad at selected ids
        # Fallback: ones at non-pad if we can't get input grad
        g = emb_layer.weight.grad
        if g is None:
            s = torch.zeros(x.shape, device=x.device, dtype=torch.float)
        else:
            # |grad| of rows used by x
            s = g.norm(dim=1)[x.clamp(0, g.size(0) - 1)]
            if s.dim() == 1:
                s = s.view(1, -1)
            # broadcast if needed
            if s.shape != x.shape:
                s = torch.zeros(x.shape, device=x.device, dtype=torch.float)
                for b in range(x.size(0)):
                    s[b] = g.norm(dim=1)[x[b].clamp(0, g.size(0) - 1)]
        s = s.masked_fill(x == pad_id, 0.0)
    finally:
        emb_layer.weight.grad = None
        emb_layer.weight.requires_grad_(False)
        torch.set_grad_enabled(was_grad)
    return s.detach()


def _zscore_nonzero(score: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Z-score over non-pad positions per batch row."""
    out = torch.zeros_like(score)
    B = score.size(0)
    for b in range(B):
        m = mask[b]
        if m.sum() < 2:
            continue
        v = score[b, m]
        out[b, m] = (v - v.mean()) / (v.std() + 1e-6)
    return out


def ensemble_scores(
    scores: Dict[str, torch.Tensor],
    weights: Dict[str, float],
    non_pad: torch.Tensor,
) -> torch.Tensor:
    total_w = 0.0
    acc = None
    for name, s in scores.items():
        w = float(weights.get(name, 0.0))
        if w == 0.0:
            continue
        z = _zscore_nonzero(s.float(), non_pad)
        total_w += w
        acc = z * w if acc is None else acc + z * w
    if acc is None or total_w == 0:
        return torch.zeros_like(next(iter(scores.values())), dtype=torch.float)
    return acc / total_w


def scores_to_mask(
    score: torch.Tensor,
    non_pad: torch.Tensor,
    topk_frac: float = 0.10,
    min_tokens: int = 4,
    max_tokens: Optional[int] = None,
) -> torch.Tensor:
    """
    Boolean mask (B, T): True = purify this position.
    Selects top floor(topk_frac * n_non_pad) positions per sequence.
    """
    B, T = score.shape
    device = score.device
    mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    for b in range(B):
        idx = non_pad[b].nonzero(as_tuple=True)[0]
        n = int(idx.numel())
        if n == 0:
            continue
        k = max(min_tokens, int(math.ceil(topk_frac * n)))
        if max_tokens is not None:
            k = min(k, max_tokens)
        k = min(k, n)
        vals = score[b, idx]
        top = torch.topk(vals, k=k, largest=True).indices
        mask[b, idx[top]] = True
    return mask


@torch.no_grad()
def localize(
    x: torch.Tensor,
    pad_id: int,
    lm: Optional[CausalOpcodeLM] = None,
    disc_diff: Optional[nn.Module] = None,
    classifier: Optional[nn.Module] = None,
    topk_frac: float = 0.10,
    weights: Optional[Dict[str, float]] = None,
    diffusion_t: int = 40,
    min_tokens: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Returns:
      mask (B,T) bool — positions to purify
      ensemble_score (B,T)
      raw scores dict
    """
    if weights is None:
        weights = {"lm_nll": 1.0, "diffusion_fill": 0.35, "grad": 0.0}

    non_pad = x != pad_id
    scores: Dict[str, torch.Tensor] = {}

    if lm is not None and weights.get("lm_nll", 0) != 0:
        lm.eval()
        scores["lm_nll"] = lm.per_position_nll(x)

    if disc_diff is not None and weights.get("diffusion_fill", 0) != 0:
        disc_diff.eval()
        scores["diffusion_fill"] = diffusion_fill_nll(disc_diff, x, t=diffusion_t)

    if classifier is not None and weights.get("grad", 0) != 0:
        scores["grad"] = grad_saliency_score(classifier, x, pad_id)

    if not scores:
        # fallback: uniform random among non-pad (should not happen in real runs)
        scores["lm_nll"] = non_pad.float()

    ens = ensemble_scores(scores, weights, non_pad)
    mask = scores_to_mask(ens, non_pad, topk_frac=topk_frac, min_tokens=min_tokens)
    return mask, ens, scores