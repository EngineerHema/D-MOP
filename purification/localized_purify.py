"""
Localized purification: Option B (clamped discrete diffusion) and
Option C (VAE rewrite only on localized positions).

Usage examples
--------------
# Score + Option B only
python -c "from localized_purify import ..."

# Full cascade-style eval helper used by inference patches:
  localized_discrete  — localize → disc_diff.purify_localized
  localized_vae       — localize → VAE free-run then clamp outside mask
  rs_then_local_B     — RS; if uncertain benign → Option B → RS again
  rs_local_B_vae      — RS → local B → (optional) full VAE tail
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from models_localizer import CausalOpcodeLM, localize


@torch.no_grad()
def purify_option_b(
    disc_diff: nn.Module,
    x: torch.Tensor,
    position_mask: torch.Tensor,
    t_start: int = 45,
) -> torch.Tensor:
    """Clamped discrete diffusion (only rewrite mask positions)."""
    return disc_diff.purify_localized(x, position_mask, t_start=t_start)


@torch.no_grad()
def purify_option_c(
    vae: nn.Module,
    x: torch.Tensor,
    position_mask: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """
    Option C — VAE generative capacity restricted to suspicious positions.

    Implementation (compatible with standard free-run decoder API):
      1) Encode full attacked sequence → z
      2) Free-run decode entire sequence
      3) Keep decoded tokens ONLY where position_mask is True;
         copy original x elsewhere.

    This is post-hoc clamping. True step-wise teacher-forcing on non-masked
    positions needs an AR step loop inside the decoder; if your decoder
    supports `decode_step`, wire it in purify_option_c_tf below.
    """
    vae.eval()
    mu, logvar = vae.encoder(x)
    z = vae.reparameterize(mu, logvar)
    # Prefer mean for stable purification
    if hasattr(vae, "reparameterize"):
        z = mu
    logits = vae.decoder(z, target_ids=None, teacher_forcing_ratio=0.0)
    pred = logits.argmax(dim=-1)
    pad_mask = x == pad_id
    out = torch.where(position_mask.bool() & ~pad_mask, pred, x)
    out = torch.where(pad_mask, torch.full_like(out, pad_id), out)
    return out


@torch.no_grad()
def purify_option_c_tf(
    vae: nn.Module,
    x: torch.Tensor,
    position_mask: torch.Tensor,
    pad_id: int,
    bos_id: Optional[int] = None,
) -> torch.Tensor:
    """
    Stronger Option C if decoder exposes autoregressive steps.

    Expected optional API on vae.decoder:
      init_state(z) -> state
      step(state, prev_token) -> logits (B,V), state

    Falls back to purify_option_c if step API missing.
    """
    decoder = vae.decoder
    if not hasattr(decoder, "step") or not hasattr(decoder, "init_state"):
        return purify_option_c(vae, x, position_mask, pad_id)

    vae.eval()
    mu, logvar = vae.encoder(x)
    z = mu
    B, T = x.shape
    device = x.device
    if bos_id is None:
        bos_id = pad_id
    state = decoder.init_state(z)
    prev = torch.full((B,), bos_id, device=device, dtype=torch.long)
    outs = []
    for t in range(T):
        logits, state = decoder.step(state, prev)
        pred_t = logits.argmax(dim=-1)
        # Force observed token outside mask (and non-pad)
        choose_pred = position_mask[:, t] & (x[:, t] != pad_id)
        tok = torch.where(choose_pred, pred_t, x[:, t])
        tok = torch.where(x[:, t] == pad_id, torch.full_like(tok, pad_id), tok)
        outs.append(tok)
        prev = tok
    return torch.stack(outs, dim=1)


def localize_and_purify(
    x: torch.Tensor,
    pad_id: int,
    method: str,
    lm: Optional[CausalOpcodeLM],
    disc_diff: Optional[nn.Module],
    vae: Optional[nn.Module],
    classifier: Optional[nn.Module] = None,
    topk_frac: float = 0.10,
    t_start: int = 45,
    localizer_weights: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    method: 'B' | 'C' | 'C_tf'
    Returns (purified_ids, position_mask).
    """
    if localizer_weights is None:
        localizer_weights = {
            "lm_nll": 1.0,
            "diffusion_fill": 0.35,
            "grad": 0.0,
        }
    mask, _, _ = localize(
        x,
        pad_id=pad_id,
        lm=lm,
        disc_diff=disc_diff,
        classifier=classifier,
        topk_frac=topk_frac,
        weights=localizer_weights,
    )
    if method.upper() == "B":
        if disc_diff is None:
            raise ValueError("Option B requires disc_diff")
        pur = purify_option_b(disc_diff, x, mask, t_start=t_start)
    elif method.upper() == "C":
        if vae is None:
            raise ValueError("Option C requires vae")
        pur = purify_option_c(vae, x, mask, pad_id)
    elif method.upper() in ("C_TF", "C-TF"):
        if vae is None:
            raise ValueError("Option C_tf requires vae")
        pur = purify_option_c_tf(vae, x, mask, pad_id)
    else:
        raise ValueError(f"unknown localized method {method}")
    return pur, mask