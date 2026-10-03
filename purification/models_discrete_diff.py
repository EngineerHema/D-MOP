"""
Masked (absorbing-state) discrete diffusion over opcode token sequences.

Corruption: each token independently replaced by MASK with probability
            schedule[t] (linear in t).
Denoiser:   Transformer encoder predicts original token ids at every position.
Purify:     DiffPure-style — apply forward mask noise for t_start steps on
            the input, then iterative reverse (unmask by model predictions).

Train on CLEAN sequences only. Do not train on BMOP/GA/RL attacked targets.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedDiscreteDiffusion(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, mask_id: int, cfg):
        super().__init__()
        m = cfg.model
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.mask_id = mask_id
        self.num_timesteps = int(m.get("num_timesteps", 100))
        self.max_seq_len = int(cfg.data.max_seq_len)

        d_model = int(m.get("d_model", 512))
        nhead = int(m.get("nhead", 8))
        num_layers = int(m.get("num_layers", 6))
        ffn_dim = int(m.get("ffn_dim", 2048))
        dropout = float(m.get("dropout", 0.1))

        # Embedding must cover mask_id as well (mask_id == vocab_size by convention)
        self.token_embed = nn.Embedding(vocab_size + 1, d_model, padding_idx=pad_id)
        self.pos_embed = nn.Embedding(self.max_seq_len, d_model)
        self.time_embed = nn.Embedding(self.num_timesteps, d_model)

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

        # Linear mask ratio schedule: t=0 -> 0%, t=T-1 -> ~100% (non-pad)
        ratios = torch.linspace(0.0, 1.0, self.num_timesteps)
        self.register_buffer("mask_ratio", ratios)

    def _positions(self, B: int, T: int, device):
        return torch.arange(T, device=device).unsqueeze(0).expand(B, T)

    def forward_corrupt(self, x: torch.Tensor, t: torch.Tensor):
        """
        x: (B, T) clean token ids
        t: (B,) timesteps in [0, num_timesteps-1]
        Returns x_t with some non-pad tokens replaced by mask_id.
        """
        B, T = x.shape
        device = x.device
        ratio = self.mask_ratio[t].view(B, 1)  # (B, 1)
        non_pad = x != self.pad_id
        rand = torch.rand(B, T, device=device)
        to_mask = (rand < ratio) & non_pad
        x_t = x.clone()
        x_t[to_mask] = self.mask_id
        return x_t, to_mask

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, key_padding_mask=None):
        """
        Predict logits for original tokens given corrupted x_t and time t.
        x_t may contain mask_id.
        key_padding_mask: (B, T) True where PAD (ignored by transformer).
        """
        B, T = x_t.shape
        device = x_t.device
        # clamp mask_id into embedding range
        tok = x_t.clamp(max=self.token_embed.num_embeddings - 1)
        h = self.token_embed(tok) + self.pos_embed(self._positions(B, T, device))
        t_emb = self.time_embed(t).unsqueeze(1)  # (B, 1, D)
        h = h + t_emb
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        h = self.norm(h)
        return self.out(h)  # (B, T, V)

    def loss_on_masked(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        pad_id: int,
        class_weights=None,
        labels=None,
    ):
        """
        CE only on positions that were masked (and not pad in target).
        Optional per-sample class weight from labels.
        """
        # logits (B,T,V), target (B,T), mask (B,T) bool
        active = mask & (target != pad_id)
        if active.sum() == 0:
            return logits.new_zeros(())
        per_pos = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target.reshape(-1),
            reduction="none",
            ignore_index=pad_id,
        ).view_as(target)
        # mean per sample over active positions
        B = target.size(0)
        loss_sum = (per_pos * active.float()).sum(dim=1)
        count = active.float().sum(dim=1).clamp(min=1.0)
        per_sample = loss_sum / count
        if class_weights is not None and labels is not None:
            per_sample = per_sample * class_weights[labels]
        return per_sample.mean()

    @torch.no_grad()
    def purify(self, x: torch.Tensor, t_start: int, min_steps: int = 10):
        """
        DiffPure-style discrete purification:
          1) Forward-corrupt x at timestep t_start (mask ratio schedule[t_start])
          2) Reverse from t_start down to 0: at each t, predict tokens and
             write predictions into currently masked positions.

        Using moderate t_start limits damage to near-clean (benign) inputs.
        """
        self.eval()
        B, T = x.shape
        device = x.device
        t_start = int(max(min_steps, min(t_start, self.num_timesteps - 1)))

        t = torch.full((B,), t_start, device=device, dtype=torch.long)
        x_t, _ = self.forward_corrupt(x, t)
        pad_mask = x == self.pad_id  # never write into pad

        for step in range(t_start, -1, -1):
            t_step = torch.full((B,), step, device=device, dtype=torch.long)
            key_pad = pad_mask
            logits = self.forward(x_t, t_step, key_padding_mask=key_pad)
            pred = logits.argmax(dim=-1)
            currently_masked = x_t == self.mask_id
            # Unmask: fill masked positions with prediction
            x_t = torch.where(currently_masked & ~pad_mask, pred, x_t)
            # Optionally re-mask a smaller fraction for intermediate steps
            # (simplified: greedy full unmask each step — stable for purification)
        # Ensure pad positions stay pad
        x_t = torch.where(pad_mask, torch.full_like(x_t, self.pad_id), x_t)
        return x_t

    @torch.no_grad()
    def reconstruct_once(self, x: torch.Tensor, t: int):
        """Single forward corrupt+predict (for recon-error gating)."""
        B = x.size(0)
        device = x.device
        t = min(max(int(t), 0), self.num_timesteps - 1)
        t_batch = torch.full((B,), t, device=device, dtype=torch.long)
        x_t, mask = self.forward_corrupt(x, t_batch)
        pad_mask = x == self.pad_id
        logits = self.forward(x_t, t_batch, key_padding_mask=pad_mask)
        pred = logits.argmax(dim=-1)
        out = torch.where(mask & ~pad_mask, pred, x)
        out = torch.where(pad_mask, torch.full_like(out, self.pad_id), out)
        return out

    @torch.no_grad()
    def purify_localized(
        self,
        x: torch.Tensor,
        position_mask: torch.Tensor,
        t_start: int,
        min_steps: int = 10,
    ):
        """
        Option B — localized discrete purification.

        Only positions where position_mask is True may be rewritten.
        All other non-pad tokens are clamped to the observed input for the
        entire reverse process (never masked, never overwritten).

        position_mask: (B, T) bool, True = allow purify at that index.
        """
        self.eval()
        B, T = x.shape
        device = x.device
        t_start = int(max(min_steps, min(t_start, self.num_timesteps - 1)))

        pad_mask = x == self.pad_id
        # Eligible to mask = suspicious & non-pad
        eligible = position_mask.bool() & ~pad_mask

        # Forward: mask only eligible positions (ignore global ratio for non-eligible)
        x_t = x.clone()
        x_t[eligible] = self.mask_id

        for step in range(t_start, -1, -1):
            t_step = torch.full((B,), step, device=device, dtype=torch.long)
            logits = self.forward(x_t, t_step, key_padding_mask=pad_mask)
            pred = logits.argmax(dim=-1)
            currently_masked = x_t == self.mask_id
            # Only fill positions we intentionally masked (eligible)
            fill = currently_masked & eligible
            x_t = torch.where(fill, pred, x_t)
            # Hard clamp: non-eligible always stay as original x
            x_t = torch.where(eligible | pad_mask, x_t, x)
            x_t = torch.where(pad_mask, torch.full_like(x_t, self.pad_id), x_t)

        x_t = torch.where(pad_mask, torch.full_like(x_t, self.pad_id), x_t)
        # Final clamp outside mask
        x_t = torch.where(eligible | pad_mask, x_t, x)
        return x_t