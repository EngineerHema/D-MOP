"""Bidirectional masked LM (BERT-style) over opcode tokens."""
from __future__ import annotations
import math
import torch
import torch.nn as nn


class OpcodeMLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        mask_id: int,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_ff: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 1000,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.mask_id = mask_id
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Embedding(max_seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T = token_ids.shape
        device = token_ids.device
        pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        x = self.embed(token_ids) * math.sqrt(self.d_model) + self.pos(pos)
        pad_mask = token_ids.eq(self.pad_id)
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        h = self.norm(h)
        return self.head(h)

    @torch.no_grad()
    def fill_masked(self, token_ids: torch.Tensor, mask_positions: torch.Tensor) -> torch.Tensor:
        """Rewrite only mask_positions (bool, B,T); copy the rest."""
        x = token_ids.clone()
        x = torch.where(mask_positions, torch.full_like(x, self.mask_id), x)
        logits = self.forward(x)
        pred = logits.argmax(dim=-1)
        out = token_ids.clone()
        out = torch.where(mask_positions, pred, out)
        return out