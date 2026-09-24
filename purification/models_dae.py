"""
Complete DAE model file for opcode purification.

Depends on models.py for the decoder only:
  VAETransformerDecoder, VAEDecoder  (same interface: decode(h, target_ids, tf))

Usage in train_dae.py:
  from models_dae import DAE

Or paste DAEEncoder + DAE into models.py and `from models import DAE`.
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from models import VAEDecoder, VAETransformerDecoder
except ImportError as e:
    raise ImportError(
        "models_dae.py requires VAEDecoder / VAETransformerDecoder from models.py"
    ) from e


class DAEEncoder(nn.Module):
    """
    Multi-scale CNN encoder + attention pooling → deterministic bottleneck h.
    Same structure as VAEEncoder without mu/logvar.
    """

    def __init__(self, vocab_size, pad_id, cfg):
        super().__init__()
        m = cfg.model
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, m.embedding_dim, padding_idx=pad_id)
        assert len(m.encoder_cnn_channels) == len(m.encoder_cnn_kernel_sizes)

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(m.embedding_dim, ch, kernel_size=k, padding=k // 2),
                    nn.GELU(),
                    nn.Dropout(m.encoder_dropout),
                )
                for ch, k in zip(m.encoder_cnn_channels, m.encoder_cnn_kernel_sizes)
            ]
        )
        total_ch = sum(m.encoder_cnn_channels)
        self.attn_pool = nn.Sequential(
            nn.Linear(total_ch, total_ch // 2),
            nn.Tanh(),
            nn.Linear(total_ch // 2, 1, bias=False),
        )
        self.start_proj = nn.Linear(m.embedding_dim, total_ch // 4)
        self.fc_h = nn.Linear(total_ch + total_ch // 4, m.latent_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (B, T)
        emb = self.embed(token_ids)
        x = emb.transpose(1, 2)
        feats = [branch(x) for branch in self.branches]
        h = torch.cat(feats, dim=1).transpose(1, 2)

        attn_scores = self.attn_pool(h).squeeze(-1)
        pad_mask = token_ids == self.pad_id
        attn_scores = attn_scores.masked_fill(pad_mask, -1e4)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        pooled = (h * attn_weights).sum(dim=1)

        n_start = min(16, token_ids.size(1))
        start_emb = emb[:, :n_start, :]
        start_valid = (~pad_mask[:, :n_start]).unsqueeze(-1).to(start_emb.dtype)
        start_feat = (start_emb * start_valid).sum(dim=1) / start_valid.sum(dim=1).clamp_min(
            1.0
        )
        start_feat = self.start_proj(start_feat)
        return self.fc_h(torch.cat([pooled, start_feat], dim=1))


class DAE(nn.Module):
    """
    Denoising Autoencoder for opcode sequences.

      encode(x) -> h          deterministic bottleneck
      decode(h, targets, tf) -> logits
      forward(x, tf) -> logits, h

    Training: encode(noisy_x), decode toward clean_x.
    Inference purify: encode(x_adv), decode free-run or TF-less AR.
    """

    def __init__(self, vocab_size, pad_id, bos_id, cfg):
        super().__init__()
        self.encoder = DAEEncoder(vocab_size, pad_id, cfg)
        decoder_type = cfg.model.get("decoder_type", "transformer")
        if decoder_type == "gru":
            self.decoder = VAEDecoder(vocab_size, pad_id, bos_id, cfg)
        elif decoder_type == "transformer":
            self.decoder = VAETransformerDecoder(vocab_size, pad_id, bos_id, cfg)
        else:
            raise ValueError(f"unknown model.decoder_type: {decoder_type!r}")

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.encoder(token_ids)

    def decode(self, h, target_ids=None, teacher_forcing_ratio: float = 1.0):
        return self.decoder(
            h, target_ids=target_ids, teacher_forcing_ratio=teacher_forcing_ratio
        )

    def forward(self, token_ids, teacher_forcing_ratio: float = 1.0):
        h = self.encode(token_ids)
        logits = self.decode(
            h, target_ids=token_ids, teacher_forcing_ratio=teacher_forcing_ratio
        )
        return logits, h