"""Conditional flow matching on continuous opcode embeddings."""
from __future__ import annotations
import math
import torch
import torch.nn as nn


class FlowNet(nn.Module):
    def __init__(self, d_model: int = 256, hidden: int = 512, n_layers: int = 4, time_dim: int = 64):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        layers = []
        in_d = d_model + hidden
        for _ in range(n_layers):
            layers += [nn.Linear(in_d, hidden), nn.SiLU()]
            in_d = hidden
        layers.append(nn.Linear(hidden, d_model))
        self.net = nn.Sequential(*layers)

    def timestep_emb(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float()[:, None] * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), t: (B,)
        temb = self.time_mlp(self.timestep_emb(t, self.time_dim))
        B, T, _ = x.shape
        temb = temb[:, None, :].expand(-1, T, -1)
        return self.net(torch.cat([x, temb], dim=-1))


class OpcodeFlowPurifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 256,
        hidden: int = 512,
        n_layers: int = 4,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.flow = FlowNet(d_model=d_model, hidden=hidden, n_layers=n_layers)

    def encode_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embed(ids)

    def nearest_token(self, z: torch.Tensor) -> torch.Tensor:
        E = self.embed.weight
        z_sq = (z ** 2).sum(-1, keepdim=True)
        e_sq = (E ** 2).sum(-1)[None, None, :]
        dots = torch.matmul(z, E.t())
        dist = z_sq + e_sq - 2 * dots
        return dist.argmin(dim=-1)

    @torch.no_grad()
    def purify(self, token_ids: torch.Tensor, n_steps: int = 20, noise_scale: float = 0.5) -> torch.Tensor:
        z = self.encode_tokens(token_ids).float()
        z = z + noise_scale * torch.randn_like(z)
        dt = 1.0 / max(n_steps, 1)
        for i in range(n_steps):
            tval = 1.0 - i * dt
            t = torch.full((token_ids.size(0),), tval, device=token_ids.device, dtype=z.dtype)
            v = self.flow(z, t)
            z = z - dt * v
        ids = self.nearest_token(z)
        pad = token_ids.eq(self.pad_id)
        return torch.where(pad, token_ids, ids)