"""
VAE and diffusion purifier architectures. Both are built from a config
object (see config_loader.load_config) rather than hardcoded constants,
so vae_config.yaml / diffusion_config.yaml fully control shape.
"""

import torch
import torch.nn as nn


class VAEEncoder(nn.Module):
    """Multi-branch conv encoder (mirrors the classifier's conv-branch style),
    pooled and projected to mu/logvar."""
    def __init__(self, vocab_size, pad_id, cfg):
        super().__init__()
        m = cfg.model
        self.embed = nn.Embedding(vocab_size, m.embedding_dim, padding_idx=pad_id)
        assert len(m.encoder_cnn_channels) == len(m.encoder_cnn_kernel_sizes)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(m.embedding_dim, ch, kernel_size=k, padding=k // 2),
                nn.ReLU(),
                nn.Dropout(m.encoder_dropout),
            )
            for ch, k in zip(m.encoder_cnn_channels, m.encoder_cnn_kernel_sizes)
        ])
        total_ch = sum(m.encoder_cnn_channels)
        self.fc_mu = nn.Linear(total_ch, m.latent_dim)
        self.fc_logvar = nn.Linear(total_ch, m.latent_dim)

    def forward(self, token_ids):
        x = self.embed(token_ids).transpose(1, 2)          # (B, E, T)
        pooled = [branch(x).mean(dim=2) for branch in self.branches]  # each (B, ch)
        h = torch.cat(pooled, dim=1)                          # (B, total_ch)
        return self.fc_mu(h), self.fc_logvar(h)


class VAEDecoder(nn.Module):
    """
    FIXED: previously fed the SAME latent-derived vector into the GRU at
    every one of the `seq_len` timesteps (step_in was h0 repeated seq_len
    times, with no variation across positions and no teacher forcing).
    The GRU had to differentiate 1000 output positions purely from its own
    recurrent state evolution with a constant, position-blind input -- an
    extremely hard learning problem, and the root cause of token accuracy
    plateauing (~0.33) while reconstruction loss kept slowly improving.

    Fix: add a learned positional embedding, added to the (repeated) latent
    context at each timestep, so the decoder input actually varies by
    position. This is the minimal change that gives the GRU the information
    it needs to produce position-specific outputs, without requiring
    autoregressive teacher forcing (which would need a BOS token / vocab
    changes and a training-time exposure-bias strategy).
    """
    def __init__(self, vocab_size, cfg):
        super().__init__()
        m = cfg.model
        self.seq_len = cfg.data.max_seq_len
        self.fc = nn.Linear(m.latent_dim, m.decoder_rnn_hidden_size)
        # learned per-position embedding, same width as the GRU input/hidden
        self.pos_embed = nn.Embedding(self.seq_len, m.decoder_rnn_hidden_size)
        self.rnn = nn.GRU(
            m.decoder_rnn_hidden_size, m.decoder_rnn_hidden_size,
            num_layers=m.decoder_rnn_num_layers, batch_first=True,
            dropout=m.decoder_dropout if m.decoder_rnn_num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(m.decoder_dropout)
        self.out = nn.Linear(m.decoder_rnn_hidden_size, vocab_size)
        self.num_layers = m.decoder_rnn_num_layers

    def forward(self, z):
        B = z.size(0)
        context = self.fc(z)                                        # (B, H)
        h0 = context.unsqueeze(0).repeat(self.num_layers, 1, 1)      # (L, B, H)

        positions = torch.arange(self.seq_len, device=z.device)     # (T,)
        pos_emb = self.pos_embed(positions).unsqueeze(0)             # (1, T, H)
        # context broadcast across time + distinct positional signal per step
        step_in = context.unsqueeze(1) + pos_emb                     # (B, T, H)

        out, _ = self.rnn(step_in, h0)
        return self.out(self.drop(out))


class VAE(nn.Module):
    def __init__(self, vocab_size, pad_id, cfg):
        super().__init__()
        self.encoder = VAEEncoder(vocab_size, pad_id, cfg)
        self.decoder = VAEDecoder(vocab_size, cfg)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, token_ids):
        mu, logvar = self.encoder(token_ids)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z)
        return logits, mu, logvar, z


class DiffusionPurifier(nn.Module):
    """Noise-prediction network over VAE latents. Trained after the VAE is
    frozen, on z's produced by the frozen encoder."""
    def __init__(self, cfg):
        super().__init__()
        m = cfg.model
        self.timesteps = m.num_timesteps
        self.time_embed = nn.Embedding(m.num_timesteps, m.time_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(m.latent_dim + m.time_embed_dim, m.hidden_size), nn.ReLU(),
            nn.Linear(m.hidden_size, m.hidden_size), nn.ReLU(),
            nn.Linear(m.hidden_size, m.latent_dim),
        )
        if m.beta_schedule == "linear":
            betas = torch.linspace(m.beta_start, m.beta_end, m.num_timesteps)
        elif m.beta_schedule == "cosine":
            steps = torch.arange(m.num_timesteps + 1, dtype=torch.float64)
            s = 0.008
            f = torch.cos(((steps / m.num_timesteps) + s) / (1 + s) * torch.pi / 2) ** 2
            alpha_bars_full = f / f[0]
            betas = (1 - (alpha_bars_full[1:] / alpha_bars_full[:-1])).clamp(max=0.999).float()
        else:
            raise ValueError(f"unknown beta_schedule: {m.beta_schedule}")
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def forward(self, z_t, t):
        t_emb = self.time_embed(t)
        return self.net(torch.cat([z_t, t_emb], dim=-1))

    def q_sample(self, z0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(z0)
        ab = self.alpha_bars[t].unsqueeze(-1)
        return torch.sqrt(ab) * z0 + torch.sqrt(1 - ab) * noise, noise

    @torch.no_grad()
    def purify(self, z_adv, n_steps):
        device = z_adv.device
        B = z_adv.shape[0]
        n_steps = min(n_steps, self.timesteps)
        t = torch.full((B,), n_steps - 1, device=device, dtype=torch.long)
        z, _ = self.q_sample(z_adv, t)
        for step in reversed(range(n_steps)):
            t_step = torch.full((B,), step, device=device, dtype=torch.long)
            eps_pred = self.forward(z, t_step)
            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            beta = self.betas[step]
            coef = (1 - alpha) / torch.sqrt(1 - alpha_bar)
            mean = (1 / torch.sqrt(alpha)) * (z - coef * eps_pred)
            if step > 0:
                noise = torch.randn_like(z)
                z = mean + torch.sqrt(beta) * noise
            else:
                z = mean
        return z