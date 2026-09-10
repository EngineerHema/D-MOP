"""
VAE and diffusion purifier architectures. Both are built from a config
object (see config_loader.load_config) rather than hardcoded constants,
so vae_config.yaml / diffusion_config.yaml fully control shape.

DECODER ARCHITECTURE SELECTION:
Set model.decoder_type in your config to "gru" (default, backward
compatible with existing checkpoints) or "transformer" (new, see
VAETransformerDecoder docstring -- NOT checkpoint-compatible with GRU
weights, trains from scratch).

FIXES APPLIED (2026-09):
- Stronger latent conditioning: z is added to EVERY token embedding.
- Dedicated first-token head z_to_first is trained explicitly at position 0
  and is also used during free-running generation (fixes train/inference mismatch).
- Rich latent memory: one latent vector is expanded into multiple learned
  memory tokens so the decoder can retain more information about the input.
- Padding-aware encoder pooling and padding-aware start-of-sequence features.
- Latent memory is visible to every generated token through causal prefix attention.
- Scheduled sampling remains gradual and uses the same first-token path as inference.
- Free-running generation uses KV caching with the full latent-memory prefix.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAEEncoder(nn.Module):
    """
    Multi-scale CNN encoder + lightweight attention pooling.
    Keeps much more sequence information than global mean pool
    while staying fast (no heavy Transformer on length 1000).
    """
    def __init__(self, vocab_size, pad_id, cfg):
        super().__init__()
        m = cfg.model
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, m.embedding_dim, padding_idx=pad_id)
        assert len(m.encoder_cnn_channels) == len(m.encoder_cnn_kernel_sizes)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(m.embedding_dim, ch, kernel_size=k, padding=k // 2),
                nn.GELU(),
                nn.Dropout(m.encoder_dropout),
            )
            for ch, k in zip(m.encoder_cnn_channels, m.encoder_cnn_kernel_sizes)
        ])
        total_ch = sum(m.encoder_cnn_channels)

        # Lightweight attention pooling (much better than mean)
        self.attn_pool = nn.Sequential(
            nn.Linear(total_ch, total_ch // 2),
            nn.Tanh(),
            nn.Linear(total_ch // 2, 1, bias=False)
        )

        # Also keep a simple summary of the beginning of the sequence
        # (helps the first-token prediction a lot)
        self.start_proj = nn.Linear(m.embedding_dim, total_ch // 4)

        self.fc_mu = nn.Linear(total_ch + total_ch // 4, m.latent_dim)
        self.fc_logvar = nn.Linear(total_ch + total_ch // 4, m.latent_dim)

    def forward(self, token_ids):
        # token_ids: (B, T)
        emb = self.embed(token_ids)                    # (B, T, E)
        x = emb.transpose(1, 2)                        # (B, E, T)

        # Multi-scale CNN features
        feats = [branch(x) for branch in self.branches]  # list of (B, C_i, T)
        h = torch.cat(feats, dim=1)                    # (B, total_ch, T)
        h = h.transpose(1, 2)                          # (B, T, total_ch)

        # Attention pooling over time
        attn_scores = self.attn_pool(h).squeeze(-1)    # (B, T)
        # Mask padding so it gets near-zero attention
        pad_mask = (token_ids == self.pad_id)
        attn_scores = attn_scores.masked_fill(pad_mask, -1e4)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)  # (B, T, 1)
        pooled = (h * attn_weights).sum(dim=1)         # (B, total_ch)

        # Explicit start-of-sequence features, but ignore padding.
        # This avoids diluting the beginning-of-sequence signal on short samples.
        n_start = min(16, token_ids.size(1))
        start_emb = emb[:, :n_start, :]
        start_valid = (~pad_mask[:, :n_start]).unsqueeze(-1).to(start_emb.dtype)
        start_feat = (start_emb * start_valid).sum(dim=1)
        start_den = start_valid.sum(dim=1).clamp_min(1.0)
        start_feat = start_feat / start_den
        start_feat = self.start_proj(start_feat)       # (B, total_ch//4)

        h_final = torch.cat([pooled, start_feat], dim=1)
        return self.fc_mu(h_final), self.fc_logvar(h_final)

class VAEDecoder(nn.Module):
    """Autoregressive GRU decoder with scheduled sampling (teacher forcing)."""
    def __init__(self, vocab_size, pad_id, bos_id, cfg):
        super().__init__()
        m = cfg.model
        self.seq_len = cfg.data.max_seq_len
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.vocab_size = vocab_size
        self.hidden_size = m.decoder_rnn_hidden_size
        self.num_layers = m.decoder_rnn_num_layers

        self.embed = nn.Embedding(vocab_size, self.hidden_size, padding_idx=pad_id)
        self.z_to_hidden = nn.Linear(m.latent_dim, self.hidden_size * self.num_layers)
        self.rnn = nn.GRU(
            self.hidden_size, self.hidden_size,
            num_layers=self.num_layers, batch_first=True,
            dropout=m.decoder_dropout if self.num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(m.decoder_dropout)
        self.out = nn.Linear(self.hidden_size, vocab_size)

    def forward(self, z, target_ids=None, teacher_forcing_ratio=1.0):
        B = z.size(0)
        device = z.device
        T = self.seq_len
        h_full = self.z_to_hidden(z)
        h_full = h_full.view(B, self.num_layers, self.hidden_size).permute(1, 0, 2).contiguous()

        if target_ids is None or teacher_forcing_ratio <= 0.0:
            return self._fully_sequential(h_full, B, T, device)
        if teacher_forcing_ratio >= 0.99:
            return self._teacher_forced_parallel(h_full, target_ids, B, T, device)

        tf_sample_mask = torch.rand(B, device=device) < teacher_forcing_ratio
        tf_idx = tf_sample_mask.nonzero(as_tuple=True)[0]
        fr_idx = (~tf_sample_mask).nonzero(as_tuple=True)[0]
        logits_tf = None
        logits_fr = None
        if tf_idx.numel() > 0:
            h_tf = h_full[:, tf_idx, :].contiguous()
            logits_tf = self._teacher_forced_parallel(h_tf, target_ids[tf_idx], tf_idx.numel(), T, device)
        if fr_idx.numel() > 0:
            h_fr = h_full[:, fr_idx, :].contiguous()
            logits_fr = self._fully_sequential(h_fr, fr_idx.numel(), T, device)
        ref = logits_tf if logits_tf is not None else logits_fr
        logits = torch.empty(B, T, self.vocab_size, device=device, dtype=ref.dtype)
        if logits_tf is not None:
            logits[tf_idx] = logits_tf.to(logits.dtype)
        if logits_fr is not None:
            logits[fr_idx] = logits_fr.to(logits.dtype)
        return logits

    def _teacher_forced_parallel(self, h, target_ids, B, T, device):
        bos = torch.full((B, 1), self.bos_id, dtype=torch.long, device=device)
        decoder_input = torch.cat([bos, target_ids[:, :-1]], dim=1)
        emb = self.embed(decoder_input)
        out, _ = self.rnn(emb, h)
        return self.out(self.drop(out))

    def _fully_sequential(self, h, B, T, device):
        input_token = torch.full((B, 1), self.bos_id, dtype=torch.long, device=device)
        logits_list = []
        for _ in range(T):
            emb = self.embed(input_token)
            out, h = self.rnn(emb, h)
            logit = self.out(self.drop(out))
            logits_list.append(logit)
            input_token = logit.argmax(dim=-1)
        return torch.cat(logits_list, dim=1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = dropout

    def forward(self, x, past_kv=None):
        B, L, _ = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.nhead, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        present = (k, v)
        is_causal = (past_kv is None) and (L > 1)
        dropout_p = self.attn_drop if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.out_proj(y), present


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, ffn_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, nhead, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, past_kv=None):
        h, present = self.attn(self.norm1(x), past_kv=past_kv)
        x = x + self.drop(h)
        x = x + self.ffn(self.norm2(x))
        return x, present


class VAETransformerDecoder(nn.Module):
    """
    Causal Transformer decoder with:
      - Multiple latent memory tokens derived from z
      - First token predicted DIRECTLY from z
      - z added to every autoregressive token embedding
      - Causal prefix attention from every token to the full latent memory
      - KV-cached free-running generation
    """
    def __init__(self, vocab_size, pad_id, bos_id, cfg):
        super().__init__()
        m = cfg.model
        self.seq_len = cfg.data.max_seq_len
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.vocab_size = vocab_size

        self.d_model = int(m.get("decoder_rnn_hidden_size",
                                 m.get("decoder_transformer_d_model", 512)))
        self.nhead = int(m.get("decoder_transformer_nhead", 8))
        self.num_layers = int(m.get(
            "decoder_transformer_num_layers",
            m.get("decoder_rnn_num_layers", 2),
        ))
        self.ffn_dim = int(m.get("decoder_transformer_ffn_dim", self.d_model * 4))
        dropout = float(m.get("decoder_dropout", 0.1))

        assert self.d_model % self.nhead == 0

        self.token_embed = nn.Embedding(vocab_size, self.d_model, padding_idx=pad_id)

        # Multiple latent memory tokens give the decoder a richer bottleneck than
        # a single prefix vector. They appear before all autoregressive tokens,
        # so causal attention lets every token attend to the entire latent memory.
        self.num_latent_tokens = int(m.get("decoder_latent_memory_tokens", 8))
        if self.num_latent_tokens < 1:
            raise ValueError("decoder_latent_memory_tokens must be >= 1")
        self.pos_embed = nn.Embedding(self.num_latent_tokens + self.seq_len, self.d_model)

        # Dedicated BOS embedding.
        self.bos_embed = nn.Parameter(torch.randn(1, self.d_model) * 0.02)

        # Strong latent conditioning.
        self.z_to_memory = nn.Linear(
            m.latent_dim, self.num_latent_tokens * self.d_model
        )
        self.z_to_token = nn.Linear(m.latent_dim, self.d_model)

        # NEW: direct first-token head from z
        self.z_to_first = nn.Sequential(
            nn.Linear(m.latent_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, vocab_size)
        )

        self.layers = nn.ModuleList([
            TransformerDecoderLayer(self.d_model, self.nhead, self.ffn_dim, dropout)
            for _ in range(self.num_layers)
        ])
        self.final_norm = nn.LayerNorm(self.d_model)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(self.d_model, vocab_size)

    def _embed_tokens(self, token_ids):
        """Embed ordinary token IDs; BOS is injected by position, not by token ID."""
        return self.token_embed(token_ids)

    def forward(self, z, target_ids=None, teacher_forcing_ratio=1.0):
        B = z.size(0)
        device = z.device
        T = self.seq_len

        if target_ids is None or teacher_forcing_ratio <= 0.0:
            return self._generate(z, B, T, device)
        if teacher_forcing_ratio >= 0.99:
            return self._teacher_forced_parallel(z, target_ids, B, T, device)
        return self._parallel_scheduled_sampling(
            z, target_ids, B, T, device, teacher_forcing_ratio,
        )

    def _run_layers(self, seq, past_kvs=None):
        presents = []
        x = seq
        for i, layer in enumerate(self.layers):
            past = past_kvs[i] if past_kvs is not None else None
            x, present = layer(x, past_kv=past)
            presents.append(present)
        x = self.final_norm(x)
        return x, presents

    def _encode_tokens(self, z, token_ids, B, T, device):
        """
        Encode a teacher-forced / scheduled-sampling sequence.

        IMPORTANT: position 0 is supervised by the dedicated z_to_first head,
        exactly matching free-running generation. Positions 1..T-1 use the
        normal causal Transformer path. This keeps train-time and inference-time
        behavior consistent and, crucially, gives z_to_first real gradients.
        """
        memory = self.z_to_memory(z).view(
            B, self.num_latent_tokens, self.d_model
        )
        z_tok = self.z_to_token(z).unsqueeze(1)

        tok_emb = self._embed_tokens(token_ids) + z_tok
        if T > 0:
            # BOS is a decoder control symbol, not a vocabulary-ID special case.
            # This is important when the dataset has no separate BOS ID and falls
            # back to pad_id=0: actual token 0/padding must not become BOS.
            tok_emb = tok_emb.clone()
            tok_emb[:, 0:1, :] = self.bos_embed.unsqueeze(0) + z_tok
        seq = torch.cat([memory, tok_emb], dim=1)

        total_len = self.num_latent_tokens + T
        positions = torch.arange(total_len, device=device).unsqueeze(0).expand(B, total_len)
        seq = self.drop(seq + self.pos_embed(positions))

        out, _ = self._run_layers(seq, past_kvs=None)
        logits = self.out(self.drop(out[:, self.num_latent_tokens:, :]))

        # The first generated token must use the same head as free-running mode.
        # This is the critical fix: z_to_first now participates in the training loss.
        if T > 0:
            logits = logits.clone()
            logits[:, 0, :] = self.z_to_first(z)

        return logits

    def _teacher_forced_parallel(self, z, target_ids, B, T, device):
        bos = torch.full((B, 1), self.bos_id, dtype=torch.long, device=device)
        decoder_input_ids = torch.cat([bos, target_ids[:, :-1]], dim=1)
        return self._encode_tokens(z, decoder_input_ids, B, T, device)

    def _parallel_scheduled_sampling(self, z, target_ids, B, T, device, ratio):
        bos = torch.full((B, 1), self.bos_id, dtype=torch.long, device=device)
        gt_inputs = torch.cat([bos, target_ids[:, :-1]], dim=1)

        # Generate predictions for deciding which previous tokens to feed back.
        # The prediction pass is intentionally detached; scheduled-sampling
        # decisions are discrete and should not create a second gradient path.
        with torch.no_grad():
            logits_tf = self._encode_tokens(z, gt_inputs, B, T, device)
            pred_tokens = logits_tf.argmax(dim=-1)

        mixed = gt_inputs.clone()
        if T > 1:
            use_gt = torch.rand(B, T - 1, device=device) < ratio
            mixed[:, 1:] = torch.where(use_gt, gt_inputs[:, 1:], pred_tokens[:, :-1])

        # Final pass supplies the actual training logits. Position 0 again uses
        # z_to_first, so its cross-entropy gradient is preserved.
        return self._encode_tokens(z, mixed, B, T, device)

    @torch.no_grad()
    def _generate(self, z, B, T, device):
        """
        Free-running generation:
          - First token is predicted DIRECTLY from z (z_to_first)
          - Remaining tokens use strong-conditioned AR with KV cache
        """
        # ----- First token directly from z -----
        first_logits = self.z_to_first(z)                  # (B, V)
        logits_out = torch.empty(B, T, self.vocab_size, device=device, dtype=first_logits.dtype)
        logits_out[:, 0] = first_logits
        next_token = first_logits.argmax(dim=-1)           # (B,)

        # ----- Prepare AR continuation -----
        memory = self.z_to_memory(z).view(
            B, self.num_latent_tokens, self.d_model
        )
        z_tok = self.z_to_token(z).unsqueeze(1)

        # Start KV cache with [latent memory, first generated token].
        tok_emb = self.token_embed(next_token.unsqueeze(1)) + z_tok
        seq = torch.cat([memory, tok_emb], dim=1)
        prefix_len = self.num_latent_tokens + 1
        positions = torch.arange(prefix_len, device=device).unsqueeze(0).expand(B, prefix_len)
        seq = seq + self.pos_embed(positions)

        out, past_kvs = self._run_layers(seq, past_kvs=None)

        # ----- Remaining tokens -----
        for step in range(1, T):
            tok_emb = self.token_embed(next_token.unsqueeze(1)) + z_tok
            pos = self.pos_embed(
                torch.full((B, 1), self.num_latent_tokens + step, dtype=torch.long, device=device)
            )
            out, past_kvs = self._run_layers(tok_emb + pos, past_kvs=past_kvs)
            logit = self.out(out)
            logits_out[:, step:step + 1] = logit
            next_token = logit.argmax(dim=-1).squeeze(1)

        return logits_out
    
class VAE(nn.Module):
    def __init__(self, vocab_size, pad_id, bos_id, cfg):
        super().__init__()
        self.encoder = VAEEncoder(vocab_size, pad_id, cfg)
        decoder_type = cfg.model.get("decoder_type", "gru")
        if decoder_type == "gru":
            self.decoder = VAEDecoder(vocab_size, pad_id, bos_id, cfg)
        elif decoder_type == "transformer":
            self.decoder = VAETransformerDecoder(vocab_size, pad_id, bos_id, cfg)
        else:
            raise ValueError(f"unknown model.decoder_type: {decoder_type!r}")

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, token_ids, teacher_forcing_ratio=1.0):
        mu, logvar = self.encoder(token_ids)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z, target_ids=token_ids, teacher_forcing_ratio=teacher_forcing_ratio)
        return logits, mu, logvar, z


class DiffusionPurifier(nn.Module):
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
