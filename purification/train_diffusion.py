"""
Train the diffusion purifier on latents from a FROZEN, already-trained VAE.
All hyperparameters/paths come from configs/diffusion_config.yaml.

Usage:
    python train_diffusion.py --config configs/diffusion_config.yaml
"""

import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import build_datasets
from models import VAE, DiffusionPurifier
from utils import (save_checkpoint, load_checkpoint, print_metrics,
                    build_optimizer, build_scheduler, EarlyStopper)


@torch.no_grad()
def evaluate(diffusion, vae, loader, device):
    diffusion.eval()
    total_loss, n = 0.0, 0
    for x, _ in loader:
        x = x.to(device)
        mu, logvar = vae.encoder(x)
        z0 = vae.reparameterize(mu, logvar)
        B = z0.size(0)
        t = torch.randint(0, diffusion.timesteps, (B,), device=device)
        z_t, noise = diffusion.q_sample(z0, t)
        noise_pred = diffusion(z_t, t)
        loss = nn.functional.mse_loss(noise_pred, noise)
        total_loss += loss.item() * B
        n += B
    return total_loss / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/diffusion_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    t = cfg.training
    device = resolve_device(t.device)
    torch.manual_seed(t.seed)

    datasets, vocab = build_datasets(cfg.data)
    train_loader = DataLoader(datasets["train"], batch_size=t.batch_size,
                               shuffle=True, num_workers=t.num_workers)
    val_loader = DataLoader(datasets["val"], batch_size=t.batch_size,
                             num_workers=t.num_workers)

    # --- load frozen VAE ---
    vae_cfg = load_config(cfg.vae.config_path)
    vae = VAE(vocab.size, vocab.pad_id, vae_cfg).to(device)
    load_checkpoint(vae, cfg.vae.checkpoint_path, device)
    for p in vae.parameters():
        p.requires_grad = False
    vae.eval()

    diffusion = DiffusionPurifier(cfg).to(device)
    opt = build_optimizer(t.optimizer, diffusion.parameters(), t.learning_rate, t.weight_decay)
    sched = build_scheduler(t.lr_scheduler, opt, t.lr_patience, t.lr_factor, t.num_epochs)
    stopper = EarlyStopper(t.early_stopping_patience, mode="min")

    best_ckpt = os.path.join(t.checkpoint_dir, "diffusion_best.pt")
    best_val_loss = float("inf")

    for epoch in range(1, t.num_epochs + 1):
        diffusion.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"[diffusion] epoch {epoch}/{t.num_epochs}")
        for x, _ in pbar:
            x = x.to(device)
            with torch.no_grad():
                mu, logvar = vae.encoder(x)
                z0 = vae.reparameterize(mu, logvar)

            B = z0.size(0)
            step_t = torch.randint(0, diffusion.timesteps, (B,), device=device)
            z_t, noise = diffusion.q_sample(z0, step_t)

            opt.zero_grad()
            noise_pred = diffusion(z_t, step_t)
            loss = nn.functional.mse_loss(noise_pred, noise)
            loss.backward()
            if t.grad_clip_norm:
                nn.utils.clip_grad_norm_(diffusion.parameters(), t.grad_clip_norm)
            opt.step()

            running_loss += loss.item() * B
            pbar.set_postfix(noise_mse=loss.item())

        train_loss = running_loss / len(datasets["train"])
        val_loss = evaluate(diffusion, vae, val_loader, device)
        print_metrics(f"epoch {epoch}", {"train_noise_mse": train_loss, "val_noise_mse": val_loss})

        if sched is not None:
            if t.lr_scheduler == "reduce_on_plateau":
                sched.step(val_loss)
            else:
                sched.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(diffusion, best_ckpt)

        if epoch % cfg.logging.save_every_n_epochs == 0:
            save_checkpoint(diffusion, os.path.join(t.checkpoint_dir, f"diffusion_epoch{epoch}.pt"))

        if stopper.step(val_loss):
            print(f"[early stop] no improvement in {t.early_stopping_patience} epochs, stopping.")
            break

    print_metrics("diffusion training complete", {"best_val_noise_mse": best_val_loss})


if __name__ == "__main__":
    main()