"""
Train clean-only causal opcode LM for anomaly localization.

Usage:
  python -u train_localizer.py --config configs/localizer_config.yaml

Checkpoint: checkpoints/localizer_best.pt  (not diffusion_best / vae_best)
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import build_datasets
from models_localizer import CausalOpcodeLM
from utils import save_checkpoint, load_checkpoint, build_optimizer, EarlyStopper


def causal_lm_loss(logits, targets, pad_id):
    # logits (B,T,V) predict next token; targets = x
    if targets.size(1) < 2:
        return logits.new_zeros(())
    # predict targets[:, 1:] from logits[:, :-1]
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        targets[:, 1:].reshape(-1),
        ignore_index=pad_id,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/localizer_config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg.training.get("device", "cuda"))
    t = cfg.training

    datasets, vocab = build_datasets(cfg.data)
    train_ds, val_ds = datasets["train"], datasets["val"]
    pad_id = vocab.pad_id

    train_loader = DataLoader(
        train_ds,
        batch_size=int(t.batch_size),
        shuffle=True,
        num_workers=int(t.get("num_workers", 2)),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(t.batch_size),
        shuffle=False,
        num_workers=int(t.get("num_workers", 2)),
    )

    m = cfg.model
    model = CausalOpcodeLM(
        vocab_size=vocab.size,
        pad_id=pad_id,
        d_model=int(m.get("d_model", 256)),
        nhead=int(m.get("nhead", 8)),
        num_layers=int(m.get("num_layers", 4)),
        ffn_dim=int(m.get("ffn_dim", 1024)),
        dropout=float(m.get("dropout", 0.1)),
        max_seq_len=int(cfg.data.max_seq_len),
    ).to(device)

    opt = build_optimizer(
        t.get("optimizer", "adamw"),
        model.parameters(),
        lr=float(t.learning_rate),
        weight_decay=float(t.get("weight_decay", 0.01)),
    )
    stopper = EarlyStopper(int(t.get("early_stopping_patience", 8)), mode="min")
    best_path = os.path.join(t.checkpoint_dir, "localizer_best.pt")
    os.makedirs(t.checkpoint_dir, exist_ok=True)

    max_train_batches = int(t.get("max_train_batches", 2000))
    max_val_batches = int(t.get("max_val_batches", 100))
    best_val = float("inf")

    print(
        f"[localizer] vocab={vocab.size} d={m.get('d_model', 256)} "
        f"layers={m.get('num_layers', 4)} clean-only LM",
        flush=True,
    )

    for epoch in range(1, int(t.num_epochs) + 1):
        model.train()
        total, n = 0.0, 0
        pbar = tqdm(train_loader, total=min(len(train_loader), max_train_batches),
                    desc=f"[lm] {epoch}")
        for bi, batch in enumerate(pbar):
            if bi >= max_train_batches:
                break
            if isinstance(batch, (list, tuple)):
                x = batch[0].to(device)
            elif isinstance(batch, dict):
                x = batch["input_ids"].to(device)
            else:
                x = batch.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = causal_lm_loss(logits, x, pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(t.get("grad_clip_norm", 1.0)))
            opt.step()
            total += loss.item()
            n += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        model.eval()
        vtotal, vn = 0.0, 0
        with torch.no_grad():
            for bi, batch in enumerate(val_loader):
                if bi >= max_val_batches:
                    break
                if isinstance(batch, (list, tuple)):
                    x = batch[0].to(device)
                elif isinstance(batch, dict):
                    x = batch["input_ids"].to(device)
                else:
                    x = batch.to(device)
                logits = model(x)
                loss = causal_lm_loss(logits, x, pad_id)
                vtotal += loss.item()
                vn += 1
        val_loss = vtotal / max(vn, 1)
        train_loss = total / max(n, 1)
        print(f"=== epoch {epoch} train={train_loss:.4f} val={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(
                model=model, optimizer=opt, epoch=epoch, path=best_path,
                val_loss=val_loss, val_acc=None,
            )
            print(f"[best] val_loss={val_loss:.4f}")
        if stopper.step(val_loss):
            print("[early stop]")
            break

    print(f"[done] best_val={best_val:.4f} path={best_path}")


if __name__ == "__main__":
    main()