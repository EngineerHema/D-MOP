"""
Train flow matching on clean token embeddings.
  python -u train_flow.py --config configs/flow_config.yaml
Checkpoint: ./checkpoints/flow_best.pt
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
from models_flow import OpcodeFlowPurifier
from utils import save_checkpoint, build_optimizer, EarlyStopper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flow_config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    t = cfg.training
    device = resolve_device(t.device)
    torch.manual_seed(t.seed)

    datasets, vocab = build_datasets(cfg.data)
    pad_id = vocab.pad_id

    model = OpcodeFlowPurifier(
        vocab_size=vocab.size,
        pad_id=pad_id,
        d_model=cfg.model.d_model,
        hidden=cfg.model.hidden,
        n_layers=cfg.model.n_layers,
    ).to(device)

    opt = build_optimizer("adamw", model.parameters(), t.learning_rate, t.weight_decay)
    stopper = EarlyStopper(t.early_stopping_patience, mode="min")
    best = float("inf")
    ckpt = os.path.join(t.checkpoint_dir, "flow_best.pt")
    os.makedirs(t.checkpoint_dir, exist_ok=True)

    def collate(batch):
        return torch.stack([b[0] for b in batch], dim=0)

    train_loader = DataLoader(
        datasets["train"], batch_size=t.batch_size, shuffle=True,
        num_workers=t.num_workers, collate_fn=collate,
    )
    val_loader = DataLoader(
        datasets["val"], batch_size=t.batch_size, shuffle=False,
        num_workers=2, collate_fn=collate,
    )

    for epoch in range(1, t.num_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for i, ids in enumerate(tqdm(train_loader, desc=f"[flow] {epoch}")):
            if i >= t.max_train_batches:
                break
            ids = ids.to(device)
            x0 = model.encode_tokens(ids)
            eps = torch.randn_like(x0)
            tvec = torch.rand(ids.size(0), device=device)
            tt = tvec[:, None, None]
            xt = (1.0 - tt) * x0 + tt * eps
            target = eps - x0
            pred = model.flow(xt, tvec)
            loss = F.mse_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip_norm)
            opt.step()
            total += loss.item()
            n += 1
        train_loss = total / max(n, 1)

        model.eval()
        vtotal, vn = 0.0, 0
        with torch.no_grad():
            for i, ids in enumerate(val_loader):
                if i >= t.max_val_batches:
                    break
                ids = ids.to(device)
                x0 = model.encode_tokens(ids)
                eps = torch.randn_like(x0)
                tvec = torch.rand(ids.size(0), device=device)
                tt = tvec[:, None, None]
                xt = (1.0 - tt) * x0 + tt * eps
                target = eps - x0
                pred = model.flow(xt, tvec)
                loss = F.mse_loss(pred, target)
                vtotal += loss.item()
                vn += 1
        val_loss = vtotal / max(vn, 1)
        print(f"=== epoch {epoch} train={train_loss:.4f} val={val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            save_checkpoint(model=model, optimizer=opt, epoch=epoch, path=ckpt, val_loss=val_loss)
            print(f"[best] val_loss={val_loss:.4f}")
        if epoch % int(cfg.logging.save_every_n_epochs) == 0:
            save_checkpoint(
                model=model, optimizer=opt, epoch=epoch,
                path=os.path.join(t.checkpoint_dir, f"flow_epoch{epoch}.pt"),
                val_loss=val_loss,
            )
        if stopper.step(val_loss):
            print("[early stop]")
            break


if __name__ == "__main__":
    main()