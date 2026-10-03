"""
Train BERT-style MLM on CLEAN opcodes only.
  python -u train_mlm.py --config configs/mlm_config.yaml
Checkpoint: ./checkpoints/mlm_best.pt
"""
from __future__ import annotations
import argparse
import json
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import build_datasets, Vocab
from models_mlm import OpcodeMLM
from utils import save_checkpoint, build_optimizer, EarlyStopper


def resolve_mask_id(vocab: Vocab, vocab_path: str) -> int:
    if "<MASK>" in vocab.tok2id:
        return vocab.tok2id["<MASK>"]
    # append and persist so train/eval share the same id
    mid = len(vocab.tok2id)
    vocab.tok2id["<MASK>"] = mid
    vocab.id2tok[mid] = "<MASK>"
    vocab.size = len(vocab.tok2id)
    with open(vocab_path, "w") as f:
        json.dump(vocab.tok2id, f, indent=2)
    print(f"[vocab] added <MASK> id={mid} -> {vocab_path}")
    return mid


def mask_batch(ids: torch.Tensor, pad_id: int, mask_id: int, mask_prob: float, vocab_size: int):
    labels = ids.clone()
    prob = torch.full(ids.shape, mask_prob, device=ids.device)
    prob = prob.masked_fill(ids.eq(pad_id), 0.0)
    mask = torch.bernoulli(prob).bool()
    labels = labels.masked_fill(~mask, -100)
    r = torch.rand(ids.shape, device=ids.device)
    out = ids.clone()
    out = torch.where(mask & (r < 0.8), torch.full_like(out, mask_id), out)
    rand_ids = torch.randint(0, vocab_size, ids.shape, device=ids.device)
    rand_ids = torch.where(rand_ids.eq(pad_id), torch.full_like(rand_ids, 1), rand_ids)
    out = torch.where(mask & (r >= 0.8) & (r < 0.9), rand_ids, out)
    return out, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mlm_config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    t = cfg.training
    device = resolve_device(t.device)
    torch.manual_seed(t.seed)

    datasets, vocab = build_datasets(cfg.data)
    pad_id = vocab.pad_id
    mask_id = resolve_mask_id(vocab, cfg.data.vocab_path)
    vocab_size = max(vocab.size, mask_id + 1)

    model = OpcodeMLM(
        vocab_size=vocab_size,
        pad_id=pad_id,
        mask_id=mask_id,
        d_model=cfg.model.d_model,
        nhead=cfg.model.nhead,
        num_layers=cfg.model.num_layers,
        dim_ff=cfg.model.dim_ff,
        dropout=cfg.model.dropout,
        max_seq_len=cfg.data.max_seq_len,
    ).to(device)

    opt = build_optimizer("adamw", model.parameters(), t.learning_rate, t.weight_decay)
    stopper = EarlyStopper(t.early_stopping_patience, mode="min")
    best = float("inf")
    ckpt = os.path.join(t.checkpoint_dir, "mlm_best.pt")
    os.makedirs(t.checkpoint_dir, exist_ok=True)

    def collate(batch):
        xs = torch.stack([b[0] for b in batch], dim=0)
        return xs

    train_loader = DataLoader(
        datasets["train"], batch_size=t.batch_size, shuffle=True,
        num_workers=t.num_workers, collate_fn=collate,
    )
    val_loader = DataLoader(
        datasets["val"], batch_size=t.batch_size, shuffle=False,
        num_workers=2, collate_fn=collate,
    )

    print(f"[mlm] vocab={vocab_size} mask_id={mask_id} pad_id={pad_id}")

    for epoch in range(1, t.num_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for i, ids in enumerate(tqdm(train_loader, desc=f"[mlm] {epoch}")):
            if i >= t.max_train_batches:
                break
            ids = ids.to(device)
            corrupted, labels = mask_batch(ids, pad_id, mask_id, t.mask_prob, vocab_size)
            logits = model(corrupted)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
            )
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
                corrupted, labels = mask_batch(ids, pad_id, mask_id, t.mask_prob, vocab_size)
                logits = model(corrupted)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
                )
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
                path=os.path.join(t.checkpoint_dir, f"mlm_epoch{epoch}.pt"),
                val_loss=val_loss,
            )
        if stopper.step(val_loss):
            print("[early stop]")
            break


if __name__ == "__main__":
    main()