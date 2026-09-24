"""
Train masked discrete diffusion purifier on CLEAN opcode sequences only.

Usage:
    python -u train_discrete_diff.py --config configs/discrete_diff_config.yaml

Checkpoint:
    ./checkpoints/discrete_diff_best.pt
    (does NOT write diffusion_best.pt)

Do NOT train on BMOP / GA / RL attacked files as targets.
Attacked data is for evaluation only (inference).
"""

from __future__ import annotations

import argparse
import os
from collections import Counter

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import build_datasets
from utils import (
    EarlyStopper,
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    print_metrics,
    save_checkpoint,
)
from hf_stream import ShardLocalBatchSampler, ShardLocalEvalBatchSampler
from models_discrete_diff import MaskedDiscreteDiffusion

MAX_TRAIN_BATCHES_DEFAULT = 1000000
MAX_VAL_BATCHES_DEFAULT = 100


def get_dataset_labels(dataset):
    rows = getattr(dataset, "samples", None)
    if rows is None:
        rows = getattr(dataset, "indexed", None)
    if rows is None:
        raise AttributeError(f"{type(dataset).__name__} missing samples/indexed")
    return [label for _, label, _ in rows]


def token_acc_on_masked(logits, target, mask, pad_id):
    pred = logits.argmax(dim=-1)
    active = mask & (target != pad_id)
    if active.sum() == 0:
        return 0.0
    return ((pred == target) & active).sum().item() / active.sum().item()


@torch.no_grad()
def evaluate(model, loader, device, pad_id, use_amp, max_batches, desc="val"):
    model.eval()
    total_loss = total_acc = 0.0
    n = 0
    amp = use_amp and device.type == "cuda"
    total = min(len(loader), max_batches) if max_batches else len(loader)
    pbar = tqdm(loader, total=total, desc=desc)
    for step, (x, label) in enumerate(pbar):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        B = x.size(0)
        t = torch.randint(0, model.num_timesteps, (B,), device=device)
        x_t, mask = model.forward_corrupt(x, t)
        pad_mask = x == pad_id
        with autocast(device.type, enabled=amp):
            logits = model(x_t, t, key_padding_mask=pad_mask)
        loss = model.loss_on_masked(logits.float(), x, mask, pad_id)
        acc = token_acc_on_masked(logits, x, mask, pad_id)
        total_loss += loss.item() * B
        total_acc += acc * B
        n += B
        pbar.set_postfix(loss=total_loss / max(n, 1), acc=total_acc / max(n, 1))
    return total_loss / max(n, 1), total_acc / max(n, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/discrete_diff_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    tcfg = cfg.training
    device = resolve_device(tcfg.device)
    torch.manual_seed(tcfg.seed)

    use_amp = bool(tcfg.get("use_amp", True)) and device.type == "cuda"
    scaler = GradScaler(device.type, enabled=use_amp)

    max_train = int(tcfg.get("max_train_batches", MAX_TRAIN_BATCHES_DEFAULT))
    max_val = int(tcfg.get("max_val_batches", MAX_VAL_BATCHES_DEFAULT))
    best_name = tcfg.get("best_checkpoint_name", "discrete_diff_best.pt")
    epoch_prefix = tcfg.get("epoch_checkpoint_prefix", "discrete_diff_epoch")

    recon_w = tcfg.get("recon_class_weights", None)
    class_weights = (
        torch.tensor(recon_w, dtype=torch.float32, device=device) if recon_w else None
    )

    print("=" * 70)
    print(" Masked Discrete Diffusion — CLEAN DATA ONLY")
    print(" Do NOT use BMOP/GA/RL attacked sequences as training targets.")
    print(f" Checkpoint: {best_name}")
    print("=" * 70)

    datasets, vocab = build_datasets(cfg.data)
    train_labels = get_dataset_labels(datasets["train"])
    counts = Counter(train_labels)
    print(f"[balance] {dict(counts)}")
    cw = {lab: 1.0 / c for lab, c in counts.items()}
    sample_weights = [cw[lab] for lab in train_labels]

    # MASK token = vocab_size (extra id beyond normal tokens)
    mask_id = vocab.size
    pad_id = vocab.pad_id

    num_workers = int(tcfg.num_workers)
    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    if cfg.data.get("use_hf_streaming", False):
        sif = int(cfg.data.get("shards_in_flight", 2))
        train_loader = DataLoader(
            datasets["train"],
            batch_sampler=ShardLocalBatchSampler(
                datasets["train"].indexed,
                sample_weights,
                batch_size=tcfg.batch_size,
                shards_in_flight=sif,
            ),
            **loader_kwargs,
        )
        val_loader = DataLoader(
            datasets["val"],
            batch_sampler=ShardLocalEvalBatchSampler(
                datasets["val"].indexed,
                batch_size=tcfg.batch_size,
                shards_in_flight=sif,
            ),
            **loader_kwargs,
        )
    else:
        n_samp = max_train * tcfg.batch_size
        train_loader = DataLoader(
            datasets["train"],
            batch_size=tcfg.batch_size,
            sampler=WeightedRandomSampler(sample_weights, n_samp, replacement=True),
            **loader_kwargs,
        )
        val_loader = DataLoader(
            datasets["val"], batch_size=tcfg.batch_size, **loader_kwargs
        )

    model = MaskedDiscreteDiffusion(vocab.size, pad_id, mask_id, cfg).to(device)
    print(
        f"[model] T={model.num_timesteps} d_model={cfg.model.d_model} "
        f"layers={cfg.model.num_layers} mask_id={mask_id}"
    )

    opt = build_optimizer(
        tcfg.optimizer, model.parameters(), tcfg.learning_rate, tcfg.weight_decay
    )
    sched = build_scheduler(
        tcfg.lr_scheduler, opt, tcfg.lr_patience, tcfg.lr_factor, tcfg.num_epochs
    )
    stopper = EarlyStopper(tcfg.early_stopping_patience, mode="max")

    os.makedirs(tcfg.checkpoint_dir, exist_ok=True)
    best_ckpt = os.path.join(tcfg.checkpoint_dir, best_name)
    best_acc = -1.0
    writer = SummaryWriter(log_dir=os.path.join(tcfg.log_dir, "discrete_diff_tb"))

    start_epoch = 1
    if os.path.isfile(best_ckpt):
        try:
            model, opt, saved_epoch, _, saved_acc = load_checkpoint(
                model, opt, best_ckpt, device
            )
            start_epoch = saved_epoch + 1
            if saved_acc is not None:
                best_acc = saved_acc
            print(f"[resume] epoch {saved_epoch} -> {start_epoch}")
        except Exception as e:
            print(f"[resume] failed: {e}")

    for epoch in range(start_epoch, tcfg.num_epochs + 1):
        model.train()
        running_loss = running_acc = 0.0
        running_n = 0
        pbar = tqdm(train_loader, desc=f"[disc-diff] {epoch}/{tcfg.num_epochs}")
        for step, (x, label) in enumerate(pbar):
            if step >= max_train:
                break
            x = x.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            B = x.size(0)
            t = torch.randint(0, model.num_timesteps, (B,), device=device)
            x_t, mask = model.forward_corrupt(x, t)
            pad_mask = x == pad_id

            opt.zero_grad(set_to_none=True)
            with autocast(device.type, enabled=use_amp):
                logits = model(x_t, t, key_padding_mask=pad_mask)
            loss = model.loss_on_masked(
                logits.float(), x, mask, pad_id, class_weights, label
            )
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            if tcfg.grad_clip_norm:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip_norm)
            scaler.step(opt)
            scaler.update()

            acc = token_acc_on_masked(logits, x, mask, pad_id)
            running_loss += loss.item() * B
            running_acc += acc * B
            running_n += B
            pbar.set_postfix(loss=loss.item(), acc=acc)

        train_loss = running_loss / max(running_n, 1)
        train_acc = running_acc / max(running_n, 1)
        val_loss, val_acc = evaluate(
            model, val_loader, device, pad_id, use_amp, max_val, desc=f"[val] {epoch}"
        )

        print_metrics(
            f"epoch {epoch}",
            {
                "train_loss": train_loss,
                "train_mask_token_acc": train_acc,
                "val_loss": val_loss,
                "val_mask_token_acc": val_acc,
            },
        )
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("acc/train_mask", train_acc, epoch)
        writer.add_scalar("acc/val_mask", val_acc, epoch)
        writer.flush()

        if sched is not None:
            if tcfg.lr_scheduler == "reduce_on_plateau":
                sched.step(val_loss)
            else:
                sched.step()

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(
                model=model,
                optimizer=opt,
                epoch=epoch,
                path=best_ckpt,
                val_loss=val_loss,
                val_acc=val_acc,
            )
            print(f"[best] {best_name} val_mask_acc={val_acc:.6f}")

        if epoch % int(cfg.logging.save_every_n_epochs) == 0:
            save_checkpoint(
                model=model,
                optimizer=opt,
                epoch=epoch,
                path=os.path.join(
                    tcfg.checkpoint_dir, f"{epoch_prefix}{epoch}.pt"
                ),
                val_loss=val_loss,
                val_acc=val_acc,
            )

        if stopper.step(val_acc):
            print(f"[early stop] patience={tcfg.early_stopping_patience}")
            break

    writer.close()
    print_metrics("done", {"best_val_mask_token_acc": best_acc, "ckpt": best_ckpt})


if __name__ == "__main__":
    main()