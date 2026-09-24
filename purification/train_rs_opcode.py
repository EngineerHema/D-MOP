"""
Train an opcode-level randomized-ablation smoothed classifier.

Inspired by:
  Gibert et al. 2023  arXiv:2308.08906  (byte ablation RS on PE)
  Gibert et al. 2024  arXiv:2402.15267  (chunk / de-randomized smoothing)

Adaptation: ablate OPCODE tokens (replace with PAD), not PE bytes.

Usage:
    python -u train_rs_opcode.py --config configs/rs_opcode_config.yaml

Checkpoint:
    ./checkpoints/rs_opcode_best.pt
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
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
from rs_opcode import ablate_opcodes

try:
    from hf_stream import ShardLocalBatchSampler, ShardLocalEvalBatchSampler
except ImportError:
    ShardLocalBatchSampler = ShardLocalEvalBatchSampler = None


def add_source_dir(source_dir):
    source_dir = os.path.abspath(os.path.expanduser(source_dir))
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)


def import_class(dotted):
    mod, name = dotted.rsplit(".", 1)
    return getattr(importlib.import_module(mod), name)


def build_classifier_model(cfg, vocab, device):
    c = cfg.classifier
    if c.get("source_dir"):
        add_source_dir(c.source_dir)
    cls_cfg = load_config(c.config_path)
    ClassifierClass = import_class(c.model_class)
    from config import ModelConfig

    section = cls_cfg.model
    kwargs = dict(section.items()) if hasattr(section, "items") else dict(section)
    kwargs["vocab_size"] = vocab.size
    model = ClassifierClass(ModelConfig(**kwargs)).to(device)

    init_ck = c.get("init_checkpoint")
    if init_ck and os.path.isfile(init_ck):
        ck = torch.load(init_ck, map_location=device)
        state = ck.get("model_state_dict", ck)
        model.load_state_dict(state, strict=False)
        print(f"[init] warm-start from {init_ck}")
    return model


def get_labels(dataset):
    rows = getattr(dataset, "samples", None) or getattr(dataset, "indexed", None)
    return [lab for _, lab, _ in rows]


@torch.no_grad()
def evaluate(model, loader, device, pad_id, ablation_prob, use_amp, max_batches, desc="val"):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    crit = nn.CrossEntropyLoss()
    amp = use_amp and device.type == "cuda"
    n_batches = 0
    for step, (x, y) in enumerate(tqdm(loader, desc=desc)):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x_ab = ablate_opcodes(x, pad_id, ablation_prob)
        with autocast(device.type, enabled=amp):
            logits = model(x_ab)
            loss = crit(logits, y)
        pred = logits.argmax(dim=-1)
        correct += (pred == y).sum().item()
        total += y.numel()
        loss_sum += loss.item() * y.size(0)
        n_batches += 1
    return loss_sum / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rs_opcode_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    t = cfg.training
    device = resolve_device(t.device)
    torch.manual_seed(t.seed)

    use_amp = bool(t.get("use_amp", True)) and device.type == "cuda"
    scaler = GradScaler(device.type, enabled=use_amp)
    p_ablate = float(t.ablation_prob)
    max_train = int(t.get("max_train_batches", 2000))
    max_val = int(t.get("max_val_batches", 50))
    best_name = t.get("best_checkpoint_name", "rs_opcode_best.pt")

    print("=" * 70)
    print(" Opcode Randomized Ablation Smoothing")
    print(f" ablation_prob={p_ablate}  ckpt={best_name}")
    print(" Train on CLEAN data + synthetic ablation (not BMOP targets)")
    print("=" * 70)

    datasets, vocab = build_datasets(cfg.data)
    pad_id = vocab.pad_id
    train_labels = get_labels(datasets["train"])
    counts = Counter(train_labels)
    print(f"[balance] {dict(counts)}")
    inv = {lab: 1.0 / c for lab, c in counts.items()}
    sample_w = [inv[lab] for lab in train_labels]

    num_workers = int(t.num_workers)
    kw = dict(
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    if cfg.data.get("use_hf_streaming") and ShardLocalBatchSampler is not None:
        sif = int(cfg.data.get("shards_in_flight", 2))
        train_loader = DataLoader(
            datasets["train"],
            batch_sampler=ShardLocalBatchSampler(
                datasets["train"].indexed,
                sample_w,
                batch_size=t.batch_size,
                shards_in_flight=sif,
            ),
            **kw,
        )
        val_loader = DataLoader(
            datasets["val"],
            batch_sampler=ShardLocalEvalBatchSampler(
                datasets["val"].indexed,
                batch_size=t.batch_size,
                shards_in_flight=sif,
            ),
            **kw,
        )
    else:
        n = max_train * t.batch_size
        train_loader = DataLoader(
            datasets["train"],
            batch_size=t.batch_size,
            sampler=WeightedRandomSampler(sample_w, n, replacement=True),
            **kw,
        )
        val_loader = DataLoader(
            datasets["val"], batch_size=t.batch_size, shuffle=False, **kw
        )

    model = build_classifier_model(cfg, vocab, device)
    cw = t.get("class_weights")
    weight = torch.tensor(cw, dtype=torch.float32, device=device) if cw else None
    crit = nn.CrossEntropyLoss(weight=weight)

    opt = build_optimizer(t.optimizer, model.parameters(), t.learning_rate, t.weight_decay)
    sched = build_scheduler(t.lr_scheduler, opt, t.lr_patience, t.lr_factor, t.num_epochs)
    stopper = EarlyStopper(t.early_stopping_patience, mode="max")

    os.makedirs(t.checkpoint_dir, exist_ok=True)
    best_path = os.path.join(t.checkpoint_dir, best_name)
    best_acc = -1.0
    writer = SummaryWriter(log_dir=os.path.join(t.log_dir, "rs_opcode_tb"))

    start_epoch = 1
    if os.path.isfile(best_path):
        try:
            model, opt, ep, _, acc = load_checkpoint(model, opt, best_path, device)
            start_epoch = ep + 1
            if acc is not None:
                best_acc = acc
            print(f"[resume] from epoch {ep}")
        except Exception as e:
            print(f"[resume] skip: {e}")

    for epoch in range(start_epoch, t.num_epochs + 1):
        model.train()
        run_loss = run_correct = run_n = 0
        pbar = tqdm(train_loader, desc=f"[rs] {epoch}/{t.num_epochs}")
        for step, (x, y) in enumerate(pbar):
            if step >= max_train:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x_ab = ablate_opcodes(x, pad_id, p_ablate)

            opt.zero_grad(set_to_none=True)
            with autocast(device.type, enabled=use_amp):
                logits = model(x_ab)
                loss = crit(logits, y)
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            if t.grad_clip_norm:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip_norm)
            scaler.step(opt)
            scaler.update()

            pred = logits.argmax(dim=-1)
            run_loss += loss.item() * y.size(0)
            run_correct += (pred == y).sum().item()
            run_n += y.size(0)
            pbar.set_postfix(loss=loss.item(), acc=run_correct / max(run_n, 1))

        train_loss = run_loss / max(run_n, 1)
        train_acc = run_correct / max(run_n, 1)
        val_loss, val_acc = evaluate(
            model, val_loader, device, pad_id, p_ablate, use_amp, max_val, f"[val] {epoch}"
        )
        print_metrics(
            f"epoch {epoch}",
            {
                "train_loss": train_loss,
                "train_acc_ablated": train_acc,
                "val_loss": val_loss,
                "val_acc_ablated": val_acc,
            },
        )
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("acc/val", val_acc, epoch)
        writer.flush()

        if sched is not None:
            if t.lr_scheduler == "reduce_on_plateau":
                sched.step(val_loss)
            else:
                sched.step()

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(
                model=model,
                optimizer=opt,
                epoch=epoch,
                path=best_path,
                val_loss=val_loss,
                val_acc=val_acc,
            )
            print(f"[best] {best_name} val_acc={val_acc:.4f}")

        if epoch % int(cfg.logging.save_every_n_epochs) == 0:
            save_checkpoint(
                model=model,
                optimizer=opt,
                epoch=epoch,
                path=os.path.join(
                    t.checkpoint_dir, f"{t.epoch_checkpoint_prefix}{epoch}.pt"
                ),
                val_loss=val_loss,
                val_acc=val_acc,
            )

        if stopper.step(val_acc):
            print(f"[early stop] patience={t.early_stopping_patience}")
            break

    writer.close()
    print_metrics("done", {"best_val_acc_ablated": best_acc, "ckpt": best_path})


if __name__ == "__main__":
    main()