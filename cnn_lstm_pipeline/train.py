"""Train the CNN-LSTM opcode classifier.

Usage:
    python train.py --config configs/config.yaml
"""

import os
import csv
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import Config
from src.data_index import build_sample_index, stratified_split
from src.vocab import build_vocab, save_vocab, load_vocab
from src.dataset import OpcodeDataset, collate_fn
from src.model import CNNLSTMClassifier
from src.metrics import compute_metrics, save_checkpoint


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_cfg == "cuda" and not torch.cuda.is_available():
        print("[warn] cuda requested but not available -- falling back to cpu")
        return torch.device("cpu")
    return torch.device(device_cfg)


def build_optimizer(cfg, model):
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.learning_rate,
                                weight_decay=cfg.weight_decay, momentum=0.9)
    raise ValueError(f"unknown optimizer: {cfg.optimizer}")


def build_scheduler(cfg, optimizer):
    if cfg.lr_scheduler == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=cfg.lr_factor, patience=cfg.lr_patience
        )
    if cfg.lr_scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.num_epochs)
    return None


def run_epoch(model, loader, criterion, optimizer, device, grad_clip_norm, train: bool, log_every: int):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        pbar = tqdm(loader, desc="train" if train else "eval", leave=False)
        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)

            if train:
                optimizer.zero_grad()

            logits = model(input_ids)
            loss = criterion(logits, labels)

            if train:
                loss.backward()
                if grad_clip_norm:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            total_loss += loss.item() * input_ids.size(0)
            probs = torch.softmax(logits, dim=1)[:, 1]  # P(malicious)
            preds = torch.argmax(logits, dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.detach().cpu().tolist())

            if train and log_every and step % log_every == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics["loss"] = avg_loss
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    set_seed(cfg.training.seed)
    device = resolve_device(cfg.training.device)
    print(f"[info] using device: {device}")

    os.makedirs(cfg.training.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.training.log_dir, exist_ok=True)

    # ---- Data ----
    samples = build_sample_index(cfg.data.manifest_paths, cfg.data.opcode_dirs, cfg.data.min_seq_len)
    if not samples:
        raise RuntimeError("No usable samples found -- check manifest_paths / opcode_dirs in the config.")

    train_samples, val_samples, test_samples = stratified_split(
        samples, cfg.data.train_split, cfg.data.val_split, cfg.data.test_split, cfg.data.split_seed
    )

    if os.path.exists(cfg.data.vocab_path):
        print(f"[info] loading existing vocab from {cfg.data.vocab_path}")
        vocab = load_vocab(cfg.data.vocab_path)
    else:
        print("[info] building vocab from training samples...")
        sha_to_path = {s.sha256: s.opcode_path for s in train_samples}
        vocab = build_vocab(sha_to_path)
        save_vocab(vocab, cfg.data.vocab_path)
    print(f"[info] vocab size: {len(vocab)}")
    cfg.model.vocab_size = len(vocab)

    train_ds = OpcodeDataset(train_samples, vocab, cfg.data.max_seq_len)
    val_ds = OpcodeDataset(val_samples, vocab, cfg.data.max_seq_len)
    test_ds = OpcodeDataset(test_samples, vocab, cfg.data.max_seq_len)

    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size, shuffle=True,
                               num_workers=cfg.training.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size, shuffle=False,
                             num_workers=cfg.training.num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size, shuffle=False,
                              num_workers=cfg.training.num_workers, collate_fn=collate_fn)

    # ---- Model / loss / optimizer ----
    model = CNNLSTMClassifier(cfg.model).to(device)
    print(f"[info] model params: {sum(p.numel() for p in model.parameters()):,}")

    if cfg.training.class_weighted_loss:
        n_benign = sum(1 for s in train_samples if s.label == 0)
        n_malicious = sum(1 for s in train_samples if s.label == 1)
        total = n_benign + n_malicious
        weights = torch.tensor([total / (2 * n_benign), total / (2 * n_malicious)], dtype=torch.float32)
        print(f"[info] class weights (benign, malicious): {weights.tolist()}")
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(cfg.training, model)
    scheduler = build_scheduler(cfg.training, optimizer)

    # ---- Training loop ----
    log_path = os.path.join(cfg.training.log_dir, "training_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "train_loss", "train_acc", "train_f1",
            "val_loss", "val_acc", "val_precision", "val_recall", "val_f1", "val_auc", "lr"
        ])

    best_metric_value = -float("inf")
    epochs_without_improvement = 0
    metric_key = cfg.training.early_stopping_metric.replace("val_", "")

    for epoch in range(1, cfg.training.num_epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device,
                                   cfg.training.grad_clip_norm, train=True,
                                   log_every=cfg.logging.log_every_n_steps)
        val_metrics = run_epoch(model, val_loader, criterion, optimizer, device,
                                 cfg.training.grad_clip_norm, train=False, log_every=0)

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"[epoch {epoch}/{cfg.training.num_epochs}] "
              f"train_loss={train_metrics['loss']:.4f} train_f1={train_metrics['f1']:.4f} | "
              f"val_loss={val_metrics['loss']:.4f} val_f1={val_metrics['f1']:.4f} "
              f"val_auc={val_metrics['auc']:.4f} lr={current_lr:.6f}")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, train_metrics["loss"], train_metrics["accuracy"], train_metrics["f1"],
                val_metrics["loss"], val_metrics["accuracy"], val_metrics["precision"],
                val_metrics["recall"], val_metrics["f1"], val_metrics["auc"], current_lr,
            ])

        if scheduler is not None:
            if cfg.training.lr_scheduler == "reduce_on_plateau":
                scheduler.step(val_metrics[metric_key] if metric_key != "loss" else -val_metrics["loss"])
            else:
                scheduler.step()

        current_metric = -val_metrics["loss"] if metric_key == "loss" else val_metrics[metric_key]
        if current_metric > best_metric_value:
            best_metric_value = current_metric
            epochs_without_improvement = 0
            save_checkpoint(os.path.join(cfg.training.checkpoint_dir, "best.pt"),
                             model, optimizer, epoch, best_metric_value, cfg.model.vocab_size)
            print(f"  -> new best ({cfg.training.early_stopping_metric}={best_metric_value:.4f}), checkpoint saved")
        else:
            epochs_without_improvement += 1

        if epoch % cfg.logging.save_every_n_epochs == 0:
            save_checkpoint(os.path.join(cfg.training.checkpoint_dir, f"epoch_{epoch}.pt"),
                             model, optimizer, epoch, current_metric, cfg.model.vocab_size)

        if epochs_without_improvement >= cfg.training.early_stopping_patience:
            print(f"[info] early stopping at epoch {epoch} "
                  f"(no improvement in {cfg.training.early_stopping_patience} epochs)")
            break

    print(f"\n[info] training complete. best {cfg.training.early_stopping_metric} = {best_metric_value:.4f}")
    print(f"[info] best checkpoint: {os.path.join(cfg.training.checkpoint_dir, 'best.pt')}")
    print(f"[info] training log: {log_path}")
    print(f"[info] run evaluate.py against the held-out test set ({len(test_samples)} samples) when ready.")


if __name__ == "__main__":
    main()
