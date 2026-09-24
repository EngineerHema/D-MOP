"""
Train Denoising Autoencoder (DAE) for opcode purification.

Usage:
    python -u train_dae.py --config configs/dae_config.yaml

Should you train on attacked / perturbed malicious samples?
--------------------------------------------------------------------
DEFAULT: NO. Train on CLEAN sequences only + synthetic discrete noise.

Why:
  - The purifier must learn the clean manifold and project attacks onto it.
  - Using BMOP/GA attacked sequences as reconstruction *targets* teaches the
    model to reproduce the evasion, not remove it.
  - Attack-specific supervised pairs overfit one family and hurt transfer.

Optional later (not in this script):
  - Paired (x_attacked, x_clean) same sha256: encode(attacked) -> CE(clean)
  - Small auxiliary weight only; majority of training stays clean+noise.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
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
from inference import build_classifier
from hf_stream import ShardLocalBatchSampler, ShardLocalEvalBatchSampler
from models_dae import DAE

CLASSES = (0, 1)
MAX_TRAIN_BATCHES = 100000
VAL_TF_MAX_BATCHES = 50
VAL_FR_MAX_BATCHES = 30
TEST_FR_MAX_BATCHES = 50


def get_dataset_labels(dataset):
    rows = getattr(dataset, "samples", None)
    if rows is None:
        rows = getattr(dataset, "indexed", None)
    if rows is None:
        raise AttributeError(f"{type(dataset).__name__} has neither .samples nor .indexed")
    return [label for _, label, _ in rows]


def accumulate_by_class(correct, total, is_correct, class_of):
    for c in CLASSES:
        m = class_of(c)
        n_c = m.sum().item()
        if n_c:
            correct[c] += (is_correct & m).sum().item()
            total[c] += n_c


def recon_loss(logits, target_ids, pad_id, recon_class_weights=None, labels=None):
    recon_flat = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_ids.reshape(-1),
        ignore_index=pad_id,
        reduction="none",
    )
    B, T = target_ids.shape
    mask = (target_ids != pad_id).float()
    per = (recon_flat.view(B, T) * mask).sum(1) / mask.sum(1).clamp(min=1.0)
    if recon_class_weights is not None and labels is not None:
        return (per * recon_class_weights[labels]).mean()
    return per.mean()


def token_accuracy(logits, target_ids, pad_id):
    preds = logits.argmax(dim=-1)
    mask = target_ids != pad_id
    return ((preds == target_ids) & mask).sum().item() / max(mask.sum().item(), 1)


def corrupt_sequence(x, pad_id, unk_id, vocab_size, input_noise_prob, random_swap_prob):
    if input_noise_prob <= 0.0 and random_swap_prob <= 0.0:
        return x
    out = x.clone()
    non_pad = x != pad_id
    if input_noise_prob > 0.0:
        m = (torch.rand_like(x, dtype=torch.float) < input_noise_prob) & non_pad
        out[m] = unk_id
    if random_swap_prob > 0.0:
        m = (torch.rand_like(x, dtype=torch.float) < random_swap_prob) & non_pad
        rnd = torch.randint(0, vocab_size, x.shape, device=x.device)
        rnd = torch.where(rnd == pad_id, torch.full_like(rnd, unk_id), rnd)
        out[m] = rnd[m]
    return out


@torch.no_grad()
def classifier_forward_from_hard_ids(classifier, hard_ids):
    embeds = classifier.embedding(hard_ids)
    x = embeds.transpose(1, 2)
    branch_outputs = [classifier.conv_activation(conv(x)) for conv in classifier.conv_branches]
    x = classifier.conv_dropout(torch.cat(branch_outputs, dim=1)).transpose(1, 2)
    _, (h_n, _) = classifier.lstm(x)
    final_hidden = (
        torch.cat([h_n[-2], h_n[-1]], dim=1) if classifier.lstm.bidirectional else h_n[-1]
    )
    return classifier.classifier(final_hidden)


@torch.no_grad()
def evaluate(model, loader, device, pad_id, use_amp=False, teacher_forcing_ratio=0.0,
             max_batches=None, desc="val"):
    model.eval()
    total_loss = total_acc = 0.0
    n = 0
    amp_enabled = use_amp and device.type == "cuda"
    total = len(loader) if max_batches is None else min(len(loader), max_batches)
    pbar = tqdm(loader, total=total, desc=desc)
    for step, (x, label) in enumerate(pbar):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        with autocast(device.type, enabled=amp_enabled):
            logits, _ = model(x, teacher_forcing_ratio=teacher_forcing_ratio)
        loss = recon_loss(logits.float(), x, pad_id)
        total_loss += loss.item() * x.size(0)
        total_acc += token_accuracy(logits, x, pad_id) * x.size(0)
        n += x.size(0)
        pbar.set_postfix(loss=total_loss / max(n, 1), tok_acc=total_acc / max(n, 1))
    return total_loss / max(n, 1), total_acc / max(n, 1)


@torch.no_grad()
def run_probe(model, classifier, probe_loader, device, pad_id, use_amp, epoch, writer):
    model.eval()
    total_acc = 0.0
    n = 0
    cls_correct = [0, 0]
    cls_total = [0, 0]
    amp_enabled = use_amp and device.type == "cuda"
    for x, label in probe_loader:
        x = x.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        with autocast(device.type, enabled=amp_enabled):
            logits, _ = model(x, teacher_forcing_ratio=0.0)
            hard_ids = logits.argmax(dim=-1)
            if classifier is not None:
                pred = classifier_forward_from_hard_ids(classifier, hard_ids).argmax(dim=1)
                accumulate_by_class(
                    cls_correct, cls_total, pred == label, lambda c: label == c
                )
        total_acc += token_accuracy(logits, x, pad_id) * x.size(0)
        n += x.size(0)
    tok = total_acc / max(n, 1)
    print(f"\n[probe] epoch {epoch} | free-run tok_acc = {tok:.4f}")
    if classifier is not None and sum(cls_total) > 0:
        acc_b = cls_correct[0] / max(cls_total[0], 1)
        acc_m = cls_correct[1] / max(cls_total[1], 1)
        print(f"[probe] classifier on RECON: B={acc_b:.3f} M={acc_m:.3f}")
        writer.add_scalar("probe/tok_acc", tok, epoch)
        writer.add_scalar("probe/cls_acc_benign", acc_b, epoch)
        writer.add_scalar("probe/cls_acc_malicious", acc_m, epoch)
        return tok, acc_b, acc_m
    return tok, None, None


@torch.no_grad()
def run_diagnostic(model, loader, device, pad_id, use_amp, epoch, log_dir, n_samples=100):
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    collected = 0
    pos_correct = defaultdict(int)
    pos_total = defaultdict(int)
    prefix_lens = []
    for x, _label in loader:
        if collected >= n_samples:
            break
        x = x.to(device, non_blocking=True)
        with autocast(device.type, enabled=amp_enabled):
            logits, _ = model(x, teacher_forcing_ratio=0.0)
            preds = logits.argmax(dim=-1)
        for b in range(x.size(0)):
            if collected >= n_samples:
                break
            true_clean = [t for t in x[b].cpu().tolist() if t != pad_id]
            pred_clean = preds[b].cpu().tolist()[: len(true_clean)]
            if not true_clean:
                continue
            first_err = len(true_clean)
            for i, (t, p) in enumerate(zip(true_clean, pred_clean)):
                pos_total[i] += 1
                if t == p:
                    pos_correct[i] += 1
                elif first_err == len(true_clean):
                    first_err = i
            prefix_lens.append(first_err)
            collected += 1
    overall = sum(pos_correct.values()) / max(sum(pos_total.values()), 1)
    mean_p = float(np.mean(prefix_lens)) if prefix_lens else 0.0
    med_p = float(np.median(prefix_lens)) if prefix_lens else 0.0
    out_dir = Path(log_dir) / "diagnostics_dae"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"diag_epoch{epoch}.json", "w") as f:
        json.dump(
            {
                "epoch": epoch,
                "n": collected,
                "tok_acc": overall,
                "mean_prefix": mean_p,
                "median_prefix": med_p,
            },
            f,
            indent=2,
        )
    print(
        f"[DIAG-DAE] epoch={epoch} tok_acc={overall:.4f} "
        f"mean_prefix={mean_p:.1f} median_prefix={med_p:.1f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dae_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    t = cfg.training
    device = resolve_device(t.device)
    torch.manual_seed(t.seed)

    use_amp = bool(t.get("use_amp", True)) and device.type == "cuda"
    scaler = GradScaler(device.type, enabled=use_amp)

    tf_start = float(t.get("teacher_forcing_start", 1.0))
    tf_min = float(t.get("teacher_forcing_min", 0.15))
    tf_anneal = int(t.get("teacher_forcing_anneal_epochs", 40))
    noise_p = float(t.get("input_noise_prob", 0.12))
    swap_p = float(t.get("random_swap_prob", 0.08))

    recon_w = t.get("recon_class_weights", None)
    recon_class_weights = (
        torch.tensor(recon_w, dtype=torch.float32, device=device) if recon_w else None
    )
    print(f"[loss] recon_class_weights = {recon_w}")
    print(
        "[data] CLEAN train only + synthetic noise. "
        "Do not put BMOP/GA attacked files in the train set as targets."
    )

    datasets, vocab = build_datasets(cfg.data)
    train_labels = get_dataset_labels(datasets["train"])
    class_counts = Counter(train_labels)
    print(f"[balance] train class counts: {dict(class_counts)}")
    cw = {lab: 1.0 / cnt for lab, cnt in class_counts.items()}
    sample_weights = [cw[lab] for lab in train_labels]

    bos_id = getattr(vocab, "bos_id", None)
    if bos_id is None:
        bos_id = vocab.pad_id
        print(f"[bos] fallback pad_id = {bos_id}")

    num_workers = int(t.num_workers)
    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    n_train_samples = MAX_TRAIN_BATCHES * t.batch_size

    if cfg.data.get("use_hf_streaming", False):
        sif = int(cfg.data.get("shards_in_flight", 2))
        train_loader = DataLoader(
            datasets["train"],
            batch_sampler=ShardLocalBatchSampler(
                datasets["train"].indexed,
                sample_weights,
                batch_size=t.batch_size,
                shards_in_flight=sif,
            ),
            **loader_kwargs,
        )
        val_loader = DataLoader(
            datasets["val"],
            batch_sampler=ShardLocalEvalBatchSampler(
                datasets["val"].indexed, batch_size=t.batch_size, shards_in_flight=sif
            ),
            **loader_kwargs,
        )
        test_loader = DataLoader(
            datasets["test"],
            batch_sampler=ShardLocalEvalBatchSampler(
                datasets["test"].indexed, batch_size=t.batch_size, shards_in_flight=sif
            ),
            **loader_kwargs,
        )
    else:
        train_loader = DataLoader(
            datasets["train"],
            batch_size=t.batch_size,
            sampler=WeightedRandomSampler(sample_weights, n_train_samples, replacement=True),
            **loader_kwargs,
        )
        val_loader = DataLoader(datasets["val"], batch_size=t.batch_size, **loader_kwargs)
        test_loader = DataLoader(datasets["test"], batch_size=t.batch_size, **loader_kwargs)

    probe_n = int(t.get("probe_n_samples", 64))
    probe_loader = DataLoader(
        Subset(datasets["val"], list(range(min(probe_n * 2, len(datasets["val"]))))),
        batch_size=t.batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    model = DAE(vocab.size, vocab.pad_id, bos_id, cfg).to(device)

    classifier = None
    try:
        classifier = build_classifier(cfg, vocab, device)
        for p in classifier.parameters():
            p.requires_grad = False
        classifier.eval()
        print("[monitor] classifier loaded for probe only")
    except Exception as e:
        print(f"[monitor] no classifier: {e}")

    print(f"[dae] corruption: unk_prob={noise_p} swap_prob={swap_p}")
    print(f"[ar] tf {tf_start} -> {tf_min} over {tf_anneal} epochs")
    print(f"[caps] max_train_batches={MAX_TRAIN_BATCHES}")

    opt = build_optimizer(t.optimizer, model.parameters(), t.learning_rate, t.weight_decay)
    sched = build_scheduler(t.lr_scheduler, opt, t.lr_patience, t.lr_factor, t.num_epochs)
    stopper = EarlyStopper(t.early_stopping_patience, mode="max")

    os.makedirs(t.checkpoint_dir, exist_ok=True)
    best_ckpt = os.path.join(t.checkpoint_dir, "dae_best.pt")
    best_val_acc = -1.0
    writer = SummaryWriter(log_dir=os.path.join(t.log_dir, "dae_tb"))

    start_epoch = 1
    if os.path.isfile(best_ckpt):
        try:
            model, opt, saved_epoch, _, saved_acc = load_checkpoint(model, opt, best_ckpt, device)
            start_epoch = saved_epoch + 1
            if saved_acc is not None:
                best_val_acc = saved_acc
            print(f"[resume] from epoch {saved_epoch} -> {start_epoch}")
        except Exception as e:
            print(f"[resume] failed: {e}")

    for epoch in range(start_epoch, t.num_epochs + 1):
        model.train()
        if tf_anneal <= 0:
            tf_ratio = tf_start
        else:
            progress = min(1.0, (epoch - 1) / tf_anneal)
            tf_ratio = tf_start + progress * (tf_min - tf_start)

        running_loss = running_acc = 0.0
        running_n = 0
        tok_correct, tok_total = [0, 0], [0, 0]

        pbar = tqdm(train_loader, desc=f"[dae] {epoch}/{t.num_epochs}")
        for step, (x, label) in enumerate(pbar):
            if step >= MAX_TRAIN_BATCHES:
                break
            x = x.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)

            x_noisy = corrupt_sequence(
                x, vocab.pad_id, vocab.unk_id, vocab.size, noise_p, swap_p
            )

            opt.zero_grad(set_to_none=True)
            with autocast(device.type, enabled=use_amp):
                h = model.encode(x_noisy)
                logits = model.decode(h, target_ids=x, teacher_forcing_ratio=tf_ratio)
            loss = recon_loss(
                logits.float(), x, vocab.pad_id, recon_class_weights, label
            )

            if not torch.isfinite(loss):
                print(f"[warn] non-finite loss @ epoch {epoch} step {step}")
                continue

            scaler.scale(loss).backward()
            if t.grad_clip_norm:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip_norm)
            scaler.step(opt)
            scaler.update()

            acc = token_accuracy(logits, x, vocab.pad_id)
            preds = logits.argmax(dim=-1)
            pad_mask = x != vocab.pad_id
            accumulate_by_class(
                tok_correct,
                tok_total,
                preds == x,
                lambda c: (label == c).unsqueeze(1) & pad_mask,
            )
            running_loss += loss.item() * x.size(0)
            running_acc += acc * x.size(0)
            running_n += x.size(0)
            pbar.set_postfix(loss=loss.item(), tok_acc=acc, tf=round(tf_ratio, 3))

        train_loss = running_loss / max(running_n, 1)
        train_acc = running_acc / max(running_n, 1)

        val_loss, val_acc_tf = evaluate(
            model, val_loader, device, vocab.pad_id, use_amp=use_amp,
            teacher_forcing_ratio=1.0, max_batches=VAL_TF_MAX_BATCHES,
            desc=f"[val-tf] {epoch}",
        )
        _, val_acc = evaluate(
            model, val_loader, device, vocab.pad_id, use_amp=use_amp,
            teacher_forcing_ratio=0.0, max_batches=VAL_FR_MAX_BATCHES,
            desc=f"[val-fr] {epoch}",
        )

        print_metrics(
            f"epoch {epoch}",
            {
                "train_loss": train_loss,
                "train_token_acc": train_acc,
                "train_tok_acc_benign": tok_correct[0] / max(tok_total[0], 1),
                "train_tok_acc_malicious": tok_correct[1] / max(tok_total[1], 1),
                "val_loss": val_loss,
                "val_token_acc_tf": val_acc_tf,
                "val_token_acc": val_acc,
                "teacher_forcing_ratio": tf_ratio,
            },
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("token_acc/train", train_acc, epoch)
        writer.add_scalar("token_acc/val_tf", val_acc_tf, epoch)
        writer.add_scalar("token_acc/val_fr", val_acc, epoch)
        writer.add_scalar("ar/tf_ratio", tf_ratio, epoch)

        if epoch % int(t.get("probe_every_n_epochs", 1)) == 0:
            run_probe(model, classifier, probe_loader, device, vocab.pad_id, use_amp, epoch, writer)

        if epoch % int(t.get("diagnostic_every_n_epochs", 5)) == 0 or epoch == 1:
            run_diagnostic(
                model, val_loader, device, vocab.pad_id, use_amp, epoch, t.log_dir,
                n_samples=int(t.get("diagnostic_n_samples", 100)),
            )

        writer.flush()
        if sched is not None:
            if t.lr_scheduler == "reduce_on_plateau":
                sched.step(val_loss)
            else:
                sched.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model=model, optimizer=opt, epoch=epoch, path=best_ckpt,
                val_loss=val_loss, val_acc=val_acc,
            )
            print(f"[best] val free-run tok_acc = {val_acc:.6f}")

        if epoch % int(cfg.logging.save_every_n_epochs) == 0:
            save_checkpoint(
                model=model, optimizer=opt, epoch=epoch,
                path=os.path.join(t.checkpoint_dir, f"dae_epoch{epoch}.pt"),
                val_loss=val_loss, val_acc=val_acc,
            )

        if stopper.step(val_acc):
            print(f"[early stop] patience={t.early_stopping_patience}")
            break

    writer.close()
    _, test_acc = evaluate(
        model, test_loader, device, vocab.pad_id, use_amp=use_amp,
        teacher_forcing_ratio=0.0, max_batches=TEST_FR_MAX_BATCHES, desc="[test-fr]",
    )
    print_metrics(
        "final",
        {"best_val_token_acc": best_val_acc, "final_test_token_acc": test_acc},
    )


if __name__ == "__main__":
    main()