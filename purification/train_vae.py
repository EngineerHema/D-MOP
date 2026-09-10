"""
Train the VAE focused on high free-running reconstruction.
All hyperparameters from configs/vae_config.yaml

Adds:
  - Slow teacher-forcing annealing
  - Every-epoch probe: free-running recon + classifier predictions on reconstructed samples
  - Every 5 epochs: 100-sample diagnostic (original vs reconstructed opcodes)
  - Proper recon_class_weights support (benign/malicious balancing)
  - Delayed, gradually-ramped classifier loss (cls_weight anneals in after
    cls_start_epoch, over cls_anneal_epochs)
  - Delayed, gradually-ramped Gumbel-softmax mixing weight (gumbel_weight
    anneals in after gumbel_start_epoch, over gumbel_anneal_epochs), which is
    what actually makes the classifier loss differentiable w.r.t. the VAE
  - Checkpoint selection / early stopping switches from free-running token
    accuracy to min(benign_acc, malicious_acc) on reconstructed samples once
    the classifier loss becomes active (cls_weight_t > 0)
"""

import argparse
import math
import os
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

from config_loader import load_config, resolve_device
from data import build_datasets
from models import VAE
from utils import (
    save_checkpoint, load_checkpoint, print_metrics,
    build_optimizer, build_scheduler, EarlyStopper,
)
from inference import build_classifier
from hf_stream import ShardLocalBatchSampler, ShardLocalEvalBatchSampler

CLASSES = (0, 1)  # 0 = benign, 1 = malicious

# ---- speed caps ----
MAX_TRAIN_BATCHES = 2000
VAL_TF_MAX_BATCHES = 50
VAL_FR_MAX_BATCHES = 30
TEST_FR_MAX_BATCHES = 50


def get_dataset_labels(dataset):
    rows = getattr(dataset, "samples", None)
    if rows is None:
        rows = getattr(dataset, "indexed", None)
    if rows is None:
        raise AttributeError(
            f"{type(dataset).__name__} has neither .samples nor .indexed"
        )
    return [label for _, label, _ in rows]


def accumulate_by_class(correct, total, is_correct, class_of):
    for c in CLASSES:
        m = class_of(c)
        n_c = m.sum().item()
        if n_c:
            correct[c] += (is_correct & m).sum().item()
            total[c] += n_c


def linear_ramp(epoch, start_epoch, ramp_epochs, target_value, min_value=0.0):
    """
    Generic linear warmup schedule used for both the classifier-loss weight
    and the gumbel mixing weight.

      epoch < start_epoch                -> min_value
      start_epoch <= epoch <= start_epoch + ramp_epochs -> linear interpolation
      epoch > start_epoch + ramp_epochs  -> target_value

    ramp_epochs <= 0 means "jump straight to target_value at start_epoch"
    (a hard on/off switch rather than a gradual ramp).
    """
    if epoch < start_epoch:
        return min_value
    if ramp_epochs <= 0:
        return target_value
    progress = min(1.0, (epoch - start_epoch) / ramp_epochs)
    return min_value + progress * (target_value - min_value)


def vae_loss(logits, target_ids, mu, logvar, pad_id, kl_weight,
             recon_class_weights=None, labels=None):
    recon_flat = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1),
        ignore_index=pad_id, reduction="none",
    )
    B, T = target_ids.shape
    mask = (target_ids != pad_id).float()
    recon_per_sample = (recon_flat.view(B, T) * mask).sum(1) / mask.sum(1).clamp(min=1.0)

    if recon_class_weights is not None and labels is not None:
        recon = (recon_per_sample * recon_class_weights[labels]).mean()
    else:
        recon = recon_per_sample.mean()

    logvar_clamped = logvar.clamp(min=-10.0, max=10.0)
    kl = -0.5 * torch.mean(1 + logvar_clamped - mu.pow(2) - logvar_clamped.exp())
    return recon + kl_weight * kl, recon.item(), kl.item()


def token_accuracy(logits, target_ids, pad_id):
    preds = logits.argmax(dim=-1)
    mask = target_ids != pad_id
    correct = ((preds == target_ids) & mask).sum().item()
    return correct / max(mask.sum().item(), 1)


def apply_input_noise(x, pad_id, unk_id, noise_prob, vocab_size):
    if noise_prob <= 0.0:
        return x
    noise_mask = (torch.rand_like(x, dtype=torch.float) < noise_prob) & (x != pad_id)
    x_noisy = x.clone()
    x_noisy[noise_mask] = unk_id
    return x_noisy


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


def classifier_forward_from_soft(classifier, soft_probs):
    """
    Differentiable classifier forward pass from a *relaxed* (soft) token
    distribution instead of hard token ids. `soft_probs` is [B, T, V] and
    sums to 1 along the vocab dim (e.g. a gumbel-softmax sample, or a
    hard/soft mixture of it). Gradients flow back through soft_probs into
    the VAE decoder logits.

    NOTE: deliberately NOT wrapped in @torch.no_grad() — this is the whole
    point of the soft path.
    """
    embed_weight = classifier.embedding.weight  # [V, D]
    embeds = soft_probs @ embed_weight          # [B, T, D] differentiable "soft embedding"
    x = embeds.transpose(1, 2)
    branch_outputs = [classifier.conv_activation(conv(x)) for conv in classifier.conv_branches]
    x = classifier.conv_dropout(torch.cat(branch_outputs, dim=1)).transpose(1, 2)
    _, (h_n, _) = classifier.lstm(x)
    final_hidden = (
        torch.cat([h_n[-2], h_n[-1]], dim=1) if classifier.lstm.bidirectional else h_n[-1]
    )
    return classifier.classifier(final_hidden)


@torch.no_grad()
def evaluate(model, loader, device, pad_id, classifier=None, use_amp=False,
             teacher_forcing_ratio=0.0, max_batches=None, desc="val"):
    model.eval()
    total_loss = total_acc = 0.0
    n = 0
    hard_correct, hard_total = [0, 0], [0, 0]
    amp_enabled = use_amp and device.type == "cuda"

    total = len(loader) if max_batches is None else min(len(loader), max_batches)
    pbar = tqdm(loader, total=total, desc=desc)

    for step, (x, label) in enumerate(pbar):
        if max_batches is not None and step >= max_batches:
            break
        x, label = x.to(device, non_blocking=True), label.to(device, non_blocking=True)
        with autocast(device.type, enabled=amp_enabled):
            logits, mu, logvar, z = model(x, teacher_forcing_ratio=teacher_forcing_ratio)

        loss, _, _ = vae_loss(logits.float(), x, mu.float(), logvar.float(), pad_id, kl_weight=0.0)
        total_loss += loss.item() * x.size(0)
        total_acc += token_accuracy(logits, x, pad_id) * x.size(0)
        n += x.size(0)

        if classifier is not None:
            hard_ids = logits.argmax(dim=-1)
            with autocast(device.type, enabled=amp_enabled):
                hard_pred = classifier_forward_from_hard_ids(classifier, hard_ids).argmax(dim=1)
            accumulate_by_class(hard_correct, hard_total, hard_pred == label, lambda c: label == c)

        pbar.set_postfix(
            loss=total_loss / max(n, 1),
            tok_acc=total_acc / max(n, 1),
            tf=round(teacher_forcing_ratio, 2),
        )

    hard_acc = None
    if classifier is not None:
        hard_acc = (
            hard_correct[0] / max(hard_total[0], 1),
            hard_correct[1] / max(hard_total[1], 1),
        )
    return total_loss / max(n, 1), total_acc / max(n, 1), hard_acc


@torch.no_grad()
def run_probe(model, classifier, probe_loader, device, pad_id, use_amp, epoch, writer, log_dir):
    """
    Free-running reconstruction + classifier predictions on a fixed small set.

    Returns:
        probe_tok_acc: float, free-running token accuracy on the probe set
        acc_b: float or None, classifier accuracy on benign reconstructions
        acc_m: float or None, classifier accuracy on malicious reconstructions
        (acc_b / acc_m are None if no classifier was loaded, or if the probe
        set happened to contain zero samples of that class)
    """
    model.eval()
    # Classifier stays in train mode (params frozen) so cuDNN RNN backward
    # works on the soft path during training. Hard-id forward is @no_grad
    # so dropout/BN state is irrelevant here.

    total_acc = 0.0
    n = 0
    cls_correct = [0, 0]
    cls_total = [0, 0]
    amp_enabled = use_amp and device.type == "cuda"

    all_orig_preds = []
    all_recon_preds = []
    all_labels = []

    for x, label in probe_loader:
        x = x.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)

        with autocast(device.type, enabled=amp_enabled):
            logits, _, _, _ = model(x, teacher_forcing_ratio=0.0)
            hard_ids = logits.argmax(dim=-1)

            if classifier is not None:
                orig_logits = classifier_forward_from_hard_ids(classifier, x)
                orig_pred = orig_logits.argmax(dim=1)
                recon_logits = classifier_forward_from_hard_ids(classifier, hard_ids)
                recon_pred = recon_logits.argmax(dim=1)

                all_orig_preds.append(orig_pred.cpu())
                all_recon_preds.append(recon_pred.cpu())
                all_labels.append(label.cpu())

                accumulate_by_class(
                    cls_correct, cls_total,
                    recon_pred == label,
                    lambda c: label == c,
                )

        total_acc += token_accuracy(logits, x, pad_id) * x.size(0)
        n += x.size(0)

    probe_tok_acc = total_acc / max(n, 1)

    print(f"\n[probe] epoch {epoch} | free-run tok_acc on probe set = {probe_tok_acc:.4f}")

    acc_b = acc_m = None
    if classifier is not None and sum(cls_total) > 0:
        acc_b = cls_correct[0] / max(cls_total[0], 1)
        acc_m = cls_correct[1] / max(cls_total[1], 1)
        print(f"[probe] classifier on RECONSTRUCTED samples:  B_acc={acc_b:.3f}  M_acc={acc_m:.3f}")

        if all_labels:
            labels = torch.cat(all_labels)
            orig = torch.cat(all_orig_preds)
            recon = torch.cat(all_recon_preds)
            flipped = (orig != recon).sum().item()
            print(f"[probe] samples flipped by reconstruction: {flipped}/{len(labels)}")

        writer.add_scalar("probe/tok_acc", probe_tok_acc, epoch)
        writer.add_scalar("probe/cls_acc_benign", acc_b, epoch)
        writer.add_scalar("probe/cls_acc_malicious", acc_m, epoch)

    return probe_tok_acc, acc_b, acc_m


@torch.no_grad()
def run_diagnostic(model, loader, device, pad_id, vocab, use_amp, epoch, log_dir, n_samples=100):
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    collected = 0
    pos_correct = defaultdict(int)
    pos_total = defaultdict(int)
    prefix_lens = []
    token_correct = Counter()
    token_total = Counter()
    substitutions = Counter()
    examples = []

    id_to_tok = getattr(vocab, "id_to_token", None)
    if id_to_tok is None and hasattr(vocab, "itos"):
        id_to_tok = vocab.itos

    for x, label in loader:
        if collected >= n_samples:
            break
        x = x.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)

        with autocast(device.type, enabled=amp_enabled):
            logits, _, _, _ = model(x, teacher_forcing_ratio=0.0)
            preds = logits.argmax(dim=-1)

        B, T = x.shape
        for b in range(B):
            if collected >= n_samples:
                break
            true_seq = x[b].cpu().tolist()
            pred_seq = preds[b].cpu().tolist()
            lab = int(label[b].item())

            true_clean = [t for t in true_seq if t != pad_id]
            pred_clean = pred_seq[:len(true_clean)]

            if not true_clean:
                continue

            first_error = len(true_clean)
            for i, (t, p) in enumerate(zip(true_clean, pred_clean)):
                pos_total[i] += 1
                token_total[t] += 1
                if t == p:
                    pos_correct[i] += 1
                    token_correct[t] += 1
                else:
                    if first_error == len(true_clean):
                        first_error = i
                    substitutions[(t, p)] += 1

            prefix_lens.append(first_error)
            collected += 1

            if len(examples) < 12:
                def decode(seq):
                    if id_to_tok is None:
                        return seq
                    return [id_to_tok[i] if i < len(id_to_tok) else f"<{i}>" for i in seq]

                examples.append({
                    "label": lab,
                    "true": decode(true_clean[:80]),
                    "pred": decode(pred_clean[:80]),
                    "prefix_correct": first_error,
                    "len": len(true_clean),
                })

    overall_acc = sum(pos_correct.values()) / max(sum(pos_total.values()), 1)

    def bucket_acc(start, end):
        c = sum(pos_correct[i] for i in range(start, end) if i in pos_total)
        t = sum(pos_total[i] for i in range(start, end) if i in pos_total)
        return c / max(t, 1)

    acc_0_50 = bucket_acc(0, 50)
    acc_50_200 = bucket_acc(50, 200)
    acc_200_plus = bucket_acc(200, 10000)

    mean_prefix = float(np.mean(prefix_lens)) if prefix_lens else 0.0
    median_prefix = float(np.median(prefix_lens)) if prefix_lens else 0.0

    sorted_tokens = sorted(token_total.items(), key=lambda x: -x[1])
    common_ids = {tid for tid, _ in sorted_tokens[:50]}
    rare_ids = {tid for tid, cnt in token_total.items() if cnt <= 5}

    def group_acc(ids):
        c = sum(token_correct[t] for t in ids)
        t = sum(token_total[t] for t in ids)
        return c / max(t, 1)

    acc_common = group_acc(common_ids)
    acc_rare = group_acc(rare_ids)

    top_subs = substitutions.most_common(20)
    if id_to_tok is not None:
        top_subs_readable = [
            (id_to_tok[a] if a < len(id_to_tok) else a,
             id_to_tok[b] if b < len(id_to_tok) else b, cnt)
            for (a, b), cnt in top_subs
        ]
    else:
        top_subs_readable = [(a, b, cnt) for (a, b), cnt in top_subs]

    report = {
        "epoch": epoch,
        "n_samples": collected,
        "overall_token_acc": overall_acc,
        "acc_positions_0_50": acc_0_50,
        "acc_positions_50_200": acc_50_200,
        "acc_positions_200_plus": acc_200_plus,
        "mean_correct_prefix_len": mean_prefix,
        "median_correct_prefix_len": median_prefix,
        "acc_common_tokens": acc_common,
        "acc_rare_tokens": acc_rare,
        "top_substitutions": top_subs_readable,
        "examples": examples,
    }

    out_dir = Path(log_dir) / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"diag_epoch{epoch:03d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"[DIAGNOSTIC] epoch {epoch} | {collected} samples")
    print(f"  overall free-run token acc     : {overall_acc:.4f}")
    print(f"  pos 0-50 acc                   : {acc_0_50:.4f}")
    print(f"  pos 50-200 acc                 : {acc_50_200:.4f}")
    print(f"  pos 200+ acc                   : {acc_200_plus:.4f}")
    print(f"  mean correct prefix length     : {mean_prefix:.1f}")
    print(f"  median correct prefix length   : {median_prefix:.1f}")
    print(f"  common-token acc               : {acc_common:.4f}")
    print(f"  rare-token acc                 : {acc_rare:.4f}")
    print(f"  top substitutions (true → pred):")
    for a, b, cnt in top_subs_readable[:8]:
        print(f"      {a} → {b}   ({cnt})")
    print(f"  full report saved to: {out_path}")
    print("=" * 70 + "\n")

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vae_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    t = cfg.training
    device = resolve_device(t.device)
    torch.manual_seed(t.seed)

    use_classifier_loss = bool(t.get("use_classifier_loss", False))
    input_noise_prob = float(t.get("input_noise_prob", 0.0))
    use_amp = bool(t.get("use_amp", True)) and device.type == "cuda"
    scaler = GradScaler(device.type, enabled=use_amp)

    tf_start = float(t.get("teacher_forcing_start", 1.0))
    tf_min = float(t.get("teacher_forcing_min", 0.7))
    tf_anneal_epochs = int(t.get("teacher_forcing_anneal_epochs", 40))

    probe_every = int(t.get("probe_every_n_epochs", 1))
    probe_n = int(t.get("probe_n_samples", 64))
    diag_every = int(t.get("diagnostic_every_n_epochs", 5))
    diag_n = int(t.get("diagnostic_n_samples", 100))

    if probe_every != 1:
        print(
            f"[select] WARNING: probe_every_n_epochs={probe_every} (!=1). "
            f"Checkpoint selection needs a fresh classifier-accuracy probe every "
            f"epoch once cls loss is active — on skipped epochs it will fall back "
            f"to val_token_acc for that epoch only."
        )

    # ------------------------------------------------------------------
    # Class weights (CRITICAL FIX)
    # ------------------------------------------------------------------
    recon_w = t.get("recon_class_weights", None)
    if recon_w is not None:
        recon_class_weights = torch.tensor(recon_w, dtype=torch.float32, device=device)
        print(f"[loss] recon_class_weights = {recon_w}  (benign, malicious)")
    else:
        recon_class_weights = None
        print("[loss] recon_class_weights = None (uniform)")

    cls_w = t.get("cls_class_weights", None)
    if cls_w is not None:
        cls_class_weights = torch.tensor(cls_w, dtype=torch.float32, device=device)
    else:
        cls_class_weights = None

    cls_weight_target = float(t.get("cls_weight", 0.0))

    # ------------------------------------------------------------------
    # Delayed / gradual classifier-loss schedule
    #   cls_weight ramps 0 -> cls_weight_target starting at cls_start_epoch,
    #   over cls_anneal_epochs. Before cls_start_epoch, no classifier loss
    #   is computed at all (saves compute during early, garbage-recon epochs).
    # ------------------------------------------------------------------
    cls_start_epoch = int(t.get("cls_start_epoch", 0))
    cls_anneal_epochs = int(t.get("cls_anneal_epochs", 0))

    # ------------------------------------------------------------------
    # Delayed / gradual gumbel-softmax mixing schedule.
    #   The classifier loss is only differentiable w.r.t. the VAE decoder
    #   through a *soft* (relaxed) token distribution. gumbel_weight ramps
    #   0 -> 1 starting at gumbel_start_epoch, over gumbel_anneal_epochs,
    #   controlling the mix between the (non-differentiable) hard argmax
    #   one-hot and the (differentiable) gumbel-softmax sample:
    #       probs = gumbel_weight * gumbel_softmax(logits) +
    #               (1 - gumbel_weight) * one_hot(argmax(logits))
    #   Independently, the gumbel temperature (tau) anneals from
    #   gumbel_tau_start down to gumbel_tau_min (higher tau = smoother/more
    #   exploratory samples early on, lower tau = closer to one-hot later).
    # ------------------------------------------------------------------
    use_gumbel = bool(t.get("use_gumbel", False))
    gumbel_start_epoch = int(t.get("gumbel_start_epoch", 0))
    gumbel_anneal_epochs = int(t.get("gumbel_anneal_epochs", 0))
    gumbel_tau_start = float(t.get("gumbel_tau_start", 1.5))
    gumbel_tau_min = float(t.get("gumbel_tau_min", 0.5))
    gumbel_tau_anneal_epochs = int(t.get("gumbel_tau_anneal_epochs", gumbel_anneal_epochs))

    datasets, vocab = build_datasets(cfg.data)
    train_labels = get_dataset_labels(datasets["train"])
    class_counts = Counter(train_labels)
    print(f"[balance] train class counts (raw): {dict(class_counts)}")

    class_weights = {label: 1.0 / count for label, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in train_labels]

    bos_id = getattr(vocab, "bos_id", None)
    if bos_id is None:
        bos_id = vocab.pad_id
        print(f"[bos] WARNING: vocab has no bos_id. Falling back to pad_id = {bos_id}")
    else:
        print(f"[bos] using bos_id = {bos_id}")

    num_workers = t.num_workers
    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    if MAX_TRAIN_BATCHES is not None:
        n_train_samples = MAX_TRAIN_BATCHES * t.batch_size
    else:
        n_train_samples = len(train_labels)

    if cfg.data.get("use_hf_streaming", False):
        shards_in_flight = int(cfg.data.get("shards_in_flight", 2))
        train_batch_sampler = ShardLocalBatchSampler(
            datasets["train"].indexed, sample_weights,
            batch_size=t.batch_size, shards_in_flight=shards_in_flight,
        )
        train_loader = DataLoader(datasets["train"], batch_sampler=train_batch_sampler, **loader_kwargs)
        val_batch_sampler = ShardLocalEvalBatchSampler(
            datasets["val"].indexed, batch_size=t.batch_size, shards_in_flight=shards_in_flight,
        )
        val_loader = DataLoader(datasets["val"], batch_sampler=val_batch_sampler, **loader_kwargs)
        test_batch_sampler = ShardLocalEvalBatchSampler(
            datasets["test"].indexed, batch_size=t.batch_size, shards_in_flight=shards_in_flight,
        )
        test_loader = DataLoader(datasets["test"], batch_sampler=test_batch_sampler, **loader_kwargs)
    else:
        train_sampler = WeightedRandomSampler(
            sample_weights, num_samples=n_train_samples, replacement=True,
        )
        train_loader = DataLoader(
            datasets["train"], batch_size=t.batch_size, sampler=train_sampler, **loader_kwargs,
        )
        val_loader = DataLoader(datasets["val"], batch_size=t.batch_size, **loader_kwargs)
        test_loader = DataLoader(datasets["test"], batch_size=t.batch_size, **loader_kwargs)

    # Fixed probe set
    probe_indices = list(range(min(probe_n * 2, len(datasets["val"]))))
    probe_subset = Subset(datasets["val"], probe_indices)
    probe_loader = DataLoader(probe_subset, batch_size=t.batch_size, shuffle=False, **loader_kwargs)

    model = VAE(vocab.size, vocab.pad_id, bos_id, cfg).to(device)

    # Always load classifier for monitoring
    classifier = None
    try:
        classifier = build_classifier(cfg, vocab, device)
        for p in classifier.parameters():
            p.requires_grad = False
        # CRITICAL: stay in train mode so cuDNN RNN backward works on the
        # soft (Gumbel) path. Parameters are frozen, so this only affects
        # dropout/BN behaviour (none active in the frozen classifier path)
        # and enables the required training-mode RNN kernels.
        classifier.train()
        print("[monitor] classifier loaded (train mode, frozen params) for reconstruction monitoring + differentiable cls loss")
    except Exception as e:
        print(f"[monitor] WARNING: could not load classifier: {e}")
        print("[monitor] continuing without classifier probes")

    if classifier is None and use_classifier_loss:
        print("[cls-loss] WARNING: use_classifier_loss=true but no classifier was loaded; disabling.")
        use_classifier_loss = False

    print(f"[perf] use_amp={use_amp}, num_workers={num_workers}")
    print(f"[ar] teacher_forcing_start={tf_start}, min={tf_min}, anneal_epochs={tf_anneal_epochs}")
    print(
        f"[caps] train_batches={MAX_TRAIN_BATCHES} "
        f"(~{n_train_samples} samples/epoch), "
        f"val_tf={VAL_TF_MAX_BATCHES}, val_fr={VAL_FR_MAX_BATCHES}"
    )
    print(f"[diag] probe every {probe_every} epoch(s), diagnostic every {diag_every} epochs")
    if use_classifier_loss:
        print(
            f"[cls-loss] enabled | target_weight={cls_weight_target} "
            f"start_epoch={cls_start_epoch} anneal_epochs={cls_anneal_epochs}"
        )
        print(
            "[select] checkpoint selection will switch from val_token_acc to "
            "min(benign_acc, malicious_acc) on reconstructed probe samples once "
            "cls_weight becomes > 0 (i.e. at epoch "
            f"{cls_start_epoch if cls_start_epoch > 0 else cls_start_epoch + 1})."
        )
    else:
        print("[cls-loss] disabled")
        print("[select] checkpoint selection will use val_token_acc throughout (cls-loss disabled).")
    if use_gumbel:
        print(
            f"[gumbel] enabled | mix_weight start_epoch={gumbel_start_epoch} "
            f"anneal_epochs={gumbel_anneal_epochs} | "
            f"tau {gumbel_tau_start} -> {gumbel_tau_min} over {gumbel_tau_anneal_epochs} epochs"
        )
    else:
        print("[gumbel] disabled (classifier loss, if enabled, will carry no gradient into the VAE "
              "until use_gumbel=true)")

    opt = build_optimizer(t.optimizer, model.parameters(), t.learning_rate, t.weight_decay)
    sched = build_scheduler(t.lr_scheduler, opt, t.lr_patience, t.lr_factor, t.num_epochs)
    stopper = EarlyStopper(t.early_stopping_patience, mode="max" if "acc" in t.early_stopping_metric else "min")

    best_ckpt = os.path.join(t.checkpoint_dir, "vae_best.pt")
    best_val_acc = -1.0
    best_selection_metric = -1.0
    using_cls_metric_prev = False  # tracks whether we've already switched selection metrics

    tb_dir = os.path.join(t.log_dir, "vae_tb")
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_dir)

    # ----------------- Resume -----------------
    start_epoch = 1
    if os.path.isfile(best_ckpt):
        print()
        print("=" * 70)
        print("[resume] Found existing VAE best checkpoint")
        print(f"[resume] {best_ckpt}")
        print("=" * 70)
        try:
            model, opt, saved_epoch, saved_val_loss, saved_val_acc = load_checkpoint(
                model, opt, best_ckpt, device
            )
            start_epoch = saved_epoch + 1
            if saved_val_acc is not None:
                best_val_acc = saved_val_acc
                best_selection_metric = saved_val_acc
            print(f"[resume] Saved epoch      : {saved_epoch}")
            print(f"[resume] Saved val acc    : {saved_val_acc}")
            print(f"[resume] Continuing from : epoch {start_epoch}")
            if use_classifier_loss and start_epoch > cls_start_epoch:
                print(
                    "[resume] WARNING: resuming past cls_start_epoch — the loaded "
                    "best_selection_metric is a token-acc value from a previous run, "
                    "but selection will switch to classifier accuracy immediately. "
                    "Resetting best_selection_metric so the first classifier-based "
                    "epoch isn't unfairly compared against a stale token-acc threshold."
                )
                best_selection_metric = -1.0
                using_cls_metric_prev = True
        except Exception as e:
            print(f"[resume] WARNING: Could not load checkpoint: {e}")
            print("[resume] Starting from epoch 1.")
            start_epoch = 1
    else:
        print("[train] No existing best checkpoint found. Starting from epoch 1.")

    if start_epoch > t.num_epochs:
        print("[train] Already reached target epochs. Skipping.")
        return

    for epoch in range(start_epoch, t.num_epochs + 1):
        model.train()

        if tf_anneal_epochs <= 0:
            teacher_forcing_ratio = tf_start
        else:
            progress = min(1.0, (epoch - 1) / tf_anneal_epochs)
            teacher_forcing_ratio = tf_start + progress * (tf_min - tf_start)

        # ---- classifier-loss weight schedule (delayed + gradual ramp) ----
        cls_weight_t = (
            linear_ramp(epoch, cls_start_epoch, cls_anneal_epochs, cls_weight_target)
            if use_classifier_loss else 0.0
        )

        # ---- gumbel mixing-weight + temperature schedule (delayed + gradual ramp) ----
        if use_gumbel:
            gumbel_weight_t = linear_ramp(epoch, gumbel_start_epoch, gumbel_anneal_epochs, 1.0)
            tau_progress = min(
                1.0,
                max(0.0, epoch - gumbel_start_epoch) / max(gumbel_tau_anneal_epochs, 1),
            )
            gumbel_tau_t = gumbel_tau_start + tau_progress * (gumbel_tau_min - gumbel_tau_start)
        else:
            gumbel_weight_t = 0.0
            gumbel_tau_t = gumbel_tau_start

        print(
            f"[ar] epoch {epoch}: teacher_forcing_ratio = {teacher_forcing_ratio:.4f} | "
            f"cls_weight = {cls_weight_t:.4f} | "
            f"gumbel_weight = {gumbel_weight_t:.4f} | gumbel_tau = {gumbel_tau_t:.3f}"
        )

        kl_weight = t.kl_weight
        if t.get("kl_anneal_epochs", 0):
            kl_weight = t.kl_weight * min(1.0, epoch / t.kl_anneal_epochs)

        running_loss = running_acc = 0.0
        running_cls_loss = 0.0
        running_n = 0
        tok_correct, tok_total = [0, 0], [0, 0]

        pbar = tqdm(train_loader, desc=f"[vae] epoch {epoch}/{t.num_epochs}")
        for step, (x, label) in enumerate(pbar):
            if MAX_TRAIN_BATCHES is not None and step >= MAX_TRAIN_BATCHES:
                break

            x, label = x.to(device, non_blocking=True), label.to(device, non_blocking=True)
            x_in = apply_input_noise(x, vocab.pad_id, vocab.unk_id, input_noise_prob, vocab.size)

            opt.zero_grad(set_to_none=True)

            with autocast(device.type, enabled=use_amp):
                logits, mu, logvar, z = model(x_in, teacher_forcing_ratio=teacher_forcing_ratio)

            with autocast(device.type, enabled=False):
                logits_f32 = logits.float()
                mu_f32 = mu.float()
                logvar_f32 = logvar.float()

                # CRITICAL: now actually uses recon_class_weights
                loss, recon, kl = vae_loss(
                    logits_f32, x, mu_f32, logvar_f32, vocab.pad_id, kl_weight,
                    recon_class_weights=recon_class_weights,
                    labels=label,
                )

                # ---- delayed / ramped classifier loss ----
                cls_loss_val = 0.0
                if use_classifier_loss and classifier is not None and cls_weight_t > 0.0:
                    probs_hard = nn.functional.one_hot(
                        logits_f32.argmax(dim=-1), num_classes=logits_f32.size(-1)
                    ).float()

                    if use_gumbel and gumbel_weight_t > 0.0:
                        probs_soft = nn.functional.gumbel_softmax(
                            logits_f32, tau=gumbel_tau_t, hard=False, dim=-1
                        )
                        probs_mixed = gumbel_weight_t * probs_soft + (1.0 - gumbel_weight_t) * probs_hard
                    else:
                        # No gradient path into the VAE yet (gumbel not warmed up) —
                        # this term is effectively monitoring-only until gumbel kicks in.
                        probs_mixed = probs_hard

                    cls_logits = classifier_forward_from_soft(classifier, probs_mixed)
                    cls_loss = nn.functional.cross_entropy(
                        cls_logits, label, weight=cls_class_weights
                    )
                    loss = loss + cls_weight_t * cls_loss
                    cls_loss_val = cls_loss.item()

            scaler.scale(loss).backward()
            if t.grad_clip_norm:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip_norm)

            if not torch.isfinite(loss):
                print(f"[warn] non-finite loss at epoch {epoch} step {step}, skipping")
                opt.zero_grad(set_to_none=True)
                scaler.update()
            else:
                scaler.step(opt)
                scaler.update()

            acc = token_accuracy(logits, x, vocab.pad_id)
            preds = logits.argmax(dim=-1)
            pad_mask = (x != vocab.pad_id)
            accumulate_by_class(
                tok_correct, tok_total, preds == x,
                lambda c: (label == c).unsqueeze(1) & pad_mask,
            )

            running_loss += loss.item() * x.size(0)
            running_acc += acc * x.size(0)
            running_cls_loss += cls_loss_val * x.size(0)
            running_n += x.size(0)

            pbar.set_postfix(
                loss=loss.item(), recon=recon, kl=kl, cls=cls_loss_val,
                tok_acc=acc, tf=round(teacher_forcing_ratio, 3),
                cls_w=round(cls_weight_t, 3), gum_w=round(gumbel_weight_t, 3),
            )

        train_loss = running_loss / max(running_n, 1)
        train_acc = running_acc / max(running_n, 1)
        train_cls_loss = running_cls_loss / max(running_n, 1)
        tok_acc_benign = tok_correct[0] / max(tok_total[0], 1)
        tok_acc_malicious = tok_correct[1] / max(tok_total[1], 1)

        # ---- Validation ----
        val_loss, val_acc_tf, _ = evaluate(
            model, val_loader, device, vocab.pad_id,
            classifier=None, use_amp=use_amp,
            teacher_forcing_ratio=1.0,
            max_batches=VAL_TF_MAX_BATCHES,
            desc=f"[val-tf] epoch {epoch}",
        )

        _, val_acc, _ = evaluate(
            model, val_loader, device, vocab.pad_id,
            classifier=None, use_amp=use_amp,
            teacher_forcing_ratio=0.0,
            max_batches=VAL_FR_MAX_BATCHES,
            desc=f"[val-fr] epoch {epoch}",
        )

        print_metrics(f"epoch {epoch}", {
            "train_loss": train_loss,
            "train_token_acc": train_acc,
            "train_tok_acc_benign": tok_acc_benign,
            "train_tok_acc_malicious": tok_acc_malicious,
            "train_cls_loss": train_cls_loss,
            "val_loss": val_loss,
            "val_token_acc_tf": val_acc_tf,
            "val_token_acc": val_acc,
            "teacher_forcing_ratio": teacher_forcing_ratio,
            "cls_weight": cls_weight_t,
            "gumbel_weight": gumbel_weight_t,
            "gumbel_tau": gumbel_tau_t,
        })
        print(f"  [per-class] tok_acc  B={tok_acc_benign:.4f}  M={tok_acc_malicious:.4f}")

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("loss/train_cls", train_cls_loss, epoch)
        writer.add_scalar("token_acc/train", train_acc, epoch)
        writer.add_scalar("token_acc/val_tf", val_acc_tf, epoch)
        writer.add_scalar("token_acc/val", val_acc, epoch)
        writer.add_scalar("token_acc/train_benign", tok_acc_benign, epoch)
        writer.add_scalar("token_acc/train_malicious", tok_acc_malicious, epoch)
        writer.add_scalar("ar/teacher_forcing_ratio", teacher_forcing_ratio, epoch)
        writer.add_scalar("ar/cls_weight", cls_weight_t, epoch)
        writer.add_scalar("ar/gumbel_weight", gumbel_weight_t, epoch)
        writer.add_scalar("ar/gumbel_tau", gumbel_tau_t, epoch)

        # ---- Probe (moved up: its output now drives checkpoint selection) ----
        probe_tok_acc = probe_acc_b = probe_acc_m = None
        if epoch % probe_every == 0:
            probe_tok_acc, probe_acc_b, probe_acc_m = run_probe(
                model, classifier, probe_loader, device, vocab.pad_id,
                use_amp, epoch, writer, t.log_dir
            )

        # ---- Diagnostic ----
        if epoch % diag_every == 0 or epoch == 1:
            run_diagnostic(
                model, val_loader, device, vocab.pad_id, vocab,
                use_amp, epoch, t.log_dir, n_samples=diag_n,
            )

        writer.flush()

        if sched is not None:
            if t.lr_scheduler == "reduce_on_plateau":
                sched.step(val_loss)
            else:
                sched.step()

        # ---- Selection metric ----
        # Before the classifier loss becomes active: free-running token accuracy.
        # Once cls_weight_t > 0 (classifier loss is actually training the VAE,
        # or at minimum monitoring it post cls_start_epoch): the worse of
        # (benign_acc, malicious_acc) on reconstructed probe samples. Using the
        # min rather than the mean means a checkpoint can't look "best" by
        # trading one class off against the other.
        using_cls_metric = (
            use_classifier_loss and cls_weight_t > 0.0
            and probe_acc_b is not None and probe_acc_m is not None
        )

        if using_cls_metric and not using_cls_metric_prev:
            print(
                f"[select] epoch {epoch}: classifier loss is now active "
                f"(cls_weight={cls_weight_t:.4f}) — switching checkpoint selection "
                f"metric from val_token_acc to min(benign_acc, malicious_acc). "
                f"Resetting best_selection_metric threshold."
            )
            best_selection_metric = -1.0
            using_cls_metric_prev = True

        if using_cls_metric:
            selection_metric = min(probe_acc_b, probe_acc_m)
            metric_name = "cls_min(B,M)_acc"
        else:
            selection_metric = val_acc
            metric_name = "val_token_acc"

        print(f"[select] epoch {epoch}: using {metric_name} = {selection_metric:.4f} for checkpointing")

        if selection_metric > best_selection_metric:
            best_selection_metric = selection_metric
            best_val_acc = val_acc
            save_checkpoint(
                model=model, optimizer=opt, epoch=epoch, path=best_ckpt,
                val_loss=val_loss, val_acc=val_acc
            )
            print(f"[best] New best {metric_name}: {selection_metric:.6f}")

        if epoch % cfg.logging.save_every_n_epochs == 0:
            epoch_ckpt = os.path.join(t.checkpoint_dir, f"vae_epoch{epoch}.pt")
            save_checkpoint(model=model, optimizer=opt, epoch=epoch, path=epoch_ckpt,
                            val_loss=val_loss, val_acc=val_acc)

        if stopper.step(selection_metric):
            print(f"[early stop] no improvement in {t.early_stopping_patience} epochs.")
            break

    writer.close()

    # final test
    test_loss, test_acc, _ = evaluate(
        model, test_loader, device, vocab.pad_id,
        use_amp=use_amp, teacher_forcing_ratio=0.0,
        max_batches=TEST_FR_MAX_BATCHES,
        desc="[test-fr]",
    )
    print_metrics("final", {
        "best_val_token_acc": best_val_acc,
        "best_selection_metric": best_selection_metric,
        "final_test_token_acc": test_acc,
    })

    run_diagnostic(
        model, test_loader, device, vocab.pad_id, vocab,
        use_amp, epoch="final", log_dir=t.log_dir, n_samples=diag_n,
    )


if __name__ == "__main__":
    main()