"""
Train the VAE. All hyperparameters/paths come from configs/vae_config.yaml.

Usage:
    python train_vae.py --config configs/vae_config.yaml

Behavior:
    - If vae_best.pt exists, automatically resume from it.
    - Resume from saved_epoch + 1.
    - The epoch stored in vae_best.pt is the epoch that produced
      the best validation accuracy.
    - t.num_epochs represents the TOTAL target number of epochs.

CLASSIFIER-GUIDED PURIFICATION LOSS (attack-agnostic)
-----------------------------------------------------
Set cfg.training.use_classifier_loss: true to add a second training signal
on top of the existing recon+KL objective. Training runs on CLEAN samples
ONLY -- there is no perturbation step here.

Per batch:
    1. Optional mild input noise (input_noise_prob) on clean x.
    2. Encode -> decode. Logits are the "purified" reconstruction.
    3. Softmax logits -> differentiable classifier forward.
    4. cls_loss = CE(classifier prediction, true label)
       optionally weighted by cls_class_weights [benign, malicious].

    total_loss = weighted_recon + kl_weight * kl
                 + cls_weight * cls_loss

Per-class metrics (benign vs malicious) for both token accuracy and
classifier accuracy on reconstructions are logged to TensorBoard and
printed every epoch.

PERFORMANCE NOTES (added)
--------------------------
- Automatic Mixed Precision (AMP) is used for the forward/backward pass
  when running on CUDA. This changes numeric precision (fp16/bf16 vs fp32)
  but not the training logic -- same losses, same metrics, same
  checkpoint-selection behavior. Disable via training.use_amp: false if you
  need exact fp32 reproducibility.
- The hard-id diagnostic classifier forward (classifier_forward_from_hard_ids
  inside the training loop) is diagnostic-only -- it does not feed into the
  loss or the gradient. By default it still runs every step, exactly as
  before (training.hard_cls_diag_every_n_steps defaults to 1), so results
  are unchanged out of the box. Set it higher (e.g. 10) to compute that
  diagnostic on a subsample of steps instead of every step, which cuts one
  of the three classifier forward passes per batch. When throttled, the
  reported train_hard_cls_acc_* is an estimate over the sampled steps
  rather than the full epoch -- val_hard_cls_acc (used for checkpoint
  selection and early stopping) is unaffected either way, since it's always
  computed in full during evaluate().
- DataLoaders use pin_memory + persistent_workers when applicable. This is
  purely an I/O optimization and does not change which samples are seen or
  in what order.
"""

import argparse
import os
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import build_datasets
from models import VAE
from utils import (
    save_checkpoint,
    load_checkpoint,
    print_metrics,
    build_optimizer,
    build_scheduler,
    EarlyStopper,
)

from inference import build_classifier


def get_dataset_labels(dataset):
    """Extract each sample's label (int) from a Dataset built by
    build_datasets().

    OpcodeDataset stores .samples = [(mnemonics, label, sha256), ...].
    OpcodeDatasetLazy stores .indexed = [(opcode_path, label, sha256), ...].
    Label is always index 1.
    """
    if hasattr(dataset, "samples"):
        rows = dataset.samples
    elif hasattr(dataset, "indexed"):
        rows = dataset.indexed
    else:
        raise AttributeError(
            f"{type(dataset).__name__} has neither .samples nor .indexed -- "
            "don't know how to read per-sample labels for balanced sampling."
        )
    return [label for _, label, _ in rows]


def vae_loss(logits, target_ids, mu, logvar, pad_id, kl_weight,
             recon_class_weights=None, labels=None):
    """
    Standard VAE loss with optional per-class reconstruction weighting.

    recon_class_weights: tensor of shape (2,) = [benign_w, malicious_w]
    labels: (B,) long tensor of class ids (required if recon_class_weights is set)
    """
    # per-token recon, shape (B*T,)
    recon_flat = nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_ids.reshape(-1),
        ignore_index=pad_id,
        reduction="none",
    )

    B, T = target_ids.shape
    recon_per_token = recon_flat.view(B, T)          # (B, T)
    mask = (target_ids != pad_id).float()            # (B, T)

    # mean over tokens per sample
    recon_per_sample = (recon_per_token * mask).sum(1) / mask.sum(1).clamp(min=1.0)

    if recon_class_weights is not None and labels is not None:
        # scale each sample's recon by its class weight
        sample_w = recon_class_weights[labels]       # (B,)
        recon = (recon_per_sample * sample_w).mean()
    else:
        recon = recon_per_sample.mean()

    kl = -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return recon + kl_weight * kl, recon.item(), kl.item()


def token_accuracy(logits, target_ids, pad_id):
    preds = logits.argmax(dim=-1)
    mask = target_ids != pad_id
    correct = ((preds == target_ids) & mask).sum().item()
    total = mask.sum().item()
    return correct / max(total, 1)


def apply_input_noise(x, pad_id, unk_id, noise_prob, vocab_size):
    """
    Mild attack-agnostic noise: with probability noise_prob, replace a
    non-pad token by <UNK>. Returns a new tensor (does not modify x in-place).
    """
    if noise_prob <= 0.0:
        return x

    noise_mask = (torch.rand_like(x, dtype=torch.float) < noise_prob) & (x != pad_id)
    x_noisy = x.clone()
    x_noisy[noise_mask] = unk_id
    return x_noisy


def classifier_forward_from_probs(classifier, probs):
    """Differentiable forward through a FROZEN CNNLSTMClassifier
    given per-timestep token probabilities instead of integer ids.

    Also used for Gumbel-Softmax samples, since a (near-)one-hot
    distribution is just a special case of `probs`.
    """
    soft_embeds = probs @ classifier.embedding.weight   # (B, T, E)
    x = soft_embeds.transpose(1, 2)                     # (B, E, T)

    branch_outputs = []
    for conv in classifier.conv_branches:
        b = classifier.conv_activation(conv(x))
        branch_outputs.append(b)
    x = torch.cat(branch_outputs, dim=1)
    x = classifier.conv_dropout(x)
    x = x.transpose(1, 2)

    lstm_out, (h_n, c_n) = classifier.lstm(x)
    if classifier.lstm.bidirectional:
        final_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
    else:
        final_hidden = h_n[-1]

    logits = classifier.classifier(final_hidden)
    return logits


@torch.no_grad()
def classifier_forward_from_hard_ids(classifier, hard_ids):
    """Diagnostic-only forward through the FROZEN classifier using the
    REAL inference-time path: argmax token ids -> normal embedding
    lookup (not a soft blend). No gradient. Mirrors
    classifier_forward_from_probs layer-for-layer so the two are
    directly comparable (same conv/lstm/head, only the embedding input
    differs), rather than trusting an unverified classifier.forward().
    """
    hard_embeds = classifier.embedding(hard_ids)   # (B, T, E) real lookup
    x = hard_embeds.transpose(1, 2)                # (B, E, T)

    branch_outputs = []
    for conv in classifier.conv_branches:
        b = classifier.conv_activation(conv(x))
        branch_outputs.append(b)
    x = torch.cat(branch_outputs, dim=1)
    x = classifier.conv_dropout(x)
    x = x.transpose(1, 2)

    lstm_out, (h_n, c_n) = classifier.lstm(x)
    if classifier.lstm.bidirectional:
        final_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
    else:
        final_hidden = h_n[-1]

    logits = classifier.classifier(final_hidden)
    return logits


def gumbel_softmax_sample(logits, tau, hard=False):
    """Thin wrapper around torch.nn.functional.gumbel_softmax so the
    call site reads clearly. hard=True gives a straight-through
    estimator: forward pass is (near-)discrete, backward pass uses the
    soft gradient -- the closest training-time proxy to real inference.
    """
    return nn.functional.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)


def gumbel_tau_for_epoch(epoch, tau_start, tau_min, anneal_epochs):
    """Exponential-style anneal from tau_start down to tau_min over
    anneal_epochs. Stays at tau_min after that.
    """
    if anneal_epochs <= 0:
        return tau_min
    progress = min(1.0, epoch / anneal_epochs)
    # simple linear anneal in log-space so it doesn't collapse too fast early on
    import math
    log_tau = math.log(tau_start) + progress * (math.log(tau_min) - math.log(tau_start))
    return max(tau_min, math.exp(log_tau))


@torch.no_grad()
def evaluate(model, loader, device, pad_id, classifier=None, use_amp=False):
    """Returns (loss, token_acc, hard_cls_acc_by_class or None).

    hard_cls_acc_by_class is computed via classifier_forward_from_hard_ids,
    i.e. the REAL argmax -> embedding lookup path, not the soft training
    path. This is the number that should actually track inference-time FPR.

    Always evaluated over the FULL loader (no throttling) -- this is what
    drives checkpoint selection and early stopping, so it must stay exact.
    """
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0

    hard_correct = [0, 0]
    hard_total = [0, 0]

    amp_enabled = use_amp and device.type == "cuda"

    for x, label in loader:
        x = x.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        with autocast(device.type, enabled=amp_enabled):
            logits, mu, logvar, z = model(x)
            loss, _, _ = vae_loss(logits, x, mu, logvar, pad_id, kl_weight=0.0)
        acc = token_accuracy(logits, x, pad_id)
        total_loss += loss.item() * x.size(0)
        total_acc += acc * x.size(0)
        n += x.size(0)

        if classifier is not None:
            hard_ids = logits.argmax(dim=-1)
            with autocast(device.type, enabled=amp_enabled):
                hard_cls_logits = classifier_forward_from_hard_ids(classifier, hard_ids)
            hard_pred = hard_cls_logits.argmax(dim=1)
            for c in (0, 1):
                mask = (label == c)
                n_c = mask.sum().item()
                if n_c > 0:
                    hard_correct[c] += (hard_pred[mask] == label[mask]).sum().item()
                    hard_total[c] += n_c

    hard_acc_by_class = None
    if classifier is not None:
        hard_acc_by_class = (
            hard_correct[0] / max(hard_total[0], 1),
            hard_correct[1] / max(hard_total[1], 1),
        )

    return total_loss / max(n, 1), total_acc / max(n, 1), hard_acc_by_class


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vae_config.yaml")
    args = parser.parse_args()

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------
    cfg = load_config(args.config)
    t = cfg.training
    device = resolve_device(t.device)
    torch.manual_seed(t.seed)

    use_classifier_loss = bool(t.get("use_classifier_loss", False))
    cls_weight = float(t.get("cls_weight", 0.0))

    cls_class_weights_cfg = t.get("cls_class_weights", None)
    cls_class_weights = (
        torch.tensor(cls_class_weights_cfg, dtype=torch.float, device=device)
        if cls_class_weights_cfg else None
    )

    recon_class_weights_cfg = t.get("recon_class_weights", None)
    recon_class_weights = (
        torch.tensor(recon_class_weights_cfg, dtype=torch.float, device=device)
        if recon_class_weights_cfg else None
    )

    input_noise_prob = float(t.get("input_noise_prob", 0.0))

    # ---------------------------------------------------------
    # Performance knobs (do not change training semantics)
    # ---------------------------------------------------------
    # AMP: same loss/metrics, lower-precision compute on CUDA. Default on.
    use_amp = bool(t.get("use_amp", True)) and device.type == "cuda"
    scaler = GradScaler(device.type, enabled=use_amp)

    # Diagnostic hard-cls forward inside the TRAIN loop is not part of the
    # loss -- it only feeds train_hard_cls_acc_* logging/TensorBoard.
    # Default 1 == run every step, identical to the original behavior.
    # Raise it to compute that diagnostic on a subsample of steps instead
    # (val_hard_cls_acc, which drives checkpoint selection / early
    # stopping, is always computed in full by evaluate() regardless).
    hard_cls_diag_every_n_steps = int(t.get("hard_cls_diag_every_n_steps", 1))

    # ---------------------------------------------------------
    # Gumbel-Softmax settings (closes the soft/hard train-vs-inference gap)
    # ---------------------------------------------------------
    use_gumbel = bool(t.get("use_gumbel", False))
    gumbel_hard = bool(t.get("gumbel_hard", False))          # straight-through if True
    gumbel_tau_start = float(t.get("gumbel_tau_start", 1.0))
    gumbel_tau_min = float(t.get("gumbel_tau_min", 0.5))
    gumbel_anneal_epochs = int(t.get("gumbel_anneal_epochs", 30))
    # weight on the classifier loss term computed from the Gumbel sample,
    # relative to the existing soft-softmax classifier loss term.
    # cls_loss = (1 - gumbel_cls_weight) * soft_cls_loss + gumbel_cls_weight * gumbel_cls_loss
    gumbel_cls_weight = float(t.get("gumbel_cls_weight", 0.5))

    # ---------------------------------------------------------
    # Datasets
    # ---------------------------------------------------------
    datasets, vocab = build_datasets(cfg.data)

    # ---------------------------------------------------------
    # Class-balanced sampling
    # ---------------------------------------------------------
    train_labels = get_dataset_labels(datasets["train"])
    class_counts = Counter(train_labels)
    print(f"[balance] train class counts (raw): {dict(class_counts)}")

    class_weights = {label: 1.0 / count for label, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in train_labels]
    train_sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(train_labels),
        replacement=True,
    )

    num_workers = t.num_workers
    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    train_loader = DataLoader(
        datasets["train"],
        batch_size=t.batch_size,
        sampler=train_sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=t.batch_size,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=t.batch_size,
        **loader_kwargs,
    )

    # ---------------------------------------------------------
    # Model
    # ---------------------------------------------------------
    model = VAE(vocab.size, vocab.pad_id, cfg).to(device)

    # ---------------------------------------------------------
    # Frozen classifier
    # ---------------------------------------------------------
    classifier = None
    if use_classifier_loss:
        classifier = build_classifier(cfg, vocab, device)
        for p in classifier.parameters():
            p.requires_grad = False
        # cudnn RNN backward needs train mode; force Dropout to eval
        classifier.train()
        for m in classifier.modules():
            if isinstance(m, nn.Dropout):
                m.eval()
        print(
            f"[classifier-loss] enabled, cls_weight={cls_weight}, "
            f"cls_class_weights={cls_class_weights_cfg}, "
            f"recon_class_weights={recon_class_weights_cfg}, "
            f"input_noise_prob={input_noise_prob} "
            f"(clean samples only – attack-agnostic)"
        )

    print(
        f"[perf] use_amp={use_amp}, "
        f"hard_cls_diag_every_n_steps={hard_cls_diag_every_n_steps}, "
        f"num_workers={num_workers}, pin_memory={device.type == 'cuda'}"
    )

    # ---------------------------------------------------------
    # Optimizer / Scheduler / EarlyStopper
    # ---------------------------------------------------------
    opt = build_optimizer(
        t.optimizer, model.parameters(), t.learning_rate, t.weight_decay,
    )
    sched = build_scheduler(
        t.lr_scheduler, opt, t.lr_patience, t.lr_factor, t.num_epochs,
    )
    stopper = EarlyStopper(
        t.early_stopping_patience,
        mode="max" if "acc" in t.early_stopping_metric else "min",
    )

    best_ckpt = os.path.join(t.checkpoint_dir, "vae_best.pt")
    best_val_acc = -1.0
    # tracks whatever selection metric is actually driving checkpoint choice
    # (val_hard_cls_acc when classifier loss is on, else val_token_acc)
    best_selection_metric = -1.0

    # ---------------------------------------------------------
    # TensorBoard
    # ---------------------------------------------------------
    tb_dir = os.path.join(t.log_dir, "vae_tb")
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_dir)
    print(f"[tensorboard] logging to {tb_dir}")
    print(f"[tensorboard] run:  tensorboard --logdir {tb_dir}")

    # ---------------------------------------------------------
    # Resume
    # ---------------------------------------------------------
    start_epoch = 1

    if os.path.isfile(best_ckpt):
        print()
        print("=" * 70)
        print("[resume] Found existing VAE best checkpoint")
        print(f"[resume] {best_ckpt}")
        print("=" * 70)
        try:
            (model, opt, saved_epoch, saved_val_loss, saved_val_acc) = load_checkpoint(
                model, opt, best_ckpt, device,
            )
            start_epoch = saved_epoch + 1
            if saved_val_acc is not None:
                best_val_acc = saved_val_acc
                # NOTE: old checkpoints only recorded val_token_acc, not the
                # new hard-cls selection metric. best_selection_metric stays
                # at -1.0 so the next epoch's hard accuracy is guaranteed to
                # "win" once and re-save best_ckpt under the new criterion.
                # This is expected on the first resume after upgrading.
            print(f"[resume] Saved epoch      : {saved_epoch}")
            print(f"[resume] Saved val loss   : {saved_val_loss}")
            print(f"[resume] Saved val acc    : {saved_val_acc}")
            print(f"[resume] Continuing from : epoch {start_epoch}")
            print(f"[resume] Target epoch     : {t.num_epochs}")
        except Exception as e:
            print()
            print("[resume] WARNING: Could not load checkpoint.")
            print(f"[resume] Reason: {e}")
            print("[resume] Starting training from epoch 1.")
            print()
            start_epoch = 1
            best_val_acc = -1.0
    else:
        print()
        print("[train] No existing best checkpoint found.")
        print("[train] Starting from epoch 1.")
        print()

    if start_epoch > t.num_epochs:
        print()
        print("=" * 70)
        print("[train] Saved checkpoint has already reached target epochs.")
        print(f"[train] Saved epoch : {start_epoch - 1}")
        print(f"[train] Target      : {t.num_epochs}")
        print("[train] Skipping training.")
        print("=" * 70)
        print()
    else:
        for epoch in range(start_epoch, t.num_epochs + 1):

            model.train()

            # KL annealing
            kl_weight = t.kl_weight
            if t.get("kl_anneal_epochs", 0):
                kl_weight = t.kl_weight * min(1.0, epoch / t.kl_anneal_epochs)

            running_loss = 0.0
            running_acc = 0.0
            running_cls_loss = 0.0
            running_cls_correct = 0
            running_n = 0

            # per-class: 0 = benign, 1 = malicious
            tok_correct = [0, 0]
            tok_total   = [0, 0]
            cls_correct = [0, 0]
            cls_total   = [0, 0]
            hard_cls_correct = [0, 0]   # diagnostic: real argmax->embedding path
            hard_cls_total   = [0, 0]

            gumbel_tau = gumbel_tau_for_epoch(
                epoch, gumbel_tau_start, gumbel_tau_min, gumbel_anneal_epochs
            )

            pbar = tqdm(train_loader, desc=f"[vae] epoch {epoch}/{t.num_epochs}")

            for step, (x, label) in enumerate(pbar):
                x = x.to(device, non_blocking=True)
                label = label.to(device, non_blocking=True)

                # mild attack-agnostic input noise
                x_in = apply_input_noise(
                    x, vocab.pad_id, vocab.unk_id,
                    input_noise_prob, vocab.size,
                )

                opt.zero_grad(set_to_none=True)

                with autocast(device.type, enabled=use_amp):
                    logits, mu, logvar, z = model(x_in)

                    loss, recon, kl = vae_loss(
                        logits, x, mu, logvar, vocab.pad_id, kl_weight,
                        recon_class_weights=recon_class_weights,
                        labels=label,
                    )

                    cls_loss_val = None
                    cls_acc_batch = None

                    if use_classifier_loss:
                        # --- soft path (existing) ---
                        purified_probs = torch.softmax(logits, dim=-1)
                        soft_cls_logits = classifier_forward_from_probs(
                            classifier, purified_probs
                        )
                        soft_cls_loss = nn.functional.cross_entropy(
                            soft_cls_logits, label, weight=cls_class_weights
                        )

                        if use_gumbel:
                            # --- Gumbel-Softmax path: near-discrete, still differentiable ---
                            gumbel_probs = gumbel_softmax_sample(
                                logits, tau=gumbel_tau, hard=gumbel_hard
                            )
                            gumbel_cls_logits = classifier_forward_from_probs(
                                classifier, gumbel_probs
                            )
                            gumbel_cls_loss = nn.functional.cross_entropy(
                                gumbel_cls_logits, label, weight=cls_class_weights
                            )
                            cls_loss = (
                                (1.0 - gumbel_cls_weight) * soft_cls_loss
                                + gumbel_cls_weight * gumbel_cls_loss
                            )
                            # report accuracy off the Gumbel logits: closer to
                            # what actually predicts inference-time behavior
                            cls_logits_for_metrics = gumbel_cls_logits
                        else:
                            cls_loss = soft_cls_loss
                            cls_logits_for_metrics = soft_cls_logits

                        loss = loss + cls_weight * cls_loss

                # everything below is metrics/bookkeeping -- kept outside
                # autocast since .item()/argmax on already-computed tensors
                # don't need reduced precision, and some ops (bincount-style
                # masking) are safer/cheaper in fp32.
                if use_classifier_loss:
                    cls_loss_val = cls_loss.item()
                    cls_pred = cls_logits_for_metrics.argmax(dim=1)
                    cls_acc_batch = (cls_pred == label).float().mean().item()

                    for c in (0, 1):
                        mask = (label == c)
                        n_c = mask.sum().item()
                        if n_c > 0:
                            cls_correct[c] += (cls_pred[mask] == label[mask]).sum().item()
                            cls_total[c]   += n_c

                    # --- pure-diagnostic hard-token accuracy (no grad, not in loss) ---
                    # This is the number that should actually track inference FPR.
                    # Throttled by hard_cls_diag_every_n_steps (default 1 = every
                    # step, identical to original behavior).
                    if step % hard_cls_diag_every_n_steps == 0:
                        hard_ids = logits.argmax(dim=-1)
                        with autocast(device.type, enabled=use_amp):
                            hard_cls_logits = classifier_forward_from_hard_ids(classifier, hard_ids)
                        hard_pred = hard_cls_logits.argmax(dim=1)
                        for c in (0, 1):
                            mask = (label == c)
                            n_c = mask.sum().item()
                            if n_c > 0:
                                hard_cls_correct[c] += (hard_pred[mask] == label[mask]).sum().item()
                                hard_cls_total[c]   += n_c

                scaler.scale(loss).backward()
                if t.grad_clip_norm:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip_norm)
                scaler.step(opt)
                scaler.update()

                # overall + per-class token accuracy (against clean target)
                acc = token_accuracy(logits, x, vocab.pad_id)
                preds = logits.argmax(dim=-1)
                pad_mask = (x != vocab.pad_id)
                for c in (0, 1):
                    sample_mask = (label == c).unsqueeze(1) & pad_mask
                    tok_correct[c] += ((preds == x) & sample_mask).sum().item()
                    tok_total[c]   += sample_mask.sum().item()

                running_loss += loss.item() * x.size(0)
                running_acc  += acc * x.size(0)
                if cls_loss_val is not None:
                    running_cls_loss    += cls_loss_val * x.size(0)
                    running_cls_correct += cls_acc_batch * x.size(0)
                running_n += x.size(0)

                postfix = dict(
                    loss=loss.item(), recon=recon, kl=kl,
                    kl_w=kl_weight, tok_acc=acc,
                )
                if cls_loss_val is not None:
                    postfix["cls_loss"] = cls_loss_val
                    postfix["cls_acc"]  = cls_acc_batch
                if use_gumbel:
                    postfix["tau"] = gumbel_tau
                pbar.set_postfix(**postfix)

            # ---------- epoch aggregates ----------
            train_loss = running_loss / len(datasets["train"])
            train_acc  = running_acc  / len(datasets["train"])

            tok_acc_benign    = tok_correct[0] / max(tok_total[0], 1)
            tok_acc_malicious = tok_correct[1] / max(tok_total[1], 1)

            cls_acc_benign = cls_acc_malicious = None
            hard_cls_acc_benign = hard_cls_acc_malicious = None
            if use_classifier_loss and running_n:
                cls_acc_benign    = cls_correct[0] / max(cls_total[0], 1)
                cls_acc_malicious = cls_correct[1] / max(cls_total[1], 1)
                hard_cls_acc_benign    = hard_cls_correct[0] / max(hard_cls_total[0], 1)
                hard_cls_acc_malicious = hard_cls_correct[1] / max(hard_cls_total[1], 1)

            val_loss, val_acc, val_hard_cls_acc = evaluate(
                model, val_loader, device, vocab.pad_id,
                classifier=classifier if use_classifier_loss else None,
                use_amp=use_amp,
            )
            val_hard_cls_acc_benign = val_hard_cls_acc_malicious = None
            if val_hard_cls_acc is not None:
                val_hard_cls_acc_benign, val_hard_cls_acc_malicious = val_hard_cls_acc

            epoch_metrics = {
                "train_loss": train_loss,
                "train_token_acc": train_acc,
                "train_tok_acc_benign": tok_acc_benign,
                "train_tok_acc_malicious": tok_acc_malicious,
                "val_loss": val_loss,
                "val_token_acc": val_acc,
            }
            if use_classifier_loss and running_n:
                epoch_metrics["train_cls_loss"] = running_cls_loss / running_n
                epoch_metrics["train_cls_acc_overall"] = running_cls_correct / running_n
                epoch_metrics["train_cls_acc_benign"] = cls_acc_benign
                epoch_metrics["train_cls_acc_malicious"] = cls_acc_malicious
                epoch_metrics["train_hard_cls_acc_benign"] = hard_cls_acc_benign
                epoch_metrics["train_hard_cls_acc_malicious"] = hard_cls_acc_malicious
                if val_hard_cls_acc_benign is not None:
                    epoch_metrics["val_hard_cls_acc_benign"] = val_hard_cls_acc_benign
                    epoch_metrics["val_hard_cls_acc_malicious"] = val_hard_cls_acc_malicious

            print_metrics(f"epoch {epoch}", epoch_metrics)

            if use_classifier_loss and cls_acc_benign is not None:
                print(
                    f"  [per-class] tok_acc       B={tok_acc_benign:.4f}  "
                    f"M={tok_acc_malicious:.4f}"
                )
                print(
                    f"  [soft]      cls_acc_on_recon  B={cls_acc_benign:.4f}  "
                    f"M={cls_acc_malicious:.4f}"
                )
                print(
                    f"  [hard-train]cls_acc_on_recon  B={hard_cls_acc_benign:.4f}  "
                    f"M={hard_cls_acc_malicious:.4f}"
                    + ("  (subsampled)" if hard_cls_diag_every_n_steps > 1 else "")
                )
                if val_hard_cls_acc_benign is not None:
                    print(
                        f"  [hard-val]  cls_acc_on_recon  B={val_hard_cls_acc_benign:.4f}  "
                        f"M={val_hard_cls_acc_malicious:.4f}"
                    )
                if use_gumbel:
                    print(f"  [gumbel]    tau={gumbel_tau:.4f}  hard={gumbel_hard}")

            # ---------- TensorBoard ----------
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("token_acc/train_overall", train_acc, epoch)
            writer.add_scalar("token_acc/val", val_acc, epoch)
            writer.add_scalar("token_acc/train_benign", tok_acc_benign, epoch)
            writer.add_scalar("token_acc/train_malicious", tok_acc_malicious, epoch)

            if use_classifier_loss and cls_acc_benign is not None:
                writer.add_scalar(
                    "cls_acc_on_recon_soft/overall",
                    running_cls_correct / running_n, epoch,
                )
                writer.add_scalar("cls_acc_on_recon_soft/benign", cls_acc_benign, epoch)
                writer.add_scalar("cls_acc_on_recon_soft/malicious", cls_acc_malicious, epoch)
                writer.add_scalar("cls_acc_on_recon_hard/train_benign", hard_cls_acc_benign, epoch)
                writer.add_scalar("cls_acc_on_recon_hard/train_malicious", hard_cls_acc_malicious, epoch)
                if val_hard_cls_acc_benign is not None:
                    writer.add_scalar("cls_acc_on_recon_hard/val_benign", val_hard_cls_acc_benign, epoch)
                    writer.add_scalar("cls_acc_on_recon_hard/val_malicious", val_hard_cls_acc_malicious, epoch)
                writer.add_scalar("loss/cls", running_cls_loss / running_n, epoch)
                if use_gumbel:
                    writer.add_scalar("gumbel/tau", gumbel_tau, epoch)

            writer.add_scalar("kl_weight", kl_weight, epoch)
            writer.flush()

            # ---------- scheduler ----------
            if sched is not None:
                if t.lr_scheduler == "reduce_on_plateau":
                    sched.step(val_loss)
                else:
                    sched.step()

            # ---------- checkpoint-selection metric ----------
            # Previously this was always val_acc (plain token reconstruction
            # accuracy), which never looked at the classifier at all -- so
            # "best" could easily be a checkpoint that reconstructs well but
            # is bad for hard-benign FPR. When classifier loss is on and we
            # have hard val numbers, select on the WORSE of the two classes'
            # hard accuracy, so we never save a checkpoint that improved one
            # class by trading away the other.
            if use_classifier_loss and val_hard_cls_acc_benign is not None:
                selection_metric = min(val_hard_cls_acc_benign, val_hard_cls_acc_malicious)
                selection_name = "val_hard_cls_acc (min of benign/malicious)"
            else:
                selection_metric = val_acc
                selection_name = "val_token_acc"

            # ---------- best checkpoint ----------
            if selection_metric > best_selection_metric:
                best_selection_metric = selection_metric
                best_val_acc = val_acc
                save_checkpoint(
                    model=model, optimizer=opt, epoch=epoch, path=best_ckpt,
                    val_loss=val_loss, val_acc=val_acc,
                )
                print(
                    f"[best] New best {selection_name}: {selection_metric:.6f}  "
                    f"(val_token_acc={val_acc:.6f})"
                )

            # ---------- periodic checkpoint ----------
            if epoch % cfg.logging.save_every_n_epochs == 0:
                epoch_ckpt = os.path.join(t.checkpoint_dir, f"vae_epoch{epoch}.pt")
                save_checkpoint(
                    model=model, optimizer=opt, epoch=epoch, path=epoch_ckpt,
                    val_loss=val_loss, val_acc=val_acc,
                )

            # ---------- early stopping ----------
            # Track the same selection_metric so early stopping doesn't fire
            # based on a plateau in val_token_acc while hard-benign accuracy
            # is still improving (or vice versa).
            if use_classifier_loss and val_hard_cls_acc_benign is not None:
                metric_val = selection_metric
            else:
                metric_val = (
                    val_acc if "acc" in t.early_stopping_metric else val_loss
                )
            if stopper.step(metric_val):
                print(
                    f"[early stop] no improvement in "
                    f"{t.early_stopping_patience} epochs, stopping."
                )
                break

        writer.close()

    # ---------------------------------------------------------
    # Final evaluation
    # ---------------------------------------------------------
    test_loss, test_acc, test_hard_cls_acc = evaluate(
        model, test_loader, device, vocab.pad_id,
        classifier=classifier if use_classifier_loss else None,
        use_amp=use_amp,
    )

    final_metrics = {
        "best_val_token_acc": best_val_acc,
        "best_selection_metric": best_selection_metric,
        "final_test_loss": test_loss,
        "final_test_token_acc": test_acc,
    }
    if test_hard_cls_acc is not None:
        final_metrics["final_test_hard_cls_acc_benign"] = test_hard_cls_acc[0]
        final_metrics["final_test_hard_cls_acc_malicious"] = test_hard_cls_acc[1]

    print()
    print_metrics("vae training complete", final_metrics)


if __name__ == "__main__":
    main()