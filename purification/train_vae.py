"""
Train the VAE. All hyperparameters/paths come from configs/vae_config.yaml.
Usage:
    python train_vae.py --config configs/vae_config.yaml

Resume: if vae_best.pt exists, resumes from saved_epoch + 1 automatically.
t.num_epochs is the TOTAL target epoch count.

CLASSIFIER-GUIDED PURIFICATION LOSS (attack-agnostic, optional)
Set training.use_classifier_loss: true to add a second signal on top of
recon+KL, trained on CLEAN samples only (no perturbation step):
    1. optional mild input noise (input_noise_prob) on clean x
    2. encode -> decode -> "purified" reconstruction logits
    3. softmax / Gumbel logits -> differentiable classifier forward -> cls_loss
    total_loss = weighted_recon + kl_weight*kl + cls_weight*cls_loss

Supports Focal Loss + soft→hard Gumbel curriculum, plus a
reconstruction-only warmup (training.cls_warmup_epochs) so classifier
loss doesn't touch the latent space until the VAE can already reconstruct
opcode sequences reasonably well. Without this, cls_weight can dominate
from epoch 1 and the model finds degenerate reconstructions that satisfy
the classifier without encoding real sequence structure -- token accuracy
stalls low (e.g. ~0.3) even though classifier accuracy on reconstructions
looks deceptively OK.

CURRICULUM TIMING -- gumbel_switch_epoch and cls_weight_after_switch are
measured in epochs SINCE CLASSIFIER GUIDANCE ACTIVATED (i.e. since warmup
ended), not in absolute epoch numbers. This matters whenever
cls_warmup_epochs is close to or exceeds gumbel_switch_epoch's absolute
value: comparing against the absolute epoch number means the "switch to
hard Gumbel + full weight" transition can end up landing on literally the
FIRST classifier-active epoch (skipping the intended soft-gumbel ramp-in
entirely), which is what happened in the run that crashed -- warmup ran
15 epochs, classifier loss activated at epoch 16, and since
16 > gumbel_switch_epoch(10) the very first classifier-active step already
ran in hard mode with the full switched cls_weight target. Hard argmax-like
sampling + a heavily class-weighted focal loss right as classifier
gradients first reach the latent space produced a huge, badly-conditioned
loss spike (train_cls_loss ~24), which blew up KL (observed 1e4+) and went
non-finite the very next step.

NUMERICAL STABILITY -- recon+KL (like the classifier-loss path already did)
now run in forced fp32, and logvar is clamped before computing KL. exp(logvar)
is exactly the kind of op that overflows in fp16 once classifier-loss
gradients push the encoder's variance head around; clamping keeps KL bounded
regardless of upstream pressure.
"""

import argparse
import math
import os
from collections import Counter

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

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


def get_dataset_labels(dataset):
    """Return each sample's int label from a dataset built by build_datasets()."""
    rows = getattr(dataset, "samples", None)
    if rows is None:
        rows = getattr(dataset, "indexed", None)
    if rows is None:
        raise AttributeError(
            f"{type(dataset).__name__} has neither .samples nor .indexed -- "
            "don't know how to read per-sample labels for balanced sampling."
        )
    return [label for _, label, _ in rows]


def accumulate_by_class(correct, total, is_correct, class_of):
    """Add per-class hit/total counts in place."""
    for c in CLASSES:
        m = class_of(c)
        n_c = m.sum().item()
        if n_c:
            correct[c] += (is_correct & m).sum().item()
            total[c] += n_c


def vae_loss(logits, target_ids, mu, logvar, pad_id, kl_weight,
             recon_class_weights=None, labels=None):
    """Standard VAE loss with optional per-class reconstruction weighting.

    Caller is expected to pass fp32 tensors (see main()'s forced-fp32 block)
    -- exp(logvar) below overflows easily in fp16 once logvar drifts, which
    is part of what caused the kl=1e4+ -> nan cascade in the crashed run.
    """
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

    # FIX: clamp logvar before computing KL. Without this, exp(logvar) can
    # blow up when classifier-loss gradients push the encoder's variance
    # head to large values (observed: kl reaching 1e4+ right when classifier
    # loss activated, immediately followed by a non-finite loss). Clamping
    # keeps KL numerically bounded regardless of upstream pressure, at the
    # cost of slightly biasing KL for genuinely extreme logvar values (rare
    # in a healthy encoder -- if you see this clamp binding a lot in
    # TensorBoard, that's itself a signal something upstream is unstable).
    logvar_clamped = logvar.clamp(min=-10.0, max=10.0)
    kl = -0.5 * torch.mean(1 + logvar_clamped - mu.pow(2) - logvar_clamped.exp())
    return recon + kl_weight * kl, recon.item(), kl.item()


def token_accuracy(logits, target_ids, pad_id):
    preds = logits.argmax(dim=-1)
    mask = target_ids != pad_id
    correct = ((preds == target_ids) & mask).sum().item()
    return correct / max(mask.sum().item(), 1)


def apply_input_noise(x, pad_id, unk_id, noise_prob, vocab_size):
    """With probability noise_prob, replace a non-pad token with <UNK>."""
    if noise_prob <= 0.0:
        return x
    noise_mask = (torch.rand_like(x, dtype=torch.float) < noise_prob) & (x != pad_id)
    x_noisy = x.clone()
    x_noisy[noise_mask] = unk_id
    return x_noisy


def focal_loss(logits, targets, weight=None, gamma=2.0):
    """Focal Loss = (1 - pt)^gamma * CE"""
    ce = nn.functional.cross_entropy(logits, targets, weight=weight, reduction="none")
    pt = torch.exp(-ce)
    loss = ((1.0 - pt) ** gamma) * ce
    return loss.mean()


def _classifier_forward(classifier, embeds):
    """Shared conv -> lstm -> head forward given (B, T, E) embeddings."""
    x = embeds.transpose(1, 2)
    branch_outputs = [classifier.conv_activation(conv(x)) for conv in classifier.conv_branches]
    x = classifier.conv_dropout(torch.cat(branch_outputs, dim=1)).transpose(1, 2)
    _, (h_n, _) = classifier.lstm(x)
    final_hidden = (
        torch.cat([h_n[-2], h_n[-1]], dim=1) if classifier.lstm.bidirectional else h_n[-1]
    )
    return classifier.classifier(final_hidden)


def classifier_forward_from_probs(classifier, probs):
    """Differentiable forward through the FROZEN classifier given token probabilities."""
    return _classifier_forward(classifier, probs @ classifier.embedding.weight)


@torch.no_grad()
def classifier_forward_from_hard_ids(classifier, hard_ids):
    """Diagnostic-only forward using real argmax -> embedding lookup path."""
    return _classifier_forward(classifier, classifier.embedding(hard_ids))


def gumbel_softmax_sample(logits, tau, hard=False):
    """hard=True → straight-through estimator."""
    return nn.functional.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)


def gumbel_tau_for_epoch(epoch, tau_start, tau_min, anneal_epochs):
    """Linear anneal in log-space from tau_start down to tau_min."""
    if anneal_epochs <= 0:
        return tau_min
    progress = min(1.0, epoch / anneal_epochs)
    log_tau = math.log(tau_start) + progress * (math.log(tau_min) - math.log(tau_start))
    return max(tau_min, math.exp(log_tau))


@torch.no_grad()
def evaluate(model, loader, device, pad_id, classifier=None, use_amp=False):
    """Returns (loss, token_acc, hard_cls_acc_by_class or None)."""
    model.eval()
    total_loss = total_acc = 0.0
    n = 0
    hard_correct, hard_total = [0, 0], [0, 0]
    amp_enabled = use_amp and device.type == "cuda"

    for x, label in loader:
        x, label = x.to(device, non_blocking=True), label.to(device, non_blocking=True)
        with autocast(device.type, enabled=amp_enabled):
            logits, mu, logvar, z = model(x)
        # eval-time loss doesn't need the fp32 forcing (no backward pass to
        # protect), but stays consistent with the training-time computation.
        loss, _, _ = vae_loss(logits.float(), x, mu.float(), logvar.float(), pad_id, kl_weight=0.0)
        total_loss += loss.item() * x.size(0)
        total_acc += token_accuracy(logits, x, pad_id) * x.size(0)
        n += x.size(0)

        if classifier is not None:
            hard_ids = logits.argmax(dim=-1)
            with autocast(device.type, enabled=amp_enabled):
                hard_pred = classifier_forward_from_hard_ids(classifier, hard_ids).argmax(dim=1)
            accumulate_by_class(hard_correct, hard_total, hard_pred == label, lambda c: label == c)

    hard_acc = None
    if classifier is not None:
        hard_acc = (hard_correct[0] / max(hard_total[0], 1), hard_correct[1] / max(hard_total[1], 1))
    return total_loss / max(n, 1), total_acc / max(n, 1), hard_acc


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

    # Focal Loss
    use_focal_loss = bool(t.get("use_focal_loss", False))
    focal_gamma = float(t.get("focal_gamma", 2.0))

    # Perf knobs
    use_amp = bool(t.get("use_amp", True)) and device.type == "cuda"
    scaler = GradScaler(device.type, enabled=use_amp)
    hard_cls_diag_every_n_steps = int(t.get("hard_cls_diag_every_n_steps", 1))

    # Gumbel settings
    use_gumbel = bool(t.get("use_gumbel", False))
    gumbel_hard = bool(t.get("gumbel_hard", False))
    gumbel_tau_start = float(t.get("gumbel_tau_start", 1.0))
    gumbel_tau_min = float(t.get("gumbel_tau_min", 0.5))
    gumbel_anneal_epochs = int(t.get("gumbel_anneal_epochs", 30))
    gumbel_cls_weight = float(t.get("gumbel_cls_weight", 0.5))
    # NOTE: gumbel_switch_epoch is counted in epochs SINCE classifier
    # guidance activated (see module docstring CURRICULUM TIMING) -- NOT an
    # absolute epoch number. This is a behavior change from before.
    gumbel_switch_epoch = int(t.get("gumbel_switch_epoch", 9999))
    cls_weight_after_switch = float(t.get("cls_weight_after_switch", cls_weight))
    cls_weight_anneal_epochs = int(t.get("cls_weight_anneal_epochs", 0))

    # ---------------------------------------------------------
    # Reconstruction-only warmup
    # Classifier loss stays fully OFF for the first cls_warmup_epochs, so
    # the VAE has to learn to reconstruct opcode sequences before any
    # classifier gradient reaches the latent space. `classifier_active`
    # is recomputed each epoch below and used everywhere use_classifier_loss
    # previously gated the *live training step / this-epoch metrics* --
    # `use_classifier_loss` itself still controls one-time setup (building
    # the frozen classifier, etc.) since that has to exist before warmup
    # ends too.
    # ---------------------------------------------------------
    cls_warmup_epochs = int(t.get("cls_warmup_epochs", 0))

    # ---------------------------------------------------------
    # Datasets + class-balanced sampling
    # ---------------------------------------------------------
    datasets, vocab = build_datasets(cfg.data)
    train_labels = get_dataset_labels(datasets["train"])
    class_counts = Counter(train_labels)
    print(f"[balance] train class counts (raw): {dict(class_counts)}")

    class_weights = {label: 1.0 / count for label, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in train_labels]

    # ---------------------------------------------------------
    # DataLoaders
    # ---------------------------------------------------------
    num_workers = t.num_workers
    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    if cfg.data.get("use_hf_streaming", False):
        shards_in_flight = int(cfg.data.get("shards_in_flight", 2))

        train_batch_sampler = ShardLocalBatchSampler(
            datasets["train"].indexed, sample_weights,
            batch_size=t.batch_size, shards_in_flight=shards_in_flight,
        )
        train_loader = DataLoader(datasets["train"], batch_sampler=train_batch_sampler, **loader_kwargs)
        print(f"[streaming] train: ShardLocalBatchSampler, shards_in_flight={train_batch_sampler.shards_in_flight}")

        val_batch_sampler = ShardLocalEvalBatchSampler(
            datasets["val"].indexed, batch_size=t.batch_size, shards_in_flight=shards_in_flight,
        )
        val_loader = DataLoader(datasets["val"], batch_sampler=val_batch_sampler, **loader_kwargs)
        print(
            f"[streaming] validation: ShardLocalEvalBatchSampler, "
            f"shards_in_flight={val_batch_sampler.shards_in_flight}, samples={len(datasets['val'])}"
        )

        test_batch_sampler = ShardLocalEvalBatchSampler(
            datasets["test"].indexed, batch_size=t.batch_size, shards_in_flight=shards_in_flight,
        )
        test_loader = DataLoader(datasets["test"], batch_sampler=test_batch_sampler, **loader_kwargs)
        print(
            f"[streaming] test: ShardLocalEvalBatchSampler, "
            f"shards_in_flight={test_batch_sampler.shards_in_flight}, samples={len(datasets['test'])}"
        )
    else:
        train_sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_labels), replacement=True)
        train_loader = DataLoader(datasets["train"], batch_size=t.batch_size, sampler=train_sampler, **loader_kwargs)
        val_loader = DataLoader(datasets["val"], batch_size=t.batch_size, **loader_kwargs)
        test_loader = DataLoader(datasets["test"], batch_size=t.batch_size, **loader_kwargs)

    # ---------------------------------------------------------
    # Model + frozen classifier
    # ---------------------------------------------------------
    model = VAE(vocab.size, vocab.pad_id, cfg).to(device)

    classifier = None
    if use_classifier_loss:
        classifier = build_classifier(cfg, vocab, device)
        for p in classifier.parameters():
            p.requires_grad = False
        classifier.train()  # cudnn RNN backward needs train mode
        for m in classifier.modules():
            if isinstance(m, nn.Dropout):
                m.eval()  # force Dropout to eval
        print(
            f"[classifier-loss] enabled, cls_weight={cls_weight}, "
            f"cls_class_weights={cls_class_weights_cfg}, "
            f"recon_class_weights={recon_class_weights_cfg}, "
            f"input_noise_prob={input_noise_prob}, "
            f"use_focal_loss={use_focal_loss}, focal_gamma={focal_gamma}, "
            f"cls_warmup_epochs={cls_warmup_epochs}"
        )

    print(
        f"[perf] use_amp={use_amp}, hard_cls_diag_every_n_steps={hard_cls_diag_every_n_steps}, "
        f"num_workers={num_workers}, pin_memory={device.type == 'cuda'}"
    )

    # ---------------------------------------------------------
    # Optimizer / Scheduler / EarlyStopper
    # ---------------------------------------------------------
    opt = build_optimizer(t.optimizer, model.parameters(), t.learning_rate, t.weight_decay)
    sched = build_scheduler(t.lr_scheduler, opt, t.lr_patience, t.lr_factor, t.num_epochs)
    stopper = EarlyStopper(t.early_stopping_patience, mode="max" if "acc" in t.early_stopping_metric else "min")

    best_ckpt = os.path.join(t.checkpoint_dir, "vae_best.pt")
    best_val_acc = -1.0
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
            model, opt, saved_epoch, saved_val_loss, saved_val_acc = load_checkpoint(
                model, opt, best_ckpt, device
            )
            start_epoch = saved_epoch + 1
            if saved_val_acc is not None:
                best_val_acc = saved_val_acc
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
            kl_weight = t.kl_weight
            if t.get("kl_anneal_epochs", 0):
                kl_weight = t.kl_weight * min(1.0, epoch / t.kl_anneal_epochs)

            # ---------- epoch-level curriculum ----------
            # classifier_active gates the LIVE training-step classifier loss
            # and this epoch's classifier metrics/selection. During warmup
            # it's False even though use_classifier_loss (and the built
            # classifier object) remain True/available for when warmup ends.
            classifier_active = use_classifier_loss and (epoch > cls_warmup_epochs)
            if use_classifier_loss and cls_warmup_epochs > 0 and epoch == cls_warmup_epochs + 1:
                print(
                    f"[curriculum] epoch {epoch}: warmup complete "
                    f"({cls_warmup_epochs} recon-only epochs), classifier loss now active "
                    f"(cls_weight={cls_weight})"
                )
                # The selection metric switches type here (val_token_acc during
                # warmup -> min(val_hard_cls_acc_benign, val_hard_cls_acc_malicious)
                # once classifier loss is active). These are different scales/
                # meanings, so comparing the new metric against the old best is
                # apples-to-oranges: hard-cls accuracy right after activation is
                # expected to start low and will never beat a warmup-phase
                # token-acc value, which would silently block checkpoint saving
                # and confuse early stopping into thinking there's no improvement.
                # Reset both trackers so the classifier-guided phase is judged
                # on its own terms.
                print(
                    f"[curriculum] resetting best_selection_metric and early-stopping "
                    f"baseline (was tracking val_token_acc={best_selection_metric:.4f}, "
                    f"now switching to val_hard_cls_acc)"
                )
                best_selection_metric = -1.0
                stopper = EarlyStopper(
                    t.early_stopping_patience,
                    mode="max" if "acc" in t.early_stopping_metric else "min",
                )
                # keep the warmup-phase best checkpoint as a separate fallback
                # in case the classifier-guided phase never recovers past it
                warmup_best_ckpt = os.path.join(t.checkpoint_dir, "vae_best_warmup.pt")
                if os.path.isfile(best_ckpt):
                    import shutil
                    shutil.copy2(best_ckpt, warmup_best_ckpt)
                    print(f"[curriculum] saved warmup-phase best checkpoint to {warmup_best_ckpt}")

            running_loss = running_acc = running_cls_loss = running_cls_correct = 0.0
            running_n = 0
            tok_correct, tok_total = [0, 0], [0, 0]
            cls_correct, cls_total = [0, 0], [0, 0]
            hard_cls_correct, hard_cls_total = [0, 0], [0, 0]

            gumbel_tau = gumbel_tau_for_epoch(epoch, gumbel_tau_start, gumbel_tau_min, gumbel_anneal_epochs)

            # FIX: count curriculum epochs relative to classifier activation,
            # not absolute epoch number -- see module docstring CURRICULUM
            # TIMING. epochs_since_active is 0 for every epoch up to and
            # including the first classifier-active epoch, then increments
            # from there, regardless of how long cls_warmup_epochs was.
            epochs_since_active = max(0, epoch - cls_warmup_epochs)

            cur_hard = gumbel_hard if epochs_since_active < gumbel_switch_epoch else True
            cur_gumbel_w = gumbel_cls_weight if epochs_since_active < gumbel_switch_epoch else 1.0

            # Target cls_weight for this epoch: full `cls_weight` until
            # epochs_since_active reaches gumbel_switch_epoch, then
            # `cls_weight_after_switch`. On top of that, ramp linearly from 0
            # over the first cls_weight_anneal_epochs epochs after warmup ends,
            # instead of jumping straight to full strength the instant
            # classifier loss activates.
            cls_weight_target = cls_weight if epochs_since_active < gumbel_switch_epoch else cls_weight_after_switch
            if classifier_active and cls_weight_anneal_epochs > 0:
                ramp = min(1.0, epochs_since_active / cls_weight_anneal_epochs)
                cur_cls_weight = cls_weight_target * ramp
            else:
                cur_cls_weight = cls_weight_target

            pbar = tqdm(train_loader, desc=f"[vae] epoch {epoch}/{t.num_epochs}")
            for step, (x, label) in enumerate(pbar):
                x, label = x.to(device, non_blocking=True), label.to(device, non_blocking=True)
                x_in = apply_input_noise(x, vocab.pad_id, vocab.unk_id, input_noise_prob, vocab.size)

                opt.zero_grad(set_to_none=True)

                with autocast(device.type, enabled=use_amp):
                    logits, mu, logvar, z = model(x_in)

                # FIX: force fp32 for recon+KL, same rationale as the
                # classifier-loss path below -- exp(logvar) inside vae_loss's
                # KL term overflows easily in fp16 once classifier-loss
                # gradients push mu/logvar around (observed: kl reaching
                # 1e4+ right as classifier loss activated, then nan the very
                # next step). Model forward itself stays fp16 for speed;
                # only the loss computation is exempted.
                with autocast(device.type, enabled=False):
                    logits_f32 = logits.float()
                    mu_f32 = mu.float()
                    logvar_f32 = logvar.float()
                    # FIX: recon_class_weights only applied once classifier_active.
                    # Previously this was applied unconditionally, including during
                    # the recon-only warmup phase -- but its whole purpose is to
                    # counterbalance cls_class_weights once classifier loss competes
                    # with reconstruction. Applying it during pure-recon warmup just
                    # distorted the warmup objective for no benefit and measurably
                    # lowered the warmup token-acc ceiling (0.335-0.354 vs 0.4256
                    # in the unweighted-warmup run).
                    loss, recon, kl = vae_loss(
                        logits_f32, x, mu_f32, logvar_f32, vocab.pad_id, kl_weight,
                        recon_class_weights=recon_class_weights if classifier_active else None,
                        labels=label,
                    )

                    cls_loss_val = cls_acc_batch = None

                    if classifier_active:
                        # fp32 for the entire classifier-loss path (already
                        # correct before this fix) -- under fp16 autocast this
                        # produced train_loss/train_cls_loss = nan the instant
                        # classifier loss activated -- the
                        # softmax -> embedding matmul -> conv/lstm -> focal-loss
                        # chain is numerically fragile in fp16, especially with
                        # the large benign class weight amplifying already-large
                        # per-sample CE (observed cls_loss values up to ~24).
                        purified_probs = torch.softmax(logits_f32, dim=-1)
                        soft_cls_logits = classifier_forward_from_probs(classifier, purified_probs)

                        if use_focal_loss:
                            soft_cls_loss = focal_loss(
                                soft_cls_logits, label, weight=cls_class_weights, gamma=focal_gamma
                            )
                        else:
                            soft_cls_loss = nn.functional.cross_entropy(
                                soft_cls_logits, label, weight=cls_class_weights
                            )

                        if use_gumbel:
                            gumbel_probs = gumbel_softmax_sample(logits_f32, tau=gumbel_tau, hard=cur_hard)
                            gumbel_cls_logits = classifier_forward_from_probs(classifier, gumbel_probs)

                            if use_focal_loss:
                                gumbel_cls_loss = focal_loss(
                                    gumbel_cls_logits, label, weight=cls_class_weights, gamma=focal_gamma
                                )
                            else:
                                gumbel_cls_loss = nn.functional.cross_entropy(
                                    gumbel_cls_logits, label, weight=cls_class_weights
                                )

                            cls_loss = (1.0 - cur_gumbel_w) * soft_cls_loss + cur_gumbel_w * gumbel_cls_loss
                            cls_logits_for_metrics = gumbel_cls_logits
                        else:
                            cls_loss = soft_cls_loss
                            cls_logits_for_metrics = soft_cls_logits

                        loss = loss + cur_cls_weight * cls_loss

                # Metrics outside autocast
                if classifier_active:
                    cls_loss_val = cls_loss.item()
                    cls_pred = cls_logits_for_metrics.argmax(dim=1)
                    cls_acc_batch = (cls_pred == label).float().mean().item()
                    accumulate_by_class(cls_correct, cls_total, cls_pred == label, lambda c: label == c)

                    if step % hard_cls_diag_every_n_steps == 0:
                        hard_ids = logits.argmax(dim=-1)
                        with autocast(device.type, enabled=use_amp):
                            hard_pred = classifier_forward_from_hard_ids(classifier, hard_ids).argmax(dim=1)
                        accumulate_by_class(
                            hard_cls_correct, hard_cls_total, hard_pred == label, lambda c: label == c
                        )

                scaler.scale(loss).backward()
                unscaled_this_step = False
                if t.grad_clip_norm:
                    scaler.unscale_(opt)
                    unscaled_this_step = True
                    nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip_norm)

                # Safety net. If loss is ever non-finite (nan/inf) -- from this
                # or any other cause -- skip the optimizer step instead of
                # silently applying scaler.step on garbage gradients.
                # GradScaler already skips steps on inf/nan-containing
                # *gradients* internally via scaler.step(), but that alone
                # doesn't stop the loss VALUE itself (and hence logged
                # metrics) from being nan; this makes the failure visible.
                #
                # FIX: previously this branch called neither scaler.step() nor
                # scaler.update() when skipping -- but scaler.unscale_(opt) was
                # already called above whenever grad_clip_norm is set. GradScaler
                # requires a matching update() before the *next* unscale_() call
                # on the same optimizer, or it raises "unscale_() has already
                # been called on this optimizer since the last update()" -- which
                # is exactly what crashed this run the next time a non-finite
                # loss occurred without an intervening successful step. Calling
                # scaler.update() here (with no step()) is the documented way to
                # close out this iteration's unscale; since gradients were
                # garbage anyway, update() will typically shrink the scale
                # factor, which is the correct response to a non-finite loss.
                if not torch.isfinite(loss):
                    print(f"[warn] non-finite loss at epoch {epoch} step {step}: {loss.item()}, skipping step")
                    opt.zero_grad(set_to_none=True)
                    if unscaled_this_step:
                        scaler.update()
                else:
                    scaler.step(opt)
                    scaler.update()

                # Token accuracy
                acc = token_accuracy(logits, x, vocab.pad_id)
                preds = logits.argmax(dim=-1)
                pad_mask = (x != vocab.pad_id)
                accumulate_by_class(
                    tok_correct, tok_total, preds == x,
                    lambda c: (label == c).unsqueeze(1) & pad_mask,
                )

                running_loss += loss.item() * x.size(0)
                running_acc += acc * x.size(0)
                if cls_loss_val is not None:
                    running_cls_loss += cls_loss_val * x.size(0)
                    running_cls_correct += cls_acc_batch * x.size(0)
                running_n += x.size(0)

                postfix = dict(loss=loss.item(), recon=recon, kl=kl, kl_w=kl_weight, tok_acc=acc)
                if cls_loss_val is not None:
                    postfix.update(cls_loss=cls_loss_val, cls_acc=cls_acc_batch, cls_w=round(cur_cls_weight, 3))
                elif use_classifier_loss:
                    postfix["warmup"] = f"{epoch}/{cls_warmup_epochs}"
                if use_gumbel:
                    postfix["tau"] = gumbel_tau
                    postfix["hard"] = int(cur_hard)
                pbar.set_postfix(**postfix)

            # ---------- epoch aggregates ----------
            train_loss = running_loss / len(datasets["train"])
            train_acc = running_acc / len(datasets["train"])
            tok_acc_benign = tok_correct[0] / max(tok_total[0], 1)
            tok_acc_malicious = tok_correct[1] / max(tok_total[1], 1)

            cls_acc_benign = cls_acc_malicious = None
            hard_cls_acc_benign = hard_cls_acc_malicious = None
            if classifier_active and running_n:
                cls_acc_benign = cls_correct[0] / max(cls_total[0], 1)
                cls_acc_malicious = cls_correct[1] / max(cls_total[1], 1)
                hard_cls_acc_benign = hard_cls_correct[0] / max(hard_cls_total[0], 1)
                hard_cls_acc_malicious = hard_cls_correct[1] / max(hard_cls_total[1], 1)

            val_loss, val_acc, val_hard_cls_acc = evaluate(
                model, val_loader, device, vocab.pad_id,
                classifier=classifier if classifier_active else None, use_amp=use_amp,
            )
            val_hard_cls_acc_benign = val_hard_cls_acc_malicious = None
            if val_hard_cls_acc is not None:
                val_hard_cls_acc_benign, val_hard_cls_acc_malicious = val_hard_cls_acc

            epoch_metrics = {
                "train_loss": train_loss, "train_token_acc": train_acc,
                "train_tok_acc_benign": tok_acc_benign, "train_tok_acc_malicious": tok_acc_malicious,
                "val_loss": val_loss, "val_token_acc": val_acc,
            }
            if classifier_active and running_n:
                epoch_metrics.update({
                    "train_cls_loss": running_cls_loss / running_n,
                    "train_cls_acc_overall": running_cls_correct / running_n,
                    "train_cls_acc_benign": cls_acc_benign,
                    "train_cls_acc_malicious": cls_acc_malicious,
                    "train_hard_cls_acc_benign": hard_cls_acc_benign,
                    "train_hard_cls_acc_malicious": hard_cls_acc_malicious,
                })
                if val_hard_cls_acc_benign is not None:
                    epoch_metrics["val_hard_cls_acc_benign"] = val_hard_cls_acc_benign
                    epoch_metrics["val_hard_cls_acc_malicious"] = val_hard_cls_acc_malicious

            print_metrics(f"epoch {epoch}", epoch_metrics)

            if classifier_active and cls_acc_benign is not None:
                print(f"  [per-class] tok_acc       B={tok_acc_benign:.4f}  M={tok_acc_malicious:.4f}")
                print(f"  [soft]      cls_acc_on_recon  B={cls_acc_benign:.4f}  M={cls_acc_malicious:.4f}")
                subsample_note = "  (subsampled)" if hard_cls_diag_every_n_steps > 1 else ""
                print(
                    f"  [hard-train]cls_acc_on_recon  B={hard_cls_acc_benign:.4f}  "
                    f"M={hard_cls_acc_malicious:.4f}{subsample_note}"
                )
                if val_hard_cls_acc_benign is not None:
                    print(
                        f"  [hard-val]  cls_acc_on_recon  B={val_hard_cls_acc_benign:.4f}  "
                        f"M={val_hard_cls_acc_malicious:.4f}"
                    )
                if use_gumbel:
                    print(
                        f"  [gumbel]    tau={gumbel_tau:.4f}  hard={cur_hard}  "
                        f"gumbel_w={cur_gumbel_w:.2f}  (epochs_since_active={epochs_since_active}, "
                        f"switch@{gumbel_switch_epoch} epochs after activation)"
                    )
                print(f"  [cls_weight] current={cur_cls_weight:.4f}  target={cls_weight_target}")
            elif use_classifier_loss:
                print(f"  [warmup] classifier loss inactive ({epoch}/{cls_warmup_epochs}) -- recon-only step")
                print(f"  [per-class] tok_acc       B={tok_acc_benign:.4f}  M={tok_acc_malicious:.4f}")

            # ---------- TensorBoard ----------
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("token_acc/train_overall", train_acc, epoch)
            writer.add_scalar("token_acc/val", val_acc, epoch)
            writer.add_scalar("token_acc/train_benign", tok_acc_benign, epoch)
            writer.add_scalar("token_acc/train_malicious", tok_acc_malicious, epoch)

            if classifier_active and cls_acc_benign is not None:
                writer.add_scalar("cls_acc_on_recon_soft/overall", running_cls_correct / running_n, epoch)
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
                    writer.add_scalar("gumbel/hard", float(cur_hard), epoch)
                    writer.add_scalar("gumbel/cls_weight", cur_gumbel_w, epoch)

            writer.add_scalar("kl_weight", kl_weight, epoch)
            writer.add_scalar("curriculum/classifier_active", float(classifier_active), epoch)
            writer.flush()

            # ---------- scheduler ----------
            if sched is not None:
                if t.lr_scheduler == "reduce_on_plateau":
                    sched.step(val_loss)
                else:
                    sched.step()

            # ---------- checkpoint selection ----------
            if classifier_active and val_hard_cls_acc_benign is not None:
                selection_metric = min(val_hard_cls_acc_benign, val_hard_cls_acc_malicious)
                selection_name = "val_hard_cls_acc (min of benign/malicious)"
            else:
                selection_metric = val_acc
                selection_name = "val_token_acc"

            if selection_metric > best_selection_metric:
                best_selection_metric = selection_metric
                best_val_acc = val_acc
                save_checkpoint(
                    model=model, optimizer=opt, epoch=epoch, path=best_ckpt,
                    val_loss=val_loss, val_acc=val_acc
                )
                print(f"[best] New best {selection_name}: {selection_metric:.6f}  (val_token_acc={val_acc:.6f})")

            if epoch % cfg.logging.save_every_n_epochs == 0:
                epoch_ckpt = os.path.join(t.checkpoint_dir, f"vae_epoch{epoch}.pt")
                save_checkpoint(
                    model=model, optimizer=opt, epoch=epoch, path=epoch_ckpt,
                    val_loss=val_loss, val_acc=val_acc
                )

            # ---------- early stopping ----------
            if classifier_active and val_hard_cls_acc_benign is not None:
                metric_val = selection_metric
            else:
                metric_val = val_acc if "acc" in t.early_stopping_metric else val_loss

            if stopper.step(metric_val):
                print(f"[early stop] no improvement in {t.early_stopping_patience} epochs, stopping.")
                break

        writer.close()

    # ---------------------------------------------------------
    # Final evaluation
    # ---------------------------------------------------------
    test_loss, test_acc, test_hard_cls_acc = evaluate(
        model, test_loader, device, vocab.pad_id,
        classifier=classifier if use_classifier_loss else None, use_amp=use_amp,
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