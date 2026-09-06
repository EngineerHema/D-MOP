"""
Before/after comparison: real tokens straight to the frozen classifier, vs.
real tokens -> VAE encode -> decode -> classifier ("purified" round-trip).

Reports overall AND per-class (benign/malicious) accuracy before and after,
plus the accuracy drop per class. Uses the same hard-path forward
(classifier_forward_from_hard_ids: argmax ids -> embedding lookup, no soft
blending) that train_vae.py uses for its val/test hard-cls diagnostics, so
numbers here are directly comparable to what training reported.

Usage:
    python evaluate.py --config configs/vae_config.yaml
    python evaluate.py --config configs/vae_config.yaml --checkpoint path/to/vae_epoch12.pt

Rewritten against the CURRENT api (config_loader.load_config, data.build_datasets,
models.VAE, inference.build_classifier, utils.load_checkpoint(model, optimizer,
path, device)). This replaces an earlier version that imported a nonexistent
`config as C` module, a nonexistent `get_train_test`, and a `Classifier` class
directly from `models` -- all leftovers from before the manifest/opcode-dir
refactor.
"""

import argparse
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import build_datasets
from models import VAE
from inference import build_classifier
from utils import load_checkpoint, print_metrics, build_optimizer
from hf_stream import ShardLocalEvalBatchSampler
from train_vae import CLASSES, accumulate_by_class, classifier_forward_from_hard_ids


def build_test_loader(cfg, datasets, device):
    """Mirrors train_vae.py's test_loader construction, including the
    HF-streaming shard-local sampler path, so evaluate.py sees the exact
    same batching train_vae.py's final test-set evaluation does."""
    t = cfg.training
    num_workers = t.num_workers
    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    if cfg.data.get("use_hf_streaming", False):
        shards_in_flight = int(cfg.data.get("shards_in_flight", 2))
        test_batch_sampler = ShardLocalEvalBatchSampler(
            datasets["test"].indexed, batch_size=t.batch_size, shards_in_flight=shards_in_flight,
        )
        return DataLoader(datasets["test"], batch_sampler=test_batch_sampler, **loader_kwargs)

    return DataLoader(datasets["test"], batch_size=t.batch_size, **loader_kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vae_config.yaml")
    parser.add_argument(
        "--checkpoint", default=None,
        help="Path to a VAE checkpoint. Defaults to <checkpoint_dir>/vae_best.pt from the config.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    t = cfg.training
    device = resolve_device(t.device)

    datasets, vocab = build_datasets(cfg.data)
    test_loader = build_test_loader(cfg, datasets, device)

    # ---------------------------------------------------------
    # Load frozen classifier (build_classifier loads its own checkpoint
    # internally, same as train_vae.py -- no separate load_checkpoint call
    # needed here).
    # ---------------------------------------------------------
    classifier = build_classifier(cfg, vocab, device)
    classifier.eval()
    for p in classifier.parameters():
        p.requires_grad = False

    # ---------------------------------------------------------
    # Load VAE checkpoint. load_checkpoint's signature requires an
    # optimizer instance even though we don't use its state here.
    # ---------------------------------------------------------
    ckpt_path = args.checkpoint or os.path.join(t.checkpoint_dir, "vae_best.pt")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"VAE checkpoint not found: {ckpt_path}")

    model = VAE(vocab.size, vocab.pad_id, cfg).to(device)
    opt = build_optimizer(t.optimizer, model.parameters(), t.learning_rate, t.weight_decay)
    model, opt, ckpt_epoch, ckpt_val_loss, ckpt_val_acc = load_checkpoint(model, opt, ckpt_path, device)
    model.eval()
    print(f"[evaluate] loaded {ckpt_path} (epoch={ckpt_epoch}, val_loss={ckpt_val_loss}, val_acc={ckpt_val_acc})")

    # ---------------------------------------------------------
    # Before/after pass
    # ---------------------------------------------------------
    before_correct, before_total = [0, 0], [0, 0]
    after_correct, after_total = [0, 0], [0, 0]

    with torch.no_grad():
        for x, label in tqdm(test_loader, desc="[evaluate] before/after"):
            x, label = x.to(device), label.to(device)

            # Before: real tokens straight to the frozen classifier.
            pred_before = classifier_forward_from_hard_ids(classifier, x).argmax(dim=1)
            accumulate_by_class(before_correct, before_total, pred_before == label, lambda c: label == c)

            # After: real tokens -> VAE encode/decode -> classifier.
            logits, mu, logvar, z = model(x)
            recon_ids = logits.argmax(dim=-1)
            pred_after = classifier_forward_from_hard_ids(classifier, recon_ids).argmax(dim=1)
            accumulate_by_class(after_correct, after_total, pred_after == label, lambda c: label == c)

    acc_before = sum(before_correct) / max(sum(before_total), 1)
    acc_after = sum(after_correct) / max(sum(after_total), 1)

    acc_before_by_class = {c: before_correct[c] / max(before_total[c], 1) for c in CLASSES}
    acc_after_by_class = {c: after_correct[c] / max(after_total[c], 1) for c in CLASSES}

    print_metrics("before/after VAE round-trip (overall)", {
        "accuracy_real_tokens": acc_before,
        "accuracy_after_vae_roundtrip": acc_after,
        "accuracy_drop": acc_before - acc_after,
    })
    print_metrics("before/after VAE round-trip (benign, class 0)", {
        "accuracy_real_tokens": acc_before_by_class[0],
        "accuracy_after_vae_roundtrip": acc_after_by_class[0],
        "accuracy_drop": acc_before_by_class[0] - acc_after_by_class[0],
    })
    print_metrics("before/after VAE round-trip (malicious, class 1)", {
        "accuracy_real_tokens": acc_before_by_class[1],
        "accuracy_after_vae_roundtrip": acc_after_by_class[1],
        "accuracy_drop": acc_before_by_class[1] - acc_after_by_class[1],
    })


if __name__ == "__main__":
    main()