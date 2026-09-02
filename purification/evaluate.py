"""
Before/after comparison: real tokens straight to classifier, vs.
real tokens -> VAE encode -> decode -> classifier.
"""

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as C
from data import get_train_test
from models import Classifier, VAE
from utils import load_checkpoint, print_metrics


def main():
    device = C.DEVICE
    _, test_ds, tok = get_train_test()
    test_loader = DataLoader(test_ds, batch_size=C.CLS_BATCH)

    classifier = load_checkpoint(Classifier().to(device), C.CLS_CKPT, device)
    vae = load_checkpoint(VAE().to(device), C.VAE_CKPT, device)

    correct_before, correct_after, total = 0, 0, 0
    with torch.no_grad():
        for x, y in tqdm(test_loader, desc="[evaluate] before/after"):
            x, y = x.to(device), y.to(device)

            preds_before = classifier(x).argmax(dim=1)
            correct_before += (preds_before == y).sum().item()

            logits, mu, logvar, z = vae(x)
            recon_ids = logits.argmax(dim=-1)
            preds_after = classifier(recon_ids).argmax(dim=1)
            correct_after += (preds_after == y).sum().item()

            total += y.size(0)

    acc_before = correct_before / total
    acc_after = correct_after / total
    print_metrics("before/after VAE round-trip", {
        "accuracy_real_tokens": acc_before,
        "accuracy_after_vae_roundtrip": acc_after,
        "accuracy_drop": acc_before - acc_after,
    })


if __name__ == "__main__":
    main()