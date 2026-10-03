"""
Evaluate localized purification Option B and Option C on paired clean/attack data.

Uses the same data pairing style as inference.py (HF or local perturbed dir).

Examples
--------
cd ~/projects/D-MOP && source .venv/bin/activate && cd purification

# Option B (clamped discrete diffusion)
python -u eval_localized.py --config configs/inference_config.yaml \\
  --method B --topk 0.10 --t-start 45 --limit 500

# Option C (VAE clamp)
python -u eval_localized.py --config configs/inference_config.yaml \\
  --method C --topk 0.10 --limit 500

# Compare both
python -u eval_localized.py --config configs/inference_config.yaml \\
  --method B --limit 500
python -u eval_localized.py --config configs/inference_config.yaml \\
  --method C --limit 500
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import Vocab
from models import VAE
from models_discrete_diff import MaskedDiscreteDiffusion
from models_localizer import CausalOpcodeLM
from localized_purify import localize_and_purify
from utils import print_metrics

# Reuse inference helpers
from inference import (
    build_classifier_from_ckpt,
    classify,
    load_model_weights,
)


def load_paired_from_inference(cfg, limit, seed=42):
    """Prefer inference.load_paired_samples if present."""
    try:
        from inference import load_paired_samples
        return load_paired_samples(cfg, limit=limit, seed=seed)
    except ImportError:
        pass
    # Minimal fallback: import get_raw_rows path from inference main logic
    raise RuntimeError(
        "Need load_paired_samples in inference.py — add the helper from earlier "
        "patch, or run via a thin wrapper that builds pairs."
    )


def encode_ids(vocab, mnemonics, max_len, device):
    """mnemonics: list[str] or list[int]. Pad/truncate to max_len."""
    if mnemonics is None:
        raise ValueError("empty mnemonics")
    if len(mnemonics) > 0 and isinstance(mnemonics[0], int):
        ids = list(mnemonics)
    else:
        try:
            ids = list(vocab.encode(mnemonics))
        except TypeError:
            unk = getattr(vocab, "unk_id", 1)
            tok2id = getattr(vocab, "tok2id", None) or getattr(vocab, "token_to_id", {})
            ids = [tok2id.get(t, unk) for t in mnemonics]
    ids = ids[:max_len]
    pad = vocab.pad_id
    if len(ids) < max_len:
        ids = ids + [pad] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/inference_config.yaml")
    ap.add_argument("--method", choices=["B", "C", "C_tf"], default="B")
    ap.add_argument("--topk", type=float, default=0.10)
    ap.add_argument("--t-start", type=int, default=45)
    ap.add_argument("--limit", type=int, default=50000000)
    ap.add_argument("--localizer-ckpt", default="./checkpoints/localizer_best.pt")
    ap.add_argument("--results", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "cuda"))
    vocab = Vocab(cfg.data.vocab_path)
    pad_id = vocab.pad_id
    max_len = int(cfg.data.max_seq_len)

    pairs = load_paired_from_inference(cfg, limit=args.limit)
    print(f"[data] paired={len(pairs)} method={args.method} topk={args.topk}")

    classifier = build_classifier_from_ckpt(
        cfg.classifier, vocab, device, cfg.classifier.checkpoint_path
    )

    lm = CausalOpcodeLM(vocab.size, pad_id, max_seq_len=max_len).to(device)
    if os.path.isfile(args.localizer_ckpt):
        load_model_weights(lm, args.localizer_ckpt, device)
    else:
        print(f"[warn] no localizer ckpt at {args.localizer_ckpt} — diffusion_fill only")
        lm = None

    disc_diff = None
    vae = None
    if args.method == "B" or lm is None:
        dcfg = load_config(cfg.discrete_diff.config_path)
        mask_id = vocab.size
        disc_diff = MaskedDiscreteDiffusion(vocab.size, pad_id, mask_id, dcfg).to(device)
        load_model_weights(disc_diff, cfg.discrete_diff.checkpoint_path, device)
        disc_diff.eval()
    if args.method in ("C", "C_tf", "B"):
        # B also loads disc; C needs VAE
        pass
    if args.method in ("C", "C_tf"):
        vcfg = load_config(cfg.vae.config_path)
        bos = getattr(vocab, "bos_id", None) or pad_id
        vae = VAE(vocab.size, pad_id, bos, vcfg).to(device)
        load_model_weights(vae, cfg.vae.checkpoint_path, device)
        vae.eval()
    if args.method == "B" and disc_diff is None:
        dcfg = load_config(cfg.discrete_diff.config_path)
        disc_diff = MaskedDiscreteDiffusion(
            vocab.size, pad_id, vocab.size, dcfg
        ).to(device)
        load_model_weights(disc_diff, cfg.discrete_diff.checkpoint_path, device)

    # Always load disc for diffusion_fill secondary score when possible
    if disc_diff is None and hasattr(cfg, "discrete_diff"):
        try:
            dcfg = load_config(cfg.discrete_diff.config_path)
            disc_diff = MaskedDiscreteDiffusion(
                vocab.size, pad_id, vocab.size, dcfg
            ).to(device)
            load_model_weights(disc_diff, cfg.discrete_diff.checkpoint_path, device)
            disc_diff.eval()
        except Exception as e:
            print(f"[warn] disc_diff not loaded: {e}")

    weights = {"lm_nll": 1.0 if lm is not None else 0.0, "diffusion_fill": 0.35, "grad": 0.0}
    if lm is None:
        weights = {"lm_nll": 0.0, "diffusion_fill": 1.0, "grad": 0.0}

    rows = []
    n_mask_tokens = 0
    n_non_pad = 0

    for sample in tqdm(pairs, desc=f"local-{args.method}"):
        # sample must expose clean/pert sequences + label
        if "pert_ids" in sample:
            ids = sample["pert_ids"].to(device)
            if ids.dim() == 1:
                ids = ids.unsqueeze(0)
        else:
            # callable getters from load_paired_samples
            pert = sample["pert_get"]() if callable(sample.get("pert_get")) else sample.get("perturbed")
            if isinstance(pert, dict):
                mnem = pert.get("mnemonics") or pert.get("opcodes")
            else:
                mnem = pert
            ids = encode_ids(vocab, mnem, max_len, device)

        label = sample.get("true_label")
        if isinstance(label, str):
            label = 1 if label.lower().startswith("mal") else 0

        pur, mask = localize_and_purify(
            ids,
            pad_id=pad_id,
            method=args.method,
            lm=lm,
            disc_diff=disc_diff,
            vae=vae,
            topk_frac=args.topk,
            t_start=args.t_start,
            localizer_weights=weights,
        )

        pred_u, probs_u = classify(classifier, ids)
        pred_p, probs_p = classify(classifier, pur)

        n_mask_tokens += int(mask.sum().item())
        n_non_pad += int((ids != pad_id).sum().item())

        rows.append({
            "true_label": int(label),
            "pred_perturbed": int(pred_u.item()),
            "pred_purified": int(pred_p.item()),
            "conf_purified": float(probs_p.max().item()),
            "mask_frac": float(mask.sum().item() / max((ids != pad_id).sum().item(), 1)),
        })

    mal = [r for r in rows if r["true_label"] == 1]
    ben = [r for r in rows if r["true_label"] == 0]

    def rate(lst, key, positive):
        if not lst:
            return 0.0
        if positive == "malicious":
            return sum(1 for r in lst if r[key] == 1) / len(lst)
        return sum(1 for r in lst if r[key] == 0) / len(lst)

    det_u = sum(1 for r in mal if r["pred_perturbed"] == 1) / max(len(mal), 1)
    det_p = sum(1 for r in mal if r["pred_purified"] == 1) / max(len(mal), 1)
    fpr_u = sum(1 for r in ben if r["pred_perturbed"] == 1) / max(len(ben), 1)
    fpr_p = sum(1 for r in ben if r["pred_purified"] == 1) / max(len(ben), 1)
    acc_u = sum(1 for r in rows if r["pred_perturbed"] == r["true_label"]) / max(len(rows), 1)
    acc_p = sum(1 for r in rows if r["pred_purified"] == r["true_label"]) / max(len(rows), 1)

    print_metrics(f"LOCALIZED Option {args.method}", {
        "n": len(rows),
        "n_mal": len(mal),
        "n_ben": len(ben),
        "det_perturbed": det_u,
        "det_purified": det_p,
        "fpr_perturbed": fpr_u,
        "fpr_purified": fpr_p,
        "acc_perturbed": acc_u,
        "acc_purified": acc_p,
        "mean_mask_frac": (n_mask_tokens / max(n_non_pad, 1)),
        "topk_frac": args.topk,
    })

    out = args.results or f"logs/local_{args.method}_topk{args.topk}.jsonl"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()