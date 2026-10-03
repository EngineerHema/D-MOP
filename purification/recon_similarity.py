#!/usr/bin/env python3
"""
Reconstruction similarity: purified token ids vs ORIGINAL CLEAN ids.

Methods (reconstructors only — not RS):
  vae_only | dae_only | discrete_diff | vae_diffusion

Usage:
  cd ~/projects/D-MOP && source .venv/bin/activate && cd purification

  python -u recon_similarity.py --config configs/inference_config.yaml \\
      --method vae_only --limit 300 --out logs/recon_vae.json

  python -u recon_similarity.py --config configs/inference_config.yaml \\
      --method dae_only --limit 300 --out logs/recon_dae.json

  python -u recon_similarity.py --config configs/inference_config.yaml \\
      --method discrete_diff --t-start 45 --limit 300 --out logs/recon_disc.json

  python -u recon_similarity.py --config configs/inference_config.yaml \\
      --method vae_diffusion --limit 200 --out logs/recon_vae_diff.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Optional

import torch
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import Vocab
from models import VAE, DiffusionPurifier
from inference import load_model_weights, load_paired_samples, run_purification

try:
    from models_dae import DAE
except ImportError:
    DAE = None
try:
    from models_discrete_diff import MaskedDiscreteDiffusion
except ImportError:
    MaskedDiscreteDiffusion = None

RECON_METHODS = ("vae_only", "dae_only", "discrete_diff", "vae_diffusion")


def token_accuracy(pred: torch.Tensor, target: torch.Tensor, pad_id: int = 0) -> float:
    mask = target != pad_id
    if int(mask.sum()) == 0:
        return 0.0
    return (pred[mask] == target[mask]).float().mean().item()


def edit_distance(a: List[int], b: List[int]) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp = dp, [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(prev[j] + 1, dp[j - 1] + 1, prev[j - 1] + cost)
    return dp[m]


def lcs_len(a: List[int], b: List[int], max_cells: int = 1_500_000) -> Optional[int]:
    n, m = len(a), len(b)
    if n * m > max_cells:
        return None
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = prev[j - 1] + 1 if ai == b[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    return prev[m]


def strip_pad(ids: List[int], pad_id: int) -> List[int]:
    return [t for t in ids if t != pad_id]


def load_models(method: str, cfg, vocab, device, t_start_cli: Optional[int]):
    bos_id = getattr(vocab, "bos_id", None) or vocab.pad_id
    vae = dae = disc_diff = diffusion = None
    purify_steps = 40
    t_start = 45

    if method in ("vae_only", "vae_diffusion"):
        vae_cfg = load_config(cfg.vae.config_path)
        vae = VAE(vocab.size, vocab.pad_id, bos_id, vae_cfg).to(device)
        load_model_weights(vae, cfg.vae.checkpoint_path, device)
        vae.eval()
        if method == "vae_diffusion":
            dcfg = load_config(cfg.diffusion.config_path)
            diffusion = DiffusionPurifier(dcfg).to(device)
            load_model_weights(diffusion, cfg.diffusion.checkpoint_path, device)
            diffusion.eval()
            purify_steps = int(cfg.diffusion.get("purify_steps") or 40)

    if method == "dae_only":
        if DAE is None:
            raise ImportError("models_dae.DAE required")
        sec = cfg.get("dae") or cfg.get("vae")
        dae = DAE(
            vocab.size, vocab.pad_id, bos_id, load_config(sec.get("config_path"))
        ).to(device)
        load_model_weights(dae, sec.get("checkpoint_path"), device)
        dae.eval()

    if method == "discrete_diff":
        if MaskedDiscreteDiffusion is None:
            raise ImportError("models_discrete_diff required")
        dd = cfg.get("discrete_diff")
        if not dd:
            raise ValueError("need discrete_diff: in config")
        dcfg = load_config(dd.get("config_path"))
        disc_diff = MaskedDiscreteDiffusion(
            vocab.size, vocab.pad_id, vocab.size, dcfg
        ).to(device)
        load_model_weights(disc_diff, dd.get("checkpoint_path"), device)
        disc_diff.eval()
        t_start = (
            t_start_cli if t_start_cli is not None else int(dd.get("t_start", 45))
        )
        print(f"[recon] discrete_diff t_start={t_start}")

    return vae, dae, disc_diff, diffusion, purify_steps, t_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/inference_config.yaml")
    ap.add_argument("--method", required=True, choices=list(RECON_METHODS))
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--t-start", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    vocab = Vocab(cfg.data.vocab_path)
    pad_id = vocab.pad_id
    max_len = int(cfg.data.max_seq_len)

    print(f"[recon] method={args.method} limit={args.limit} device={device}")
    paired = load_paired_samples(cfg, limit=args.limit, seed=args.seed)
    print(f"[recon] paired samples={len(paired)}")

    vae, dae, disc_diff, diffusion, purify_steps, t_start = load_models(
        args.method, cfg, vocab, device, args.t_start
    )

    per = []
    for sample in tqdm(paired, desc=f"recon:{args.method}"):
        gc, gp = sample["clean_get"], sample["pert_get"]
        clean_mne = gc() if callable(gc) else gc
        pert_mne = gp() if callable(gp) else gp

        clean_ids = torch.tensor(
            [vocab.encode(clean_mne, max_len)], device=device
        )
        pert_ids = torch.tensor(
            [vocab.encode(pert_mne, max_len)], device=device
        )

        with torch.no_grad():
            pur_ids = run_purification(
                args.method,
                vae,
                dae,
                disc_diff,
                diffusion,
                pert_ids,
                purify_steps,
                t_start,
            )

        pred = pur_ids[0].cpu()
        tgt = clean_ids[0].cpu()
        T = min(pred.numel(), tgt.numel())
        pred, tgt = pred[:T], tgt[:T]

        c_list = strip_pad(tgt.tolist(), pad_id)
        p_list = strip_pad(pred.tolist(), pad_id)
        L = max(len(c_list), 1)
        ta = token_accuracy(pred, tgt, pad_id)
        ed = edit_distance(p_list, c_list)
        ned = ed / L
        lc = lcs_len(p_list, c_list)
        lcs_r = (lc / L) if lc is not None else None

        per.append(
            {
                "sha256": sample["sha256"],
                "true_label": int(sample["true_label"]),
                "len": len(c_list),
                "token_acc": ta,
                "edit_distance": ed,
                "norm_edit": ned,
                "lcs_ratio": lcs_r,
            }
        )

    def mean(key):
        xs = [r[key] for r in per if r[key] is not None]
        return sum(xs) / len(xs) if xs else None

    summary = {
        "method": args.method,
        "n": len(per),
        "mean_token_acc": mean("token_acc"),
        "mean_norm_edit": mean("norm_edit"),
        "mean_lcs_ratio": mean("lcs_ratio"),
        "t_start": t_start if args.method == "discrete_diff" else None,
        "purify_steps": purify_steps if args.method == "vae_diffusion" else None,
    }
    print(json.dumps(summary, indent=2))

    out = args.out or Path(f"logs/recon_{args.method}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "per_sample": per}, indent=2))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()