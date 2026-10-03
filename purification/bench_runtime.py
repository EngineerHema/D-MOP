#!/usr/bin/env python3
"""
ms/sample for classifier, RS, VAE, DAE, discrete_diff, escalate estimate.

  python -u bench_runtime.py --config configs/inference_config.yaml --n 40
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from config_loader import load_config, resolve_device
from data import Vocab
from models import VAE, DiffusionPurifier
from inference import (
    load_model_weights,
    build_classifier_from_ckpt,
    run_purification,
    classify,
)

try:
    from models_dae import DAE
except ImportError:
    DAE = None
try:
    from models_discrete_diff import MaskedDiscreteDiffusion
except ImportError:
    MaskedDiscreteDiffusion = None
try:
    from rs_opcode import smoothed_predict
except ImportError:
    smoothed_predict = None


def timed_ms(fn, n: int, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/inference_config.yaml")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--t-start", type=int, default=45)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.device)
    vocab = Vocab(cfg.data.vocab_path)
    bos_id = getattr(vocab, "bos_id", None) or vocab.pad_id
    T = int(cfg.data.max_seq_len)
    pad = vocab.pad_id

    # synthetic batch (timing only)
    x = torch.randint(1, min(vocab.size, 200), (1, T), device=device)
    x[:, T // 2 :] = pad

    classifier = build_classifier_from_ckpt(
        cfg.classifier, vocab, device, cfg.classifier.checkpoint_path
    )

    rs_ckpt = (cfg.get("rs_opcode") or {}).get(
        "checkpoint_path", "./checkpoints/rs_opcode_best.pt"
    )
    rs_classifier = None
    if Path(rs_ckpt).is_file():
        rs_classifier = build_classifier_from_ckpt(
            cfg.classifier, vocab, device, rs_ckpt
        )
    rs_n = int((cfg.get("rs_opcode") or {}).get("n_votes", 32))
    rs_p = float((cfg.get("rs_opcode") or {}).get("ablation_prob", 0.25))

    vae = VAE(vocab.size, vocab.pad_id, bos_id, load_config(cfg.vae.config_path)).to(
        device
    )
    load_model_weights(vae, cfg.vae.checkpoint_path, device)
    vae.eval()

    dae = None
    if DAE is not None and cfg.get("dae"):
        sec = cfg.dae
        dae = DAE(
            vocab.size, vocab.pad_id, bos_id, load_config(sec.config_path)
        ).to(device)
        load_model_weights(dae, sec.checkpoint_path, device)
        dae.eval()

    disc = None
    if MaskedDiscreteDiffusion is not None and cfg.get("discrete_diff"):
        dd = cfg.discrete_diff
        disc = MaskedDiscreteDiffusion(
            vocab.size, vocab.pad_id, vocab.size, load_config(dd.config_path)
        ).to(device)
        load_model_weights(disc, dd.checkpoint_path, device)
        disc.eval()

    rows = []

    def add(name, fn):
        ms = timed_ms(fn, args.n)
        rows.append((name, ms, 1000.0 / ms))
        print(f"{name:<22} {ms:10.1f} ms/sample  {1000.0/ms:8.2f} samples/s")

    add("classifier_only", lambda: classify(classifier, x))

    if smoothed_predict is not None:
        model = rs_classifier if rs_classifier is not None else classifier

        def rs_fn():
            smoothed_predict(model, x, pad, ablation_prob=rs_p, n_votes=rs_n)

        add(f"rs_n{rs_n}", rs_fn)

    add(
        "vae_only",
        lambda: run_purification(
            "vae_only", vae, dae, disc, None, x, 40, args.t_start
        ),
    )
    if dae is not None:
        add(
            "dae_only",
            lambda: run_purification(
                "dae_only", vae, dae, disc, None, x, 40, args.t_start
            ),
        )
    if disc is not None:
        add(
            "discrete_diff",
            lambda: run_purification(
                "discrete_diff", vae, dae, disc, None, x, 40, args.t_start
            ),
        )

    # escalate ≈ one RS + fraction * (VAE + RS)
    rs_ms = next((m for n, m, _ in rows if n.startswith("rs_")), None)
    vae_ms = next((m for n, m, _ in rows if n == "vae_only"), None)
    if rs_ms is not None and vae_ms is not None:
        for frac in (0.15, 0.25, 0.35):
            est = rs_ms + frac * (vae_ms + rs_ms)
            print(
                f"{'escalate~'+str(int(frac*100))+'%':<22} {est:10.1f} ms/sample  "
                f"{1000.0/est:8.2f} samples/s  (estimate)"
            )

    out = Path("logs/runtime_bench.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for name, ms, sps in rows:
            f.write(f"{name}\t{ms:.2f}\t{sps:.2f}\n")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()