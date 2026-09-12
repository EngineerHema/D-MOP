"""
Generate experimental attacks and save them under a BMOP-style category name.

Layout:
  <data_root>/<category_name>/<sha256>.json

Examples (same parent idea as BMOP_test2):
  ./black_box_attacked_datasets/GA_test/...
  ./black_box_attacked_datasets/RL_test/...
  ./black_box_attacked_datasets/random_swap_test/...

Then in inference config only change the name:
  perturbed_opcode_dir: ./black_box_attacked_datasets/GA_test

Usage:
  python -u generate_experimental_attacks.py --config configs/inference_config.yaml --attack ga --category GA_test --data-root ./black_box_attacked_datasets --limit 100

  python -u generate_experimental_attacks.py --config configs/inference_config.yaml --attack rl --category RL_test --data-root ./black_box_attacked_datasets --limit 100

  python -u generate_experimental_attacks.py --config configs/inference_config.yaml --attack random_swap --category random_swap_test --data-root ./black_box_attacked_datasets --limit 200
"""

from __future__ import annotations

import argparse
import json
import os
import random

import torch
from tqdm import tqdm

from config_loader import load_config, resolve_device
from data import Vocab, perturb_sequence, build_datasets
from inference import build_classifier, build_side_data_cfg, classify, get_raw_rows
from black_box_attacks.ga_attack import genetic_attack
from black_box_attacks.rl_attack import rl_attack

VALID_ATTACKS = ("random_swap", "ga", "rl")

# default category names (like BMOP_test2)
DEFAULT_CATEGORY = {
    "ga": "GA_test",
    "rl": "RL_test",
    "random_swap": "random_swap_test",
}


def force_test_split(data_cfg):
    for key, value in (
        ("train_split", 0.0),
        ("val_split", 0.0),
        ("test_split", 1.0),
        ("split_seed", 0),
    ):
        try:
            data_cfg[key] = value
        except TypeError:
            setattr(data_cfg, key, value)
    return data_cfg


def ids_to_records(ids_1d, vocab):
    pad_id = vocab.pad_id
    id2tok = getattr(vocab, "id2tok", None) or getattr(vocab, "itos", None)
    records = []
    for t in ids_1d.tolist():
        if t == pad_id:
            break
        if isinstance(id2tok, dict):
            m = id2tok.get(t, "<UNK>")
        elif isinstance(id2tok, (list, tuple)):
            m = id2tok[t] if t < len(id2tok) else "<UNK>"
        else:
            m = str(t)
        records.append({"mnemonic": m})
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference_config.yaml")
    parser.add_argument("--attack", choices=VALID_ATTACKS, required=True)
    parser.add_argument(
        "--data-root",
        default="./black_box_attacked_datasets",
        help="Parent dir (sibling categories like BMOP live under a data root)",
    )
    parser.add_argument(
        "--category",
        default=None,
        help="Folder name under data-root (default: GA_test / RL_test / random_swap_test)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ga-pop", type=int, default=20)
    parser.add_argument("--ga-gen", type=int, default=25)
    parser.add_argument("--rl-steps", type=int, default=30)
    parser.add_argument("--n-swaps", type=int, default=10)
    parser.add_argument("--only-correct-clean", action="store_true", default=True)
    parser.add_argument(
        "--no-only-correct-clean", action="store_false", dest="only_correct_clean"
    )
    parser.add_argument("--save-manifest", action="store_true", default=True)
    args = parser.parse_args()

    category = args.category or DEFAULT_CATEGORY[args.attack]
    out_dir = os.path.join(args.data_root, category)
    os.makedirs(out_dir, exist_ok=True)

    cfg = load_config(args.config)
    device = resolve_device(cfg.device)
    attack = args.attack

    print("=" * 70)
    print(" Generate experimental attack dataset (BMOP-style category folder)")
    print("=" * 70)
    print(f"  attack     : {attack}")
    print(f"  category   : {category}")
    print(f"  output     : {out_dir}")
    print(f"  limit      : {args.limit}")
    print("=" * 70)

    vocab = Vocab(cfg.data.vocab_path)
    use_hf = bool(cfg.data.get("use_hf_streaming", False))

    if use_hf:
        clean_hf = cfg.data.get("clean_hf_category")
        clean_dir = None
        if not clean_hf:
            raise ValueError("need data.clean_hf_category")
        print(f"[data] clean HF category={clean_hf!r}")
    else:
        clean_hf = None
        clean_dir = cfg.data.get("clean_opcode_dir") or (
            cfg.data.opcode_dirs[0] if cfg.data.get("opcode_dirs") else None
        )
        print(f"[data] clean local dir={clean_dir!r}")

    clean_cfg = force_test_split(
        build_side_data_cfg(cfg.data, use_hf, local_dir=clean_dir, hf_category=clean_hf)
    )
    clean_ds, _ = build_datasets(clean_cfg)
    clean_rows = get_raw_rows(clean_ds["test"])
    if args.limit is not None:
        clean_rows = clean_rows[: args.limit]
    print(f"[data] processing {len(clean_rows)} samples")

    classifier = None
    if attack in ("ga", "rl") or args.only_correct_clean:
        classifier = build_classifier(cfg, vocab, device)

    rng = random.Random(args.seed)
    n_saved = n_skipped = n_success = 0
    manifest_lines = []

    for label, sha256, get_mnemonics in tqdm(clean_rows, desc=f"[gen:{category}]"):
        mnemonics = get_mnemonics()
        clean_ids = torch.tensor(
            [vocab.encode(mnemonics, cfg.data.max_seq_len)], device=device
        )

        if args.only_correct_clean and classifier is not None:
            pred_c, _ = classify(classifier, clean_ids)
            if int(pred_c.item()) != int(label):
                n_skipped += 1
                continue

        if attack == "random_swap":
            pert_mn = perturb_sequence(mnemonics, vocab, args.n_swaps, rng)
            records = [{"mnemonic": m} for m in pert_mn]
            pert_ids = torch.tensor(
                [vocab.encode(pert_mn, cfg.data.max_seq_len)], device=device
            )
        elif attack == "ga":
            adv, _ = genetic_attack(
                classifier,
                clean_ids[0],
                int(label),
                vocab.pad_id,
                vocab.unk_id,
                vocab.size,
                device,
                pop_size=args.ga_pop,
                generations=args.ga_gen,
                seed=args.seed + (hash(sha256) % 100000),
            )
            pert_ids = adv.view(1, -1)
            records = ids_to_records(pert_ids[0], vocab)
        else:
            adv, _ = rl_attack(
                classifier,
                clean_ids[0],
                int(label),
                vocab.pad_id,
                vocab.unk_id,
                vocab.size,
                device,
                max_steps=args.rl_steps,
                seed=args.seed + (hash(sha256) % 100000),
            )
            pert_ids = adv.view(1, -1)
            records = ids_to_records(pert_ids[0], vocab)

        if classifier is not None:
            pred_a, _ = classify(classifier, pert_ids)
            if int(pred_a.item()) != int(label):
                n_success += 1

        with open(os.path.join(out_dir, f"{sha256}.json"), "w") as f:
            json.dump(records, f)

        n_saved += 1
        manifest_lines.append(
            {
                "sha256": sha256,
                "label": "malicious" if int(label) == 1 else "benign",
                "attack": attack,
                "category": category,
            }
        )

    if args.save_manifest:
        man_path = os.path.join(out_dir, "manifest.jsonl")
        with open(man_path, "w") as f:
            for row in manifest_lines:
                f.write(json.dumps(row) + "\n")
        print(f"[saved] {man_path}")

    print(f"[done] category={category} saved={n_saved} skipped={n_skipped}")
    if classifier is not None and n_saved:
        print(f"[done] attack_success={n_success}/{n_saved} ({n_success/n_saved:.3f})")
    print()
    print("Inference config (local mode) — only change the category name:")
    print("  data:")
    print("    use_hf_streaming: false")
    print("    manifest_paths: [<your test_manifest.jsonl>]")
    print("    clean_opcode_dir: <path to normal_test jsons>")
    print(f"    perturbed_opcode_dir: {out_dir}")
    print()
    print("Or if attack_data_root is fixed, set:")
    print(f"    perturbed_opcode_dir: {args.data_root}/{category}")


if __name__ == "__main__":
    main()