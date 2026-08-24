"""Evaluate a trained checkpoint on the held-out test split.

Usage:
    python evaluate.py --config configs/config.yaml --checkpoint checkpoints/best.pt
"""

import os
import json
import shutil
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import Config
from src.data_index import build_sample_index, stratified_split
from src.vocab import load_vocab
from src.dataset import OpcodeDataset, collate_fn
from src.model import CNNLSTMClassifier
from src.metrics import compute_metrics, load_checkpoint
from train import resolve_device, run_epoch


def save_test_split_dataset(test_samples, output_dir, cfg):
    """
    Copies opcode files for test_samples into output_dir 
    and writes a corresponding manifest.jsonl.
    """
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, "manifest.jsonl")
    manifest_entries = []
    
    print(f"Exporting {len(test_samples)} test samples to {output_dir}...")
    
    for sample in test_samples:
        def get_val(attr_name, default=None):
            if isinstance(sample, dict):
                return sample.get(attr_name, default)
            return getattr(sample, attr_name, default)

        sha256 = get_val("sha256")
        
        # Resolve source opcode filepath
        src_path = get_val("filepath") or get_val("path") or get_val("file_path")
        if not src_path or not os.path.exists(src_path):
            src_path = os.path.join(cfg.data.opcode_dirs[0], f"{sha256}.json")
            
        dst_path = os.path.join(output_dir, f"{sha256}.json")
        
        # Copy individual sample .jsonl file
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
        else:
            print(f"[warning] File not found: {src_path}")
        
        # Format label: maps 1 / "1" / "malware" to "malicious"
        raw_label = get_val("label")
        if raw_label in (1, "1", "malware", "malicious"):
            label_str = "malicious"
        elif raw_label in (0, "0", "benign"):
            label_str = "benign"
        else:
            label_str = str(raw_label) if raw_label is not None else "malicious"
            
        # Build exact manifest JSON structure
        manifest_entry = {
            "sha256": sha256,
            "label": label_str,
            "family": get_val("family", None),
            "num_instructions": get_val("num_instructions") or get_val("seq_len", 0),
            "source": get_val("source", "pmml")
        }
        manifest_entries.append(manifest_entry)

    # Write manifest.jsonl
    with open(manifest_path, 'w', encoding='utf-8') as f:
        for entry in manifest_entries:
            f.write(json.dumps(entry) + "\n")
            
    print(f"[success] Saved test set ({len(manifest_entries)} items) to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--output", type=str, default="logs/test_report.json")
    parser.add_argument(
        "--inference", 
        nargs=2, 
        metavar=("MANIFEST_PATH", "OPCODE_DIR"), 
        default=None, 
        help="Paths to sample manifest and opcode directory for inference"
    )
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    device = resolve_device(cfg.training.device)

    if args.inference:
        samples = build_sample_index([args.inference[0]], [args.inference[1]], cfg.data.min_seq_len)
        if not samples:
            print(f"[error] no valid samples found in {args.inference[0]} and {args.inference[1]}")
            return
        test_samples = samples
    else:
        samples = build_sample_index(cfg.data.manifest_paths, cfg.data.opcode_dirs, cfg.data.min_seq_len)
        _, _, test_samples = stratified_split(
            samples, cfg.data.train_split, cfg.data.val_split, cfg.data.test_split, cfg.data.split_seed
        )

    # Define export directory for test set
    # test_output_dir = r"D:\Knights\test\normal_test"
    # save_test_split_dataset(test_samples, test_output_dir, cfg)

    vocab = load_vocab(cfg.data.vocab_path)
    cfg.model.vocab_size = len(vocab)

    test_ds = OpcodeDataset(test_samples, vocab, cfg.data.max_seq_len)
    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size, shuffle=False,
                              num_workers=cfg.training.num_workers, collate_fn=collate_fn)

    model = CNNLSTMClassifier(cfg.model).to(device)
    ckpt = load_checkpoint(args.checkpoint, model, map_location=device)
    print(f"[info] loaded checkpoint from epoch {ckpt['epoch']}")

    criterion = nn.CrossEntropyLoss()
    test_metrics = run_epoch(model, test_loader, criterion, optimizer=None, device=device,
                              grad_clip_norm=0, train=False, log_every=0)

    print("\n=== Test set results ===")
    for k, v in test_metrics.items():
        print(f"{k}: {v}")

    with open(args.output, "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"\n[info] full report saved to {args.output}")


if __name__ == "__main__":
    main()