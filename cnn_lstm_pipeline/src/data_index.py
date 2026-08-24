"""Reads manifest .jsonl file(s), joins each record to its opcode-json file
on disk, filters missing/too-short sequences, and produces a stratified
train/val/test split (stratified on label, so class balance is preserved
across splits)."""

import os
import json
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple

LABEL_TO_ID = {"benign": 0, "malicious": 1}


@dataclass
class Sample:
    sha256: str
    label: int
    opcode_path: str


def _load_manifest_records(manifest_path: str) -> List[dict]:
    records = []
    with open(manifest_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # tolerate a truncated last line from an interrupted run
    return records


def build_sample_index(manifest_paths: List[str], opcode_dirs: List[str],
                        min_seq_len: int) -> List[Sample]:
    if len(opcode_dirs) == 1 and len(manifest_paths) > 1:
        opcode_dirs = opcode_dirs * len(manifest_paths)
    if len(manifest_paths) != len(opcode_dirs):
        raise ValueError("manifest_paths and opcode_dirs must be the same length "
                          "(or opcode_dirs must have exactly one shared entry)")

    samples: List[Sample] = []
    n_missing_file, n_too_short, n_bad_label = 0, 0, 0

    for manifest_path, opcode_dir in zip(manifest_paths, opcode_dirs):
        if not os.path.exists(manifest_path):
            print(f"[warn] manifest not found, skipping: {manifest_path}")
            continue
        for rec in _load_manifest_records(manifest_path):
            sha256 = rec.get("sha256")
            label_str = rec.get("label")
            if not sha256 or label_str not in LABEL_TO_ID:
                n_bad_label += 1
                continue

            opcode_path = os.path.join(opcode_dir, f"{sha256}.json")
            if not os.path.exists(opcode_path):
                n_missing_file += 1
                continue

            num_instr = rec.get("num_instructions")
            if num_instr is not None and num_instr < min_seq_len:
                n_too_short += 1
                continue

            samples.append(Sample(sha256=sha256, label=LABEL_TO_ID[label_str], opcode_path=opcode_path))

    print(f"[index] {len(samples)} usable samples "
          f"({n_missing_file} missing opcode file, {n_too_short} too short, {n_bad_label} bad/missing label)")
    n_benign = sum(1 for s in samples if s.label == 0)
    n_malicious = sum(1 for s in samples if s.label == 1)
    print(f"[index] benign: {n_benign}  malicious: {n_malicious}")
    return samples


def stratified_split(samples: List[Sample], train_split: float, val_split: float,
                      test_split: float, seed: int) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    rng = random.Random(seed)
    by_label: Dict[int, List[Sample]] = {}
    for s in samples:
        by_label.setdefault(s.label, []).append(s)

    train, val, test = [], [], []
    for label, group in by_label.items():
        group = group[:]
        rng.shuffle(group)
        n = len(group)
        n_train = int(n * train_split)
        n_val = int(n * val_split)
        train.extend(group[:n_train])
        val.extend(group[n_train:n_train + n_val])
        test.extend(group[n_train + n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    print(f"[split] train={len(train)} val={len(val)} test={len(test)}")
    return train, val, test
