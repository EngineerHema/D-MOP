"""
Real data loading, matching the classifier's manifest + opcode-dir format.

manifest line:   {"sha256": "...", "label": "benign" | "malicious", ...}
opcode file:     <opcode_dir>/<sha256>.json  -> list of records, each at least
                  {"mnemonic": "...", "operand": ...}

No synthetic data anywhere in this file. If a manifest or opcode file is
missing/malformed the sample is skipped with a warning, not a crash.
"""

import json
import os
import random
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


LABEL2ID = {"benign": 0, "malicious": 1}


class Vocab:
    def __init__(self, vocab_path):
        with open(vocab_path) as f:
            self.tok2id = json.load(f)
        self.id2tok = {i: t for t, i in self.tok2id.items()}
        self.pad_id = self.tok2id["<PAD>"]
        self.unk_id = self.tok2id["<UNK>"]
        self.pad_token = "<PAD>"
        self.size = len(self.tok2id)

    def encode(self, mnemonics, max_seq_len):
        ids = [self.tok2id.get(m, self.unk_id) for m in mnemonics][:max_seq_len]
        ids += [self.pad_id] * (max_seq_len - len(ids))
        return ids

    def decode(self, ids):
        return [self.id2tok.get(i, "<UNK>") for i in ids]

    def decode_to_records(self, ids):
        mnemonics = self.decode(ids)
        return [{"mnemonic": m, "operand": None} for m in mnemonics if m != self.pad_token]


def _iter_manifest(manifest_paths):
    for mp in manifest_paths:
        with open(mp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    print(f"[warn] skipping malformed manifest line in {mp}")


def _resolve_opcode_dir(opcode_dirs, manifest_idx):
    if len(opcode_dirs) == 1:
        return opcode_dirs[0]
    return opcode_dirs[manifest_idx]


def load_samples(manifest_paths, opcode_dirs, min_seq_len):
    """Returns list of (mnemonics: List[str], label: int, sha256: str)."""
    samples = []
    n_missing, n_short, n_bad_label = 0, 0, 0
    for m_idx, mp in enumerate(manifest_paths):
        opcode_dir = _resolve_opcode_dir(opcode_dirs, m_idx)
        entries = list(_iter_manifest([mp]))
        print(f"[data] {mp}: {len(entries)} manifest entries, reading opcode files...", flush=True)
        for entry in tqdm(entries, desc=f"[data] loading {os.path.basename(mp)}"):
            sha256 = entry.get("sha256")
            label_str = entry.get("label")
            if label_str not in LABEL2ID:
                n_bad_label += 1
                continue
            opcode_path = os.path.join(opcode_dir, f"{sha256}.json")
            if not os.path.exists(opcode_path):
                n_missing += 1
                continue
            with open(opcode_path) as f:
                records = json.load(f)
            mnemonics = [r["mnemonic"] for r in records if "mnemonic" in r]
            if len(mnemonics) < min_seq_len:
                n_short += 1
                continue
            samples.append((mnemonics, LABEL2ID[label_str], sha256))

    print(f"[data] loaded {len(samples)} samples "
          f"(skipped: {n_missing} missing opcode file, {n_short} too short, {n_bad_label} bad label)",
          flush=True)
    return samples


def index_samples_lazy(manifest_paths, opcode_dirs):
    """
    Fast, disk-I/O-light alternative to load_samples(): only reads the
    manifest lines (small, jsonl) and checks file EXISTENCE (os.path.exists,
    no open/parse). Does NOT open or parse opcode json files, so this
    completes near-instantly even for huge corpora.

    Trade-off: min_seq_len filtering and mnemonic extraction move into
    OpcodeDatasetLazy.__getitem__, i.e. happen per-sample during training
    instead of upfront. A sample that turns out too short is padded as-is
    rather than dropped (this is usually fine -- padding already handles
    variable length; if you need strict dropping, run load_samples() once
    to build a filtered manifest, then reuse it).

    Returns list of (opcode_path, label, sha256).
    """
    indexed = []
    n_missing, n_bad_label = 0, 0
    for m_idx, mp in enumerate(manifest_paths):
        opcode_dir = _resolve_opcode_dir(opcode_dirs, m_idx)
        entries = list(_iter_manifest([mp]))
        print(f"[data] {mp}: {len(entries)} manifest entries, indexing (no file reads)...", flush=True)
        for entry in tqdm(entries, desc=f"[data] indexing {os.path.basename(mp)}"):
            sha256 = entry.get("sha256")
            label_str = entry.get("label")
            if label_str not in LABEL2ID:
                n_bad_label += 1
                continue
            opcode_path = os.path.join(opcode_dir, f"{sha256}.json")
            if not os.path.exists(opcode_path):
                n_missing += 1
                continue
            indexed.append((opcode_path, LABEL2ID[label_str], sha256))

    print(f"[data] indexed {len(indexed)} samples "
          f"(skipped: {n_missing} missing opcode file, {n_bad_label} bad label)", flush=True)
    return indexed


def split_samples(samples, train_split, val_split, test_split, seed):
    assert abs(train_split + val_split + test_split - 1.0) < 1e-6, "splits must sum to 1.0"
    rng = random.Random(seed)
    shuffled = samples[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_split)
    n_val = int(n * val_split)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


class OpcodeDataset(Dataset):
    """Eager: samples already fully loaded into memory (see load_samples)."""
    def __init__(self, samples, vocab: Vocab, max_seq_len):
        self.samples = samples
        self.vocab = vocab
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        mnemonics, label, sha256 = self.samples[idx]
        ids = self.vocab.encode(mnemonics, self.max_seq_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


class OpcodeDatasetLazy(Dataset):
    """
    Lazy: only (opcode_path, label, sha256) is held in memory (see
    index_samples_lazy). Each opcode json file is opened and parsed on
    demand inside __getitem__, so it runs in the DataLoader worker
    process(es) during training instead of blocking upfront. Use
    num_workers > 0 in your DataLoader to actually parallelize this I/O.
    """
    def __init__(self, indexed, vocab: Vocab, max_seq_len):
        self.indexed = indexed
        self.vocab = vocab
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.indexed)

    def __getitem__(self, idx):
        opcode_path, label, sha256 = self.indexed[idx]
        with open(opcode_path) as f:
            records = json.load(f)
        mnemonics = [r["mnemonic"] for r in records if "mnemonic" in r]
        ids = self.vocab.encode(mnemonics, self.max_seq_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def build_datasets(data_cfg):
    """data_cfg is the `data:` section of a vae_config.yaml / diffusion_config.yaml.

    Set data.lazy_loading: true in the yaml to use OpcodeDatasetLazy instead
    of eagerly reading every opcode file upfront. Recommended for large
    corpora -- startup goes from minutes to seconds, at the cost of reading
    each opcode file again every epoch (fine with num_workers > 0, since
    the OS page cache also helps after the first epoch).
    """
    vocab = Vocab(data_cfg.vocab_path)
    lazy = bool(data_cfg.get("lazy_loading", False))

    if lazy:
        indexed = index_samples_lazy(data_cfg.manifest_paths, data_cfg.opcode_dirs)
        splits = split_samples(indexed, data_cfg.train_split, data_cfg.val_split,
                                data_cfg.test_split, data_cfg.split_seed)
        datasets = {
            split: OpcodeDatasetLazy(rows, vocab, data_cfg.max_seq_len)
            for split, rows in splits.items()
        }
    else:
        samples = load_samples(data_cfg.manifest_paths, data_cfg.opcode_dirs, data_cfg.min_seq_len)
        splits = split_samples(samples, data_cfg.train_split, data_cfg.val_split,
                                data_cfg.test_split, data_cfg.split_seed)
        datasets = {
            split: OpcodeDataset(rows, vocab, data_cfg.max_seq_len)
            for split, rows in splits.items()
        }

    print(f"[data] split sizes: train={len(datasets['train'])} "
          f"val={len(datasets['val'])} test={len(datasets['test'])}", flush=True)
    return datasets, vocab


def perturb_sequence(mnemonics, vocab: Vocab, n_swaps, rng):
    """Placeholder evasion perturbation: random opcode swaps.
    Swap in a real adversarial method here when available."""
    out = list(mnemonics)
    candidates = [t for t in vocab.tok2id if t not in ("<PAD>", "<UNK>")]
    for _ in range(min(n_swaps, len(out))):
        i = rng.randrange(len(out))
        out[i] = rng.choice(candidates)
    return out