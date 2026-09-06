"""
Real data loading, matching the classifier's manifest + opcode-dir format.

manifest line:   {"sha256": "...", "label": "benign" | "malicious", ...}
opcode file:     <opcode_dir>/<sha256>.json  -> list of records, each at least
                  {"mnemonic": "...", "operand": ...}

No synthetic data anywhere in this file. If a manifest or opcode file is
missing/malformed the sample is skipped with a warning, not a crash.

STREAMING FROM HUGGING FACE
----------------------------
Set data.use_hf_streaming: true in the yaml (plus data.hf_repo_id,
data.hf_manifest_files, data.hf_opcode_categories) to pull manifests and
opcode files from a Hugging Face dataset repo instead of local disk. See
hf_stream.py for the shard-cache mechanics. When streaming is off (default),
behavior is 100% unchanged from before.

SHARD-AWARE SPLITTING (HF streaming + lazy_loading only)
----------------------------------------------------------
When both use_hf_streaming and lazy_loading are true, build_datasets() uses
split_samples_shard_aware() instead of split_samples(): it keeps every
sample from the same physical shard tar in the same split, so val/test only
ever need a handful of shards resident, instead of a random per-sample split
scattering val/test samples across nearly every shard in the dataset (which
forces validation to download almost the whole dataset through a small
cache). See split_samples_shard_aware()'s docstring for details.
"""

import json
import os
import random
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from hf_stream import HFShardStore, build_opcode_sources, resolve_manifest_paths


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


def _resolve_opcode_source(opcode_sources, manifest_idx):
    if len(opcode_sources) == 1:
        return opcode_sources[0]
    return opcode_sources[manifest_idx]


def _opcode_exists(opcode_source, sha256):
    if isinstance(opcode_source, HFShardStore):
        return opcode_source.exists(sha256)
    opcode_path = os.path.join(opcode_source, f"{sha256}.json")
    return os.path.exists(opcode_path)


def _opcode_path(opcode_source, sha256):
    """Returns a local filesystem path to <sha256>.json. For HFShardStore
    sources this triggers a download+extract of the owning shard on first
    access (cached after that)."""
    if isinstance(opcode_source, HFShardStore):
        return opcode_source.get_path(sha256)
    return os.path.join(opcode_source, f"{sha256}.json")


def load_samples(manifest_paths, opcode_sources, min_seq_len):
    """Returns list of (mnemonics: List[str], label: int, sha256: str)."""
    samples = []
    n_missing, n_short, n_bad_label = 0, 0, 0
    for m_idx, mp in enumerate(manifest_paths):
        opcode_source = _resolve_opcode_source(opcode_sources, m_idx)
        entries = list(_iter_manifest([mp]))
        print(f"[data] {mp}: {len(entries)} manifest entries, reading opcode files...", flush=True)
        for entry in tqdm(entries, desc=f"[data] loading {os.path.basename(mp)}"):
            sha256 = entry.get("sha256")
            label_str = entry.get("label")
            if label_str not in LABEL2ID:
                n_bad_label += 1
                continue
            if not _opcode_exists(opcode_source, sha256):
                n_missing += 1
                continue
            opcode_path = _opcode_path(opcode_source, sha256)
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


def index_samples_lazy(manifest_paths, opcode_sources):
    """
    Fast, disk-I/O-light alternative to load_samples(): only reads the
    manifest lines (small, jsonl) and checks file EXISTENCE. For HF-backed
    sources, existence is an index lookup (no download). Does NOT open or
    parse opcode json files, so this completes near-instantly even for huge
    corpora.

    Trade-off: min_seq_len filtering and mnemonic extraction move into
    OpcodeDatasetLazy.__getitem__, i.e. happen per-sample during training
    instead of upfront. A sample that turns out too short is padded as-is
    rather than dropped (this is usually fine -- padding already handles
    variable length; if you need strict dropping, run load_samples() once
    to build a filtered manifest, then reuse it).

    Returns list of (opcode_source, sha256, label). Note: unlike the
    pre-streaming version, we store the SOURCE + sha256 (not a resolved
    path) since HF-backed paths are only resolved lazily at __getitem__
    time (that's what triggers the on-demand shard download).
    """
    indexed = []
    n_missing, n_bad_label = 0, 0
    for m_idx, mp in enumerate(manifest_paths):
        opcode_source = _resolve_opcode_source(opcode_sources, m_idx)
        entries = list(_iter_manifest([mp]))
        print(f"[data] {mp}: {len(entries)} manifest entries, indexing (no file reads)...", flush=True)
        for entry in tqdm(entries, desc=f"[data] indexing {os.path.basename(mp)}"):
            sha256 = entry.get("sha256")
            label_str = entry.get("label")
            if label_str not in LABEL2ID:
                n_bad_label += 1
                continue
            if not _opcode_exists(opcode_source, sha256):
                n_missing += 1
                continue
            indexed.append((opcode_source, LABEL2ID[label_str], sha256))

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


def _shard_key(opcode_source, sha256):
    """Returns a key identifying which physical shard tar a sample lives in,
    or None if opcode_source isn't shard-backed (plain local directory)."""
    if isinstance(opcode_source, HFShardStore):
        return (id(opcode_source), opcode_source.index[f"{sha256}.json"])
    return None


def split_samples_shard_aware(indexed, train_split, val_split, test_split, seed):
    """Shard-aware split for lazily-indexed (opcode_source, label, sha256)
    rows backed by HFShardStore. Keeps every sample from the same physical
    shard tar in the SAME split (train/val/test) instead of scattering them
    randomly like split_samples() does.

    This matters a lot for HF streaming: ShardLocalBatchSampler/
    ShardLocalEvalBatchSampler only ever need shards_in_flight shards
    resident on disk at once IF each split's samples are shard-local. Plain
    per-row splitting breaks that: with N shards and a small val/test split,
    virtually every shard ends up containing a handful of val/test samples
    too, forcing validation to touch nearly every shard in the dataset --
    downloading and evicting shards on repeat since the cache is far
    smaller than the full dataset, even though the actual val/test sample
    count is small. Symptom: training looks "stuck" downloading right after
    an epoch, when it's really validation thrashing through the whole
    shard set for a fraction of its samples.

    Whole shards are shuffled (seeded) then greedily assigned to train,
    then val, then test until each split's sample-count target is roughly
    met -- an approximation of the requested ratios (exact ratios aren't
    achievable while keeping shards intact, same tradeoff already made by
    ShardLocalBatchSampler.__len__ elsewhere in this codebase).

    Rows with no shard concept (local, non-HF opcode_source) fall back to
    a plain per-row split, proportioned the same way, and are merged in.
    """
    assert abs(train_split + val_split + test_split - 1.0) < 1e-6, "splits must sum to 1.0"
    rng = random.Random(seed)

    groups = {}
    no_shard_rows = []
    for row in indexed:
        opcode_source, _label, sha256 = row
        key = _shard_key(opcode_source, sha256)
        if key is None:
            no_shard_rows.append(row)
        else:
            groups.setdefault(key, []).append(row)

    group_items = list(groups.items())
    rng.shuffle(group_items)

    n_total = len(indexed)
    n_train_target = int(n_total * train_split)
    n_val_target = int(n_total * val_split)

    train, val, test = [], [], []
    for _key, rows in group_items:
        if len(train) < n_train_target:
            train.extend(rows)
        elif len(val) < n_val_target:
            val.extend(rows)
        else:
            test.extend(rows)

    if no_shard_rows:
        rng.shuffle(no_shard_rows)
        n = len(no_shard_rows)
        n_tr = int(n * train_split)
        n_va = int(n * val_split)
        train.extend(no_shard_rows[:n_tr])
        val.extend(no_shard_rows[n_tr:n_tr + n_va])
        test.extend(no_shard_rows[n_tr + n_va:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    n_shards = len(group_items)
    print(
        f"[data] shard-aware split: {n_shards} shards -> "
        f"train={len(train)} ({len(train)/max(n_total,1):.1%}) "
        f"val={len(val)} ({len(val)/max(n_total,1):.1%}) "
        f"test={len(test)} ({len(test)/max(n_total,1):.1%})",
        flush=True,
    )

    return {"train": train, "val": val, "test": test}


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
    Lazy: only (opcode_source, label, sha256) is held in memory (see
    index_samples_lazy). Each opcode json file is opened and parsed on
    demand inside __getitem__, so it runs in the DataLoader worker
    process(es) during training instead of blocking upfront. Use
    num_workers > 0 in your DataLoader to actually parallelize this I/O.

    When opcode_source is an HFShardStore, __getitem__ also triggers the
    on-demand shard download+extract (cached afterwards) the first time any
    sample from that shard is requested.
    """
    def __init__(self, indexed, vocab: Vocab, max_seq_len):
        self.indexed = indexed
        self.vocab = vocab
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.indexed)

    def __getitem__(self, idx):
        opcode_source, label, sha256 = self.indexed[idx]
        opcode_path = _opcode_path(opcode_source, sha256)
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
    the OS page cache also helps after the first epoch; for HF-streamed
    shards, re-reads within a cached shard are also free, only a NEW shard
    triggers network I/O).

    Set data.use_hf_streaming: true (plus hf_repo_id, hf_manifest_files,
    hf_opcode_categories, cache_dir, cache_max_gb) to pull manifests and
    opcode files from Hugging Face instead of local disk. See hf_stream.py.

    When BOTH use_hf_streaming and lazy_loading are true, splitting uses
    split_samples_shard_aware() instead of split_samples(), so val/test
    stay shard-local (see that function's docstring for why this matters).
    """
    vocab = Vocab(data_cfg.vocab_path)
    lazy = bool(data_cfg.get("lazy_loading", False))

    manifest_paths = resolve_manifest_paths(data_cfg)
    opcode_sources = build_opcode_sources(data_cfg)

    if lazy:
        indexed = index_samples_lazy(manifest_paths, opcode_sources)
        if data_cfg.get("use_hf_streaming", False):
            splits = split_samples_shard_aware(
                indexed, data_cfg.train_split, data_cfg.val_split,
                data_cfg.test_split, data_cfg.split_seed,
            )
        else:
            splits = split_samples(indexed, data_cfg.train_split, data_cfg.val_split,
                                    data_cfg.test_split, data_cfg.split_seed)
        datasets = {
            split: OpcodeDatasetLazy(rows, vocab, data_cfg.max_seq_len)
            for split, rows in splits.items()
        }
    else:
        samples = load_samples(manifest_paths, opcode_sources, data_cfg.min_seq_len)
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