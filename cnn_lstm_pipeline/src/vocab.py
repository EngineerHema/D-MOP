"""Builds and persists the opcode -> integer id vocabulary.

Handles opcode JSON files stored either as a flat list of mnemonic strings
(["mov", "push", "call", ...]) or a list of instruction dicts containing a
"mnemonic" key -- whichever your extract_opcode_sequence() produced.
"""

import os
import json
import collections
from typing import List, Dict

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1


def _load_opcode_sequence(path: str) -> List[str]:
    with open(path, "r") as f:
        data = json.load(f)
    if not data:
        return []
    if isinstance(data[0], str):
        return data
    if isinstance(data[0], dict) and "mnemonic" in data[0]:
        return [d["mnemonic"] for d in data]
    raise ValueError(f"Unrecognized opcode json format in {path}: {type(data[0])}")


def build_vocab(sha256_to_opcode_path: Dict[str, str], min_freq: int = 1) -> Dict[str, int]:
    """sha256_to_opcode_path: {sha256: full_path_to_opcode_json}"""
    counts = collections.Counter()
    for sha256, path in sha256_to_opcode_path.items():
        try:
            opcodes = _load_opcode_sequence(path)
        except (FileNotFoundError, json.JSONDecodeError, ValueError):
            continue
        counts.update(opcodes)

    # Most frequent opcodes get the lowest (densest) ids -- doesn't affect
    # correctness, just keeps common instructions in a tight embedding range.
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for mnemonic, freq in counts.most_common():
        if freq < min_freq:
            continue
        vocab[mnemonic] = len(vocab)
    return vocab


def save_vocab(vocab: Dict[str, int], path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(vocab, f, indent=2)


def load_vocab(path: str) -> Dict[str, int]:
    with open(path, "r") as f:
        return json.load(f)


def encode_sequence(opcodes: List[str], vocab: Dict[str, int], max_len: int) -> List[int]:
    ids = [vocab.get(op, UNK_ID) for op in opcodes[:max_len]]
    if len(ids) < max_len:
        ids = ids + [PAD_ID] * (max_len - len(ids))
    return ids
