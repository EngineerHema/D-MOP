"""PyTorch Dataset wrapping the opcode-sequence samples."""

import torch
from torch.utils.data import Dataset
from typing import List, Dict

from .data_index import Sample
from .vocab import _load_opcode_sequence, encode_sequence


class OpcodeDataset(Dataset):
    def __init__(self, samples: List[Sample], vocab: Dict[str, int], max_seq_len: int):
        self.samples = samples
        self.vocab = vocab
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            opcodes = _load_opcode_sequence(sample.opcode_path)
        except (FileNotFoundError, ValueError):
            opcodes = []
        ids = encode_sequence(opcodes, self.vocab, self.max_seq_len)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "label": torch.tensor(sample.label, dtype=torch.long),
        }


def collate_fn(batch):
    input_ids = torch.stack([b["input_ids"] for b in batch])
    labels = torch.stack([b["label"] for b in batch])
    return {"input_ids": input_ids, "label": labels}
