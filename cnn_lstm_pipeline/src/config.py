"""Typed config loading. Everything hyperparameter-related lives in the yaml
file; this module just gives it structure and sane validation so a typo in
the yaml fails loudly at startup instead of silently mid-training."""

from __future__ import annotations
import yaml
from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    manifest_paths: List[str]
    opcode_dirs: List[str]
    vocab_path: str
    max_seq_len: int
    min_seq_len: int
    train_split: float
    val_split: float
    test_split: float
    split_seed: int

    def __post_init__(self):
        total = self.train_split + self.val_split + self.test_split
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"data splits must sum to 1.0, got {total}")


@dataclass
class ModelConfig:
    embedding_dim: int
    cnn_channels: List[int]
    cnn_kernel_sizes: List[int]
    cnn_dropout: float
    lstm_hidden_size: int
    lstm_num_layers: int
    lstm_bidirectional: bool
    lstm_dropout: float
    fc_hidden_size: int
    num_classes: int
    final_dropout: float
    vocab_size: int = 0  # filled in at runtime once the vocab is built

    def __post_init__(self):
        if len(self.cnn_channels) != len(self.cnn_kernel_sizes):
            raise ValueError(
                f"cnn_channels ({len(self.cnn_channels)}) and cnn_kernel_sizes "
                f"({len(self.cnn_kernel_sizes)}) must be the same length"
            )


@dataclass
class TrainingConfig:
    batch_size: int
    num_epochs: int
    learning_rate: float
    weight_decay: float
    optimizer: str
    lr_scheduler: str
    lr_patience: int
    lr_factor: float
    early_stopping_patience: int
    early_stopping_metric: str
    grad_clip_norm: float
    class_weighted_loss: bool
    device: str
    seed: int
    num_workers: int
    checkpoint_dir: str
    log_dir: str


@dataclass
class LoggingConfig:
    log_every_n_steps: int
    save_every_n_epochs: int


@dataclass
class Config:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    logging: LoggingConfig

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        return cls(
            data=DataConfig(**raw["data"]),
            model=ModelConfig(**raw["model"]),
            training=TrainingConfig(**raw["training"]),
            logging=LoggingConfig(**raw["logging"]),
        )
