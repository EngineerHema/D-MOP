"""CNN-LSTM hybrid classifier for opcode sequences.

Pipeline: Embedding -> parallel same-padded 1D conv branches (multi-kernel,
extracting local n-gram opcode patterns at different window sizes) ->
concatenated feature maps -> bidirectional LSTM (captures longer-range
sequential structure across the whole instruction stream) -> take the
final hidden state -> dense classification head.
"""

import torch
import torch.nn as nn

from config import ModelConfig


class CNNLSTMClassifier(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.embedding_dim, padding_idx=0)

        self.conv_branches = nn.ModuleList([
            nn.Conv1d(
                in_channels=cfg.embedding_dim,
                out_channels=out_ch,
                kernel_size=k,
                padding=k // 2,  # "same" padding -- keeps sequence length constant
            )
            for out_ch, k in zip(cfg.cnn_channels, cfg.cnn_kernel_sizes)
        ])
        self.conv_activation = nn.ReLU()
        self.conv_dropout = nn.Dropout(cfg.cnn_dropout)

        cnn_out_dim = sum(cfg.cnn_channels)

        self.lstm = nn.LSTM(
            input_size=cnn_out_dim,
            hidden_size=cfg.lstm_hidden_size,
            num_layers=cfg.lstm_num_layers,
            batch_first=True,
            bidirectional=cfg.lstm_bidirectional,
            dropout=cfg.lstm_dropout if cfg.lstm_num_layers > 1 else 0.0,
        )
        lstm_out_dim = cfg.lstm_hidden_size * (2 if cfg.lstm_bidirectional else 1)

        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, cfg.fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(cfg.final_dropout),
            nn.Linear(cfg.fc_hidden_size, cfg.num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (batch, seq_len)
        x = self.embedding(input_ids)              # (batch, seq_len, emb_dim)
        x = x.transpose(1, 2)                       # (batch, emb_dim, seq_len) for Conv1d

        branch_outputs = []
        for conv in self.conv_branches:
            b = self.conv_activation(conv(x))        # (batch, out_ch, seq_len)
            branch_outputs.append(b)
        x = torch.cat(branch_outputs, dim=1)          # (batch, sum(out_ch), seq_len)
        x = self.conv_dropout(x)
        x = x.transpose(1, 2)                         # (batch, seq_len, sum(out_ch)) for LSTM

        lstm_out, (h_n, c_n) = self.lstm(x)
        if self.lstm.bidirectional:
            # concat final forward + backward hidden states of the last layer
            final_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            final_hidden = h_n[-1]

        logits = self.classifier(final_hidden)         # (batch, num_classes)
        return logits
