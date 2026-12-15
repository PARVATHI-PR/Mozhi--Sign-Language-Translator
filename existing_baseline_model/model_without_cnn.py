"""Landmark CTC ablation with the 1D CNN removed: BiGRU -> gloss logits."""
import torch
from torch import nn


class LandmarkCTCBaselineWithoutCNN(nn.Module):
    def __init__(self, vocab_size: int, input_dim: int = 276, hidden: int = 256):
        super().__init__()
        self.temporal = nn.GRU(input_dim, hidden, num_layers=2, batch_first=True,
                               bidirectional=True, dropout=0.25)
        self.classifier = nn.Linear(2 * hidden, vocab_size)

    def forward(self, x, lengths=None):
        x, _ = self.temporal(x)
        return self.classifier(x)
