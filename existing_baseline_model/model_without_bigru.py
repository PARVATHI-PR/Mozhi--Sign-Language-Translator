"""Landmark CTC ablation with the Bi-GRU removed: 1D-CNN -> gloss logits."""
import torch
from torch import nn


class LandmarkCTCBaselineWithoutBiGRU(nn.Module):
    def __init__(self, vocab_size: int, input_dim: int = 276, hidden: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(input_dim, 256, 5, padding=2), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 256, 5, padding=2), nn.BatchNorm1d(256), nn.ReLU(),
        )
        self.classifier = nn.Linear(256, vocab_size)

    def forward(self, x, lengths=None):
        x = self.encoder(x.transpose(1, 2)).transpose(1, 2)
        return self.classifier(x)
