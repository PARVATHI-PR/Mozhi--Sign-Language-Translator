"""Standalone stacked LSTM classifier for 30-frame hand landmark sequences."""
import torch
from torch import nn


class SiddiquiLSTM(nn.Module):
    def __init__(self, classes, input_dim=126, hidden_sizes=(64, 128, 64)):
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden_sizes[0], batch_first=True)
        self.lstm2 = nn.LSTM(hidden_sizes[0], hidden_sizes[1], batch_first=True)
        self.lstm3 = nn.LSTM(hidden_sizes[1], hidden_sizes[2], batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_sizes[2], 64), nn.ReLU(),
                                  nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, classes))

    def forward(self, x):
        x, _ = self.lstm1(x); x, _ = self.lstm2(x); x, _ = self.lstm3(x)
        return self.head(x[:, -1])


class ProposedSentenceGRU(nn.Module):
    """Mirror of root train_model.py architecture; root files remain untouched."""
    def __init__(self, classes, features=258):
        super().__init__()
        self.input_norm = nn.LayerNorm(features)
        self.gru = nn.GRU(features, 128, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.25)
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, classes))

    def forward(self, x):
        y, _ = self.gru(self.input_norm(x))
        return self.head(y.mean(dim=1))
