"""Improved proposed model: temporal-conv + BiGRU encoder with attention pooling.

Input is the normalized feature sequence from preprocessing/landmark_norm.py
([T, OUT_FEATURES]), not raw landmarks. Designed for very small datasets:
narrow layers, heavy dropout, feature-level dropout and attention pooling.
"""
import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, dim, kernel=5, dropout=0.2):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.pw = nn.Conv1d(dim, dim, 1)
        self.norm = nn.BatchNorm1d(dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [B,C,T]
        return x + self.drop(self.act(self.norm(self.pw(self.dw(x)))))


class ProposedV2(nn.Module):
    def __init__(self, classes, features, dim=160, hidden=128, dropout=0.35, input_dropout=0.1):
        super().__init__()
        self.input_norm = nn.LayerNorm(features)
        self.input_drop = nn.Dropout(input_dropout)
        self.proj = nn.Sequential(nn.Linear(features, dim), nn.GELU(), nn.Dropout(dropout))
        self.convs = nn.Sequential(ConvBlock(dim, 5, dropout * 0.5), ConvBlock(dim, 5, dropout * 0.5))
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Dropout(dropout), nn.Linear(4 * hidden, classes))

    def forward(self, x):  # [B,T,F]
        x = self.proj(self.input_drop(self.input_norm(x)))
        x = self.convs(x.transpose(1, 2)).transpose(1, 2)
        y, _ = self.gru(x)
        w = torch.softmax(self.attn(y).squeeze(-1), dim=1)
        pooled = torch.cat([(w.unsqueeze(-1) * y).sum(1), y.mean(1)], dim=-1)
        return self.head(pooled)


class Ensemble(nn.Module):
    """Averages softmax probabilities of several ProposedV2 members; returns log-probs."""
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        probs = torch.stack([m(x).softmax(-1) for m in self.members]).mean(0)
        return probs.clamp_min(1e-8).log()


def load_ensemble(checkpoint):
    """Build an eval-mode Ensemble from a train_v2 checkpoint dict."""
    cfg = checkpoint["model_config"]
    members = []
    for sd in checkpoint["state_dicts"]:
        m = ProposedV2(len(checkpoint["labels"]), checkpoint["features"], **cfg)
        m.load_state_dict(sd)
        members.append(m)
    return Ensemble(members).eval()
