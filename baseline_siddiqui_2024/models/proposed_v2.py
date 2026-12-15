"""Improved proposed models on normalized landmark features.

Input is the normalized feature sequence from preprocessing/landmark_norm.py
([T, OUT_FEATURES]), not raw landmarks.

Architectures (select with model_config["arch"]):
  gru   conv + BiGRU + attention pooling (default; original proposed_v2)
  mska  multi-stream keypoint attention, after MSKA (Guan et al., Pattern
        Recognition 2025): separate left-hand, right-hand and body streams,
        each with spatial and motion (velocity) channels as in SpaMo (Hwang et
        al., NAACL 2025), fused by attention, with per-stream heads trained by
        self-distillation from the fused head.

Both expose embed(x) -> pooled vector, used by the SignCL-style contrastive loss
(Ye et al., NeurIPS 2024) in training/train_v2.py.
"""
import torch
from torch import nn
import torch.nn.functional as F

# Column layout of landmark_norm.transform output (OUT_FEATURES = 396).
_P = 25 * 2            # body pose xy
_H = 21 * 2            # one hand xy in body frame
_S = 21 * 3            # one hand shape (wrist-relative xyz)
POSE = list(range(0, _P))
HAND_L = list(range(_P, _P + _H))
HAND_R = list(range(_P + _H, _P + 2 * _H))
SHAPE_L = list(range(_P + 2 * _H, _P + 2 * _H + _S))
SHAPE_R = list(range(_P + 2 * _H + _S, _P + 2 * _H + 2 * _S))
PRES = _P + 2 * _H + 2 * _S          # 260, 261
VEL = PRES + 2                        # 262
VEL_POSE = list(range(VEL, VEL + _P))
VEL_L = list(range(VEL + _P, VEL + _P + _H))
VEL_R = list(range(VEL + _P + _H, VEL + _P + 2 * _H))
STREAMS = {
    'left': HAND_L + SHAPE_L + [PRES] + VEL_L,
    'right': HAND_R + SHAPE_R + [PRES + 1] + VEL_R,
    'body': POSE + VEL_POSE,
}


class ConvBlock(nn.Module):
    def __init__(self, dim, kernel=5, dropout=0.2, dilation=1):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel, padding=dilation * (kernel // 2), dilation=dilation, groups=dim)
        self.pw = nn.Conv1d(dim, dim, 1)
        self.norm = nn.BatchNorm1d(dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [B,C,T]
        return x + self.drop(self.act(self.norm(self.pw(self.dw(x)))))


class AttnPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, y):  # [B,T,D] -> [B,2D]
        w = torch.softmax(self.score(y).squeeze(-1), dim=1)
        return torch.cat([(w.unsqueeze(-1) * y).sum(1), y.mean(1)], dim=-1)


class ProposedV2(nn.Module):
    def __init__(self, classes, features, dim=160, hidden=128, dropout=0.35, input_dropout=0.1, arch='gru'):
        super().__init__()
        self.input_norm = nn.LayerNorm(features)
        self.input_drop = nn.Dropout(input_dropout)
        self.proj = nn.Sequential(nn.Linear(features, dim), nn.GELU(), nn.Dropout(dropout))
        self.convs = nn.Sequential(ConvBlock(dim, 5, dropout * 0.5), ConvBlock(dim, 5, dropout * 0.5))
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Dropout(dropout), nn.Linear(4 * hidden, classes))

    def embed(self, x):  # [B,T,F] -> [B,4H]
        x = self.proj(self.input_drop(self.input_norm(x)))
        x = self.convs(x.transpose(1, 2)).transpose(1, 2)
        y, _ = self.gru(x)
        w = torch.softmax(self.attn(y).squeeze(-1), dim=1)
        return torch.cat([(w.unsqueeze(-1) * y).sum(1), y.mean(1)], dim=-1)

    def forward(self, x):
        return self.head(self.embed(x))

    def aux_loss(self, x, y, lossfn):
        return None


class StreamEncoder(nn.Module):
    """Temporal conv encoder for one keypoint stream (no recurrence: fast on CPU)."""
    def __init__(self, n_in, dim, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(n_in)
        self.proj = nn.Sequential(nn.Linear(n_in, dim), nn.GELU(), nn.Dropout(dropout))
        self.convs = nn.Sequential(ConvBlock(dim, 5, dropout * 0.5, 1), ConvBlock(dim, 5, dropout * 0.5, 2),
                                   ConvBlock(dim, 5, dropout * 0.5, 4))
        self.pool = AttnPool(dim)

    def forward(self, x):
        h = self.proj(self.norm(x))
        h = self.convs(h.transpose(1, 2)).transpose(1, 2)
        return self.pool(h)  # [B,2*dim]


class MSKA(nn.Module):
    def __init__(self, classes, features, dim=96, hidden=None, dropout=0.35, input_dropout=0.1, arch='mska',
                 distill_weight=1.0, distill_temp=2.0):
        super().__init__()
        self.names = list(STREAMS)
        for name in self.names:
            self.register_buffer(f'idx_{name}', torch.tensor(STREAMS[name]), persistent=False)
        self.input_drop = nn.Dropout(input_dropout)
        self.encoders = nn.ModuleDict({n: StreamEncoder(len(STREAMS[n]), dim, dropout) for n in self.names})
        self.stream_heads = nn.ModuleDict({n: nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * dim, classes))
                                           for n in self.names})
        self.fuse_score = nn.Linear(2 * dim, 1)  # attention over streams
        self.head = nn.Sequential(nn.LayerNorm(2 * dim * len(self.names)), nn.Dropout(dropout),
                                  nn.Linear(2 * dim * len(self.names), classes))
        self.distill_weight, self.distill_temp = distill_weight, distill_temp

    def _streams(self, x):
        x = self.input_drop(x)
        return {n: self.encoders[n](x.index_select(-1, getattr(self, f'idx_{n}'))) for n in self.names}

    def _fuse(self, s):
        stack = torch.stack([s[n] for n in self.names], dim=1)  # [B,S,D]
        w = torch.softmax(self.fuse_score(stack).squeeze(-1), dim=1).unsqueeze(-1)
        return (w * stack * len(self.names)).flatten(1)

    def embed(self, x):
        return self._fuse(self._streams(x))

    def forward(self, x):
        return self.head(self.embed(x))

    def aux_loss(self, x, y, lossfn):
        """Per-stream classification + self-distillation from the fused head (MSKA)."""
        s = self._streams(x)
        fused = self.head(self._fuse(s))
        t = self.distill_temp
        teacher = F.softmax(fused.detach() / t, dim=-1)
        loss = lossfn(fused, y)
        for n in self.names:
            z = self.stream_heads[n](s[n])
            loss = loss + 0.5 * lossfn(z, y) + self.distill_weight * (t * t) * F.kl_div(
                F.log_softmax(z / t, dim=-1), teacher, reduction='batchmean')
        return loss


def build_model(classes, features, **cfg):
    arch = cfg.get('arch', 'gru')
    if arch == 'mska':
        return MSKA(classes, features, **cfg)
    return ProposedV2(classes, features, **cfg)


class Ensemble(nn.Module):
    """Averages softmax probabilities of several members; returns log-probs."""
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
        m = build_model(len(checkpoint["labels"]), checkpoint["features"], **cfg)
        m.load_state_dict(sd)
        members.append(m)
    return Ensemble(members).eval()
