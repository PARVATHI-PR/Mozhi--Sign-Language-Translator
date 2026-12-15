"""Train the improved proposed model (ProposedV2) on a prepared split.

Two modes:
  --cv K     K-fold cross-validation *inside the training split only* (for choosing
             settings without touching the test set). Writes a JSON summary.
  default    Train an ensemble of --seeds members on the full training split for a
             fixed number of epochs and save one checkpoint (no-overwrite).

Improvements over the original proposed model:
  * signer-invariant normalized features + velocities (preprocessing/landmark_norm.py)
  * consistent left/right hand assignment and gap interpolation
  * data augmentation: temporal crop/speed, affine, noise, mirror, detector dropout
  * conv + BiGRU + attention pooling, label smoothing, mixup, AdamW + cosine schedule
  * no "best validation loss" checkpointing (it selected epoch 1-3 models before)
  * seed ensemble with probability averaging
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import torch.nn.functional as F

from models.proposed_v2 import build_model
from preprocessing.landmark_norm import OUT_FEATURES, augment, transform

DEFAULTS = dict(epochs=150, batch_size=16, lr=2e-3, weight_decay=0.05, label_smoothing=0.1,
                mixup=0.2, mirror_p=0.3, warmup=8, signcl=0.0, signcl_temp=0.1)
MODEL_DEFAULTS = dict(arch='gru', dim=160, hidden=128, dropout=0.35, input_dropout=0.1)


def supcon_loss(e1, e2, y, temp):
    """SignCL-style supervised contrastive loss (Ye et al., NeurIPS 2024).

    Two augmented views per clip; same-phrase embeddings are pulled together and
    different-phrase embeddings pushed apart, reducing representation density.
    """
    z = F.normalize(torch.cat([e1, e2]), dim=-1)
    labels = torch.cat([y, y])
    sim = z @ z.t() / temp
    self_mask = torch.eye(len(z), dtype=torch.bool)
    sim = sim.masked_fill(self_mask, -1e9)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(log_prob * pos).sum(1).div(pos.sum(1).clamp_min(1)).mean()


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


class AugmentedSet(Dataset):
    def __init__(self, raws, labels, train, mirror_p, seed, two_views=False):
        self.raws, self.labels, self.train, self.mirror_p = raws, labels, train, mirror_p
        self.two_views = two_views
        self.rng = np.random.default_rng(seed)
        self.cached = None if train else [transform(r) for r in raws]

    def __len__(self):
        return len(self.raws)

    def _view(self, i):
        return torch.from_numpy(transform(augment(self.raws[i], self.rng, self.mirror_p)))

    def __getitem__(self, i):
        if not self.train:
            return torch.from_numpy(self.cached[i]), int(self.labels[i])
        if self.two_views:
            return self._view(i), self._view(i), int(self.labels[i])
        return self._view(i), int(self.labels[i])


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def train_one(raws, labels, n_classes, hp, mcfg, seed, eval_raws=None, eval_labels=None, log=None):
    set_seed(seed)
    two_views = hp['signcl'] > 0
    ds = AugmentedSet(raws, labels, True, hp['mirror_p'], seed, two_views)
    dl = DataLoader(ds, batch_size=hp['batch_size'], shuffle=True, drop_last=len(ds) > hp['batch_size'])
    model = build_model(n_classes, OUT_FEATURES, **mcfg)
    if hp['mixup'] > 0 and (two_views or mcfg.get('arch') == 'mska'):
        raise ValueError('mixup is only supported for arch=gru without --signcl')
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    steps = hp['epochs'] * len(dl)
    warm = hp['warmup'] * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    lossfn = nn.CrossEntropyLoss(label_smoothing=hp['label_smoothing'])
    history = []
    for epoch in range(1, hp['epochs'] + 1):
        model.train(); losses = []
        for batch in dl:
            x, y = batch[0], batch[-1]
            if hp['mixup'] > 0:
                lam = float(np.random.beta(hp['mixup'], hp['mixup']))
                perm = torch.randperm(len(x))
                z = model(lam * x + (1 - lam) * x[perm])
                loss = lam * lossfn(z, y) + (1 - lam) * lossfn(z, y[perm])
            else:
                loss = model.aux_loss(x, y, lossfn)
                if loss is None:
                    loss = lossfn(model(x), y)
            if two_views:
                loss = loss + hp['signcl'] * supcon_loss(model.embed(x), model.embed(batch[1]), y, hp['signcl_temp'])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); losses.append(loss.item())
        rec = {'epoch': epoch, 'train_loss': float(np.mean(losses))}
        if eval_raws is not None and (epoch % 10 == 0 or epoch == hp['epochs']):
            rec['eval_accuracy'] = accuracy(model, eval_raws, eval_labels)
        history.append(rec)
        if log and ('eval_accuracy' in rec or epoch % 25 == 0):
            log(json.dumps(rec))
    return model.eval(), history


@torch.no_grad()
def predict_proba(models, raws):
    x = torch.from_numpy(np.stack([transform(r) for r in raws]))
    return torch.stack([m.eval()(x).softmax(-1) for m in models]).mean(0).numpy()


def accuracy(model, raws, labels):
    p = predict_proba([model], raws)
    model.train()
    return float((p.argmax(1) == np.asarray(labels)).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--output', help='checkpoint path (default checkpoints/proposed_v2.pt)')
    p.add_argument('--cv', type=int, default=0, help='K-fold CV on the train split only')
    p.add_argument('--cv-output', help='JSON summary path for --cv')
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    for k, v in {**DEFAULTS, **MODEL_DEFAULTS}.items():
        p.add_argument('--' + k.replace('_', '-'), type=type(v), default=v)
    a = p.parse_args()
    hp = {k: getattr(a, k) for k in DEFAULTS}
    mcfg = {k: getattr(a, k) for k in MODEL_DEFAULTS}
    torch.set_num_threads(min(4, torch.get_num_threads()))  # tiny model: more threads only add overhead
    root = Path(a.data)
    labels = json.loads((root / 'labels.json').read_text(encoding='utf-8'))
    rows = read_rows(root / 'train.jsonl')
    raws = [np.load(root / r['proposed_features']).astype(np.float32) for r in rows]
    y = np.array([r['class_id'] for r in rows])

    if a.cv:
        from sklearn.model_selection import StratifiedKFold
        import warnings; warnings.filterwarnings('ignore', category=UserWarning)
        folds = []
        start = time.perf_counter()
        for k, (tr, va) in enumerate(StratifiedKFold(a.cv, shuffle=True, random_state=a.seed).split(raws, y)):
            models = []
            for s in range(a.seeds):
                m, hist = train_one([raws[i] for i in tr], y[tr], len(labels), hp, mcfg, a.seed + 1000 * k + s,
                                    [raws[i] for i in va], y[va])
                models.append(m)
            single = [h['eval_accuracy'] for h in hist if 'eval_accuracy' in h]
            ens = float((predict_proba(models, [raws[i] for i in va]).argmax(1) == y[va]).mean())
            folds.append({'fold': k, 'val': len(va), 'ensemble_accuracy': ens, 'last_member_curve': single})
            print(json.dumps({'fold': k, 'ensemble_accuracy': ens, 'member_curve': single}), flush=True)
        summary = {'hp': hp, 'model': mcfg, 'seeds': a.seeds, 'folds': folds,
                   'mean_ensemble_accuracy': float(np.mean([f['ensemble_accuracy'] for f in folds])),
                   'seconds': time.perf_counter() - start}
        print(json.dumps({k: summary[k] for k in ('mean_ensemble_accuracy', 'seconds')}))
        if a.cv_output:
            Path(a.cv_output).parent.mkdir(parents=True, exist_ok=True)
            Path(a.cv_output).write_text(json.dumps(summary, indent=2))
        return

    dest = Path(a.output or 'checkpoints/proposed_v2.pt')
    if dest.exists():
        raise FileExistsError(f'Refusing to overwrite {dest}; choose another output.')
    dest.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter(); states = []; histories = []
    for s in range(a.seeds):
        m, hist = train_one(raws, y, len(labels), hp, mcfg, a.seed + s, log=lambda t: print(f'[seed {s}] {t}', flush=True))
        states.append({k: v.clone() for k, v in m.state_dict().items()}); histories.append(hist)
    seconds = time.perf_counter() - start
    torch.save({'state_dicts': states, 'labels': labels, 'model': 'proposed_v2', 'features': OUT_FEATURES,
                'raw_features': 258, 'seq_len': 48, 'model_config': mcfg, 'config': hp}, dest)
    dest.with_suffix('.history.json').write_text(json.dumps(
        {'training_seconds': seconds, 'seed': a.seed, 'seeds': a.seeds, 'history': histories}, indent=2))
    print(f'Saved {dest} ({a.seeds} members, {seconds:.1f}s)')


if __name__ == '__main__':
    main()
