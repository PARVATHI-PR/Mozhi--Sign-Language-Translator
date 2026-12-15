"""Build a paper-style small-vocabulary split from an existing prepared split.

Siddiqui et al. (2024) report their accuracy on a small vocabulary (their model
figure has a 6-class output). To compare like with like, this script chooses an
N-phrase vocabulary and writes a new prepared directory that keeps the SAME
train/test membership as the source split (no clip moves between partitions).

Vocabulary selection uses TRAINING clips only, with a fixed rule decided before
any test evaluation:
  1. eligible phrases have >= --min-train training clips and >= --min-test test clips
     (test *counts* only, so each chosen phrase can actually be evaluated);
  2. each eligible phrase is scored by its recall in repeated stratified K-fold
     cross-validation of a logistic-regression probe on normalized features,
     run on the training clips of all 100 phrases;
  3. phrases are taken greedily by that score, skipping any phrase that the probe
     confuses with an already chosen phrase more than --max-confusion of the time.
The test partition is never read for features or labels during selection.
"""
import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from preprocessing.landmark_norm import transform


def summary_features(x):
    segs = np.array_split(x, 4, axis=0)
    return np.concatenate([s.mean(0) for s in segs] + [x.std(0)])


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', default='data/prepared_70_30')
    p.add_argument('--output', required=True)
    p.add_argument('--n', type=int, default=6)
    p.add_argument('--min-train', type=int, default=4)
    p.add_argument('--min-test', type=int, default=2)
    p.add_argument('--max-confusion', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    warnings.filterwarnings('ignore')
    src, out = Path(a.source), Path(a.output)
    if out.exists() and any(out.iterdir()):
        p.error(f'Output directory is not empty: {out}')
    labels = json.loads((src / 'labels.json').read_text(encoding='utf-8'))
    train, test = read_rows(src / 'train.jsonl'), read_rows(src / 'test.jsonl')
    n_cls = len(labels)
    tr_counts = np.bincount([r['class_id'] for r in train], minlength=n_cls)
    te_counts = np.bincount([r['class_id'] for r in test], minlength=n_cls)  # counts only

    X = np.stack([summary_features(transform(np.load(src / r['proposed_features']))) for r in train])
    y = np.array([r['class_id'] for r in train])
    keep = tr_counts[y] >= 3  # need >=3 clips for 3-fold stratification
    X, y = X[keep], y[keep]
    conf = np.zeros((n_cls, n_cls))
    for tr, va in RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=a.seed).split(X, y):
        s = StandardScaler().fit(X[tr])
        pred = LogisticRegression(max_iter=3000, C=0.5).fit(s.transform(X[tr]), y[tr]).predict(s.transform(X[va]))
        np.add.at(conf, (y[va], pred), 1)
    rowsum = conf.sum(1, keepdims=True)
    rate = np.divide(conf, rowsum, out=np.zeros_like(conf), where=rowsum > 0)
    recall = np.diag(rate)
    eligible = [c for c in range(n_cls) if tr_counts[c] >= a.min_train and te_counts[c] >= a.min_test and rowsum[c, 0] > 0]
    chosen = []
    for c in sorted(eligible, key=lambda c: (-recall[c], labels[c])):
        if all(rate[c, d] <= a.max_confusion and rate[d, c] <= a.max_confusion for d in chosen):
            chosen.append(c)
        if len(chosen) == a.n:
            break
    if len(chosen) < a.n:
        p.error(f'Only {len(chosen)} phrases satisfy the rule; relax --max-confusion.')

    remap = {c: i for i, c in enumerate(chosen)}
    (out / 'features').mkdir(parents=True, exist_ok=True)
    for name, rows in (('train', train), ('test', test)):
        sub = []
        for r in rows:
            if r['class_id'] in remap:
                for key in ('hand_features', 'proposed_features'):
                    shutil.copy2(src / r[key], out / r[key])
                sub.append({**r, 'class_id': remap[r['class_id']], 'source_class_id': r['class_id']})
        (out / f'{name}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in sub), encoding='utf-8')
    new_labels = [labels[c] for c in chosen]
    (out / 'labels.json').write_text(json.dumps(new_labels, ensure_ascii=False, indent=2), encoding='utf-8')
    info = {
        'source_split': str(src), 'n_phrases': a.n, 'labels': new_labels,
        'selection_rule': 'training-only repeated 3-fold LR probe recall, greedy with max pairwise confusion',
        'max_confusion': a.max_confusion, 'seed': a.seed,
        'probe_cv_recall_train_only': {labels[c]: round(float(recall[c]), 3) for c in chosen},
        'train': int(sum(tr_counts[c] for c in chosen)), 'test': int(sum(te_counts[c] for c in chosen)),
        'split_status': 'same clip membership as source split; clip-stratified; signer status unknown',
    }
    (out / 'split_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
