"""Cross-validate classical classifiers on normalized landmark summaries.

Uses the TRAINING split only (repeated stratified K-fold); the test split is not
read. Writes a JSON table of mean CV accuracy per model.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from preprocessing.landmark_norm import transform


def summarize(x, segments):
    segs = np.array_split(x, segments, axis=0)
    return np.concatenate([s.mean(0) for s in segs] + [x.std(0), x.max(0) - x.min(0)])


def models():
    return {
        'logreg_C0.5': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=0.5)),
        'logreg_C0.05': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=0.05)),
        'linear_svm': lambda: make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=20000)),
        'rbf_svm': lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma='scale')),
        'ridge': lambda: make_pipeline(StandardScaler(), RidgeClassifier(alpha=100.0)),
        'lda_shrinkage': lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')),
        'pca_lda': lambda: make_pipeline(StandardScaler(), PCA(0.95, random_state=0), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')),
        'knn_cosine': lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1, metric='cosine')),
        'extra_trees': lambda: ExtraTreesClassifier(500, max_features='sqrt', n_jobs=4, random_state=0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--folds', type=int, default=4)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--segments', type=int, nargs='+', default=[4, 6])
    p.add_argument('--output', required=True)
    a = p.parse_args()
    warnings.filterwarnings('ignore')
    root = Path(a.data)
    rows = [json.loads(s) for s in (root / 'train.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    T = [transform(np.load(root / r['proposed_features'])) for r in rows]
    y = np.array([r['class_id'] for r in rows])
    results = {}
    for seg in a.segments:
        X = np.stack([summarize(t, seg) for t in T])
        for name, make in models().items():
            start = time.perf_counter(); accs = []
            for tr, va in RepeatedStratifiedKFold(n_splits=a.folds, n_repeats=a.repeats, random_state=0).split(X, y):
                m = make().fit(X[tr], y[tr])
                accs.append(float((m.predict(X[va]) == y[va]).mean()))
            key = f'{name}@seg{seg}'
            results[key] = {'cv_accuracy': float(np.mean(accs)), 'std': float(np.std(accs)), 'seconds': time.perf_counter() - start}
            print(f"{key:28s} {results[key]['cv_accuracy']:.3f} +/- {results[key]['std']:.3f}", flush=True)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps({'data': str(root), 'folds': a.folds, 'repeats': a.repeats,
                                          'results': dict(sorted(results.items(), key=lambda kv: -kv[1]['cv_accuracy']))}, indent=2))


if __name__ == '__main__':
    main()
