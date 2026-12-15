"""Create a traceable 258D JSONL manifest from the local auxiliary cache.

This is an inventory/conversion utility, not a split approval or evaluation step.
It drops the cache adapter's 18 appended zero channels and preserves source split
names only as provenance metadata.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', default='kd_mslrt_experiment/_run_data')
    parser.add_argument('--output', default='baseline_siddiqui_2024/data')
    args = parser.parse_args()
    root = Path.cwd()
    cache = (root / args.cache).resolve()
    output = (root / args.output).resolve()
    feature_dir = output / 'source_features'
    feature_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for partition in ('train', 'dev', 'test'):
        manifest = cache / f'{partition}.jsonl'
        for line in manifest.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            source = cache / item['features']
            x = np.load(source).astype(np.float32)
            if x.ndim != 2 or x.shape[1] != 276:
                raise ValueError(f'Expected cached [T,276] array, got {x.shape}: {source}')
            index = len(rows)
            name = f'{index:04d}.npy'
            np.save(feature_dir / name, x[:, :258])
            rows.append({
                'id': f'isl-cslrt-{index:04d}',
                'label': item['label'],
                'features': f'data/source_features/{name}',
                'source_partition': partition,
                'source_feature_file': source.relative_to(root).as_posix(),
            })
    (output / 'source_manifest.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    status = {
        'samples': len(rows),
        'labels': len({r['label'] for r in rows}),
        'source_partitions': {p: sum(r['source_partition'] == p for r in rows) for p in ('train', 'dev', 'test')},
        'feature_shape': '[48,258]',
        'signer_id': 'unavailable; omitted',
        'status': 'UNVERIFIED SOURCE MANIFEST; not a locked or fair test split',
        'provenance': 'Derived from kd_mslrt_experiment/_run_data manifests and features; removed source channels 258:276, which are appended zero padding.',
        'limitations': [
            'inherited source partitions are clip-random',
            'signer/session/source identity is unknown',
            'candidate gloss/label references have not been independently validated',
            'source_partition is provenance only and must not be treated as an approved split',
        ],
    }
    (output / 'source_manifest_status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
    print(json.dumps(status, indent=2))


if __name__ == '__main__':
    main()
