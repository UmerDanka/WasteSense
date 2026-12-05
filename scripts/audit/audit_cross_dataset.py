"""Screen cross-dataset duplicates using existing WasteSense hash manifests.
Run from project root. No image files are read, changed or removed.
"""
import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

DATASETS = ('trashnet', 'realwaste', 'mmorwad')
EXPECTED = {'trashnet': 2527, 'realwaste': 4752, 'mmorwad': 3300}
FIELDS = ['dataset_a', 'path_a', 'label_a', 'dataset_b', 'path_b', 'label_b',
          'sha256_match', 'pixel_sha256_match', 'hamming_distance']


def load(root, dataset):
    path = root / 'audit' / dataset / 'images.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) > EXPECTED[dataset] or len({r['path'] for r in rows}) != len(rows):
        raise ValueError(f'{path}: unexpected image count or repeated path')
    for r in rows:
        for key, length in [('sha256', 64), ('pixel_sha256', 64), ('phash', 16)]:
            if len(r[key]) != length:
                raise ValueError(f'Invalid {key}: {r["path"]}')
            int(r[key], 16)
        r['h'] = int(r['phash'], 16)
    return rows


def compare(a_name, a_rows, b_name, b_rows, threshold, exact_writer, near_writer):
    # With threshold+1 disjoint bit bands, any pair within the
    # Hamming threshold must agree in at least one band.
    q, rem = divmod(64, threshold + 1)
    bands = []
    offset = 0
    for j in range(threshold + 1):
        width = q + (j < rem)
        bands.append((offset, (1 << width) - 1))
        offset += width
    index = [defaultdict(list) for _ in bands]
    by_file, by_pixel = defaultdict(list), defaultdict(list)
    for i, r in enumerate(b_rows):
        by_file[r['sha256']].append(i)
        by_pixel[r['pixel_sha256']].append(i)
        for bucket, (shift, mask) in zip(index, bands):
            bucket[(r['h'] >> shift) & mask].append(i)
    stats = dict(exact_pairs=0, exact_file_pairs=0, exact_pixel_pairs=0,
                 near_candidate_pairs=0)
    involved = {key: [set(), set()] for key in ('exact', 'near')}
    for a in a_rows:
        exact = set(by_file.get(a['sha256'], ())) | set(by_pixel.get(a['pixel_sha256'], ()))
        possible = set(exact)
        for bucket, (shift, mask) in zip(index, bands):
            possible.update(bucket.get((a['h'] >> shift) & mask, ()))
        for j in sorted(possible):
            b = b_rows[j]
            dist = (a['h'] ^ b['h']).bit_count()
            if j not in exact and dist > threshold:
                continue
            row = dict(dataset_a=a_name, path_a=a['path'], label_a=a['label'],
                       dataset_b=b_name, path_b=b['path'], label_b=b['label'],
                       sha256_match=a['sha256'] == b['sha256'],
                       pixel_sha256_match=a['pixel_sha256'] == b['pixel_sha256'],
                       hamming_distance=dist)
            if j in exact:
                exact_writer.writerow(row)
                stats['exact_pairs'] += 1
                stats['exact_file_pairs'] += row['sha256_match']
                stats['exact_pixel_pairs'] += row['pixel_sha256_match']
                kind = 'exact'
            else:
                near_writer.writerow(row)
                stats['near_candidate_pairs'] += 1
                kind = 'near'
            involved[kind][0].add(a['path'])
            involved[kind][1].add(b['path'])
    for kind, (left, right) in involved.items():
        stats[f'{kind}_unique_images_a'] = len(left)
        stats[f'{kind}_unique_images_b'] = len(right)
    return stats


def main():
    ap = argparse.ArgumentParser(description='Screen cross-dataset hash duplicates across available active datasets.')
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--threshold', type=int, default=6)
    args = ap.parse_args()
    root = args.root.resolve()
    out = root / 'audit/cross_dataset'
    out.mkdir(parents=True, exist_ok=True)
    available = [d for d in DATASETS if (root / 'audit' / d / 'images.csv').is_file()]
    if len(available) < 2:
        raise ValueError(f'Need at least 2 audited datasets, found: {available}')
    rows = {d: load(root, d) for d in available}
    exact_path, near_path = out / 'exact_matches.csv', out / 'near_candidates.csv'
    tmp_exact, tmp_near = exact_path.with_suffix('.tmp'), near_path.with_suffix('.tmp')
    summary = {
        'phash_threshold': args.threshold,
        'datasets': {d: len(rows[d]) for d in available},
        'comparisons': {},
    }
    with tmp_exact.open('w', encoding='utf-8-sig', newline='') as ef, \
            tmp_near.open('w', encoding='utf-8-sig', newline='') as nf:
        ew, nw = csv.DictWriter(ef, fieldnames=FIELDS), csv.DictWriter(nf, fieldnames=FIELDS)
        ew.writeheader()
        nw.writeheader()
        for a, b in combinations(available, 2):
            print(f'Comparing {a} vs {b}...', flush=True)
            stats = compare(a, rows[a], b, rows[b], args.threshold, ew, nw)
            summary['comparisons'][f'{a}_vs_{b}'] = stats
            print(stats, flush=True)
    tmp_exact.replace(exact_path)
    tmp_near.replace(near_path)
    summary['total_exact_pairs'] = sum(s['exact_pairs'] for s in summary['comparisons'].values())
    summary['total_near_candidate_pairs'] = sum(s['near_candidate_pairs'] for s in summary['comparisons'].values())
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('Cross-dataset hash screening complete. Prior manual decisions unchanged.')

if __name__ == '__main__': main()
