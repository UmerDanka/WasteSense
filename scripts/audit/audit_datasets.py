"""Read-only WasteSense dataset audit. Run from the waste project root."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps
import imagehash

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".jfif"}


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(root, output, name, folder, expected_n, expected_c, threshold, included=None):
    base = root / folder
    if not base.is_dir():
        raise FileNotFoundError(base)
    out = output / name
    out.mkdir(parents=True, exist_ok=True)
    rows, errors, ignored = [], [], []
    classes = sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith('.'))
    files = []
    for p in sorted(base.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(base)
        if len(rel.parts) >= 2 and rel.parts[0] in {c.name for c in classes} and p.suffix.lower() in EXTENSIONS:
            if included is None or p.relative_to(root).as_posix() in included:
                files.append((p, rel.parts[0]))
        else:
            ignored.append({'path': p.relative_to(root).as_posix()})
    if len(files) != expected_n or (included is not None and len(files) != len(included)):
        raise ValueError('Source pool does not match manifest')
    print(f'\n{name}: {len(files):,} candidate images', flush=True)
    for i, (p, label) in enumerate(files, 1):
        rel = p.relative_to(root).as_posix()
        try:
            file_hash = hashlib.sha256(p.read_bytes()).hexdigest()
            with Image.open(p) as im:
                im.load()
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                w, h = rgb.size
                pixel_hash = hashlib.sha256(f'{w}x{h}:'.encode() + rgb.tobytes()).hexdigest()
                phash = str(imagehash.phash(rgb, hash_size=8))
            rows.append(dict(path=rel, label=label, width=w, height=h, sha256=file_hash,
                             pixel_sha256=pixel_hash, phash=phash))
        except Exception as e:
            errors.append(dict(path=rel, label=label, error=f'{type(e).__name__}: {e}'))
        if i % 1000 == 0 or i == len(files):
            print(f'  hashed {i:,}/{len(files):,}', flush=True)
    fields = ['path', 'label', 'width', 'height', 'sha256', 'pixel_sha256', 'phash']
    write_csv(out / 'images.csv', fields, rows)
    write_csv(out / 'unreadable.csv', ['path', 'label', 'error'], errors)
    write_csv(out / 'ignored_files.csv', ['path'], ignored)
    counts = Counter(r['label'] for r in rows)
    candidates = Counter(label for _, label in files)
    write_csv(out / 'class_counts.csv', ['label', 'candidate_images', 'readable_images'],
              [dict(label=c.name, candidate_images=candidates[c.name], readable_images=counts[c.name]) for c in classes])
    summary = dict(expected_images=expected_n, expected_classes=expected_c, class_folders=len(classes),
                   candidate_images=len(files), readable_images=len(rows), unreadable_images=len(errors),
                   ignored_files=len(ignored), class_counts=dict(sorted(counts.items())))
    for field, prefix in [('sha256', 'exact_file'), ('pixel_sha256', 'exact_pixel')]:
        groups = defaultdict(list)
        for r in rows:
            groups[r[field]].append(r)
        dup = [members for members in groups.values() if len(members) > 1]
        dup_rows = []
        conflicts = 0
        for k, members in enumerate(dup, 1):
            conflict = len({r['label'] for r in members}) > 1
            conflicts += conflict
            for r in members:
                dup_rows.append(dict(group_id=k, group_size=len(members), cross_label=conflict,
                                     label=r['label'], path=r['path'], hash=r[field]))
        write_csv(out / f'{prefix}_duplicates.csv', ['group_id','group_size','cross_label','label','path','hash'], dup_rows)
        summary[f'{prefix}_groups'] = len(dup)
        summary[f'{prefix}_images_in_groups'] = sum(map(len, dup))
        summary[f'{prefix}_extra_copies'] = sum(len(g)-1 for g in dup)
        summary[f'{prefix}_cross_label_groups'] = conflicts
    # Pigeonhole indexing: with threshold+1 disjoint bands, every pair
    # within threshold Hamming distance shares at least one identical band.
    # These are candidate pairs, not verified duplicate groups.
    bands = threshold + 1
    q, rem = divmod(64, bands)
    widths = [q + (j < rem) for j in range(bands)]
    masks, shifts, offset = [], [], 0
    for width in widths:
        masks.append((1 << width) - 1)
        shifts.append(offset)
        offset += width
    index = [defaultdict(list) for _ in widths]
    hashes = [int(r['phash'], 16) for r in rows]
    near_count = cross_count = 0
    with (out / 'near_duplicate_candidates.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['path_a','label_a','path_b','label_b','hamming_distance','cross_label'])
        writer.writeheader()
        for i, h in enumerate(hashes):
            keys = [(h >> shift) & mask for shift, mask in zip(shifts, masks)]
            possible = set()
            for bucket, key in zip(index, keys):
                possible.update(bucket.get(key, ()))
            for j in sorted(possible):
                if rows[i]['pixel_sha256'] == rows[j]['pixel_sha256']:
                    continue
                distance = (h ^ hashes[j]).bit_count()
                if distance <= threshold:
                    a, b = rows[j], rows[i]
                    conflict = a['label'] != b['label']
                    near_count += 1
                    cross_count += conflict
                    writer.writerow(dict(path_a=a['path'], label_a=a['label'], path_b=b['path'],
                                         label_b=b['label'], hamming_distance=distance, cross_label=conflict))
            for bucket, key in zip(index, keys):
                bucket[key].append(i)
    summary.update(phash_threshold=threshold, near_candidate_pairs=near_count, near_cross_label_pairs=cross_count)
    print(f'  readable={len(rows):,} | unreadable={len(errors)} | exact file groups={summary["exact_file_groups"]} | exact pixel groups={summary["exact_pixel_groups"]} | near candidates={near_count:,} | cross-label near candidates={cross_count:,}', flush=True)
    return summary


DATASETS = {'trashnet': ('trashnet', 2527, 6), 'realwaste': ('RealWaste', 4752, 9)}


def main():
    ap = argparse.ArgumentParser(description='Hash active folder-structured datasets; retain existing reports.')
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--dataset', choices=['all', *DATASETS], default='all')
    args = ap.parse_args()
    root = args.root.resolve(); out = root/'audit'
    summary_path = out/'summary.json'
    report = json.loads(summary_path.read_text(encoding='utf-8-sig')) if summary_path.exists() else {}
    for name, (folder, n, c) in DATASETS.items():
        if args.dataset not in ('all', name): continue
        d = out/name
        required = ['images.csv','class_counts.csv','exact_file_duplicates.csv','exact_pixel_duplicates.csv','near_duplicate_candidates.csv','unreadable.csv','ignored_files.csv']
        existing = [x for x in required if (d/x).exists()]
        if existing:
            if len(existing) != len(required): raise ValueError(f'Incomplete existing audit: {d}. Preserve and inspect before rerunning.')
            print(f'{name}: existing audit retained'); continue
        result = audit(root, out, name, folder, n, c, 6)
        (d/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        report[name] = result
        summary_path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Hash audit complete; existing reviews unchanged.')

if __name__ == '__main__': main()
