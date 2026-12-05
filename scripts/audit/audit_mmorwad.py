"""Read-only WasteSense integrity audit for MMoRWaD.

Run from the repository root (`C:\\Users\\Umer\\repository\\waste`).
Verifies alignment between MMoRWaD/dataset.csv, MMoRWaD/item_counts.jsonl,
and MMoRWaD/color_img/color_img/*.png; maps the 18 EU material codes to the
5 proposed macro-classes; and computes SHA-256 file hashes, SHA-256 decoded
RGB pixel hashes, and 64-bit perceptual hashes (pHash, distance <= 6).
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps
import imagehash

FILENAME_RE = re.compile(r'^(\d+)ic_(M\d+)H(\d+)T(\d)L(\d)C(\d)D(\d)\.png$')

# Canonical 5-class macro mapping aligned with EU recycling material code ranges.
MATERIAL_CODE_TO_CLASS5 = {
    'M01': 'plastic',          # Polyethylene Terephthalate (PET)
    'M02': 'plastic',          # High Density Polyethylene (HDPE)
    'M03': 'plastic',          # Polyvinyl Chloride (PVC)
    'M04': 'plastic',          # Low Density Polyethylene (LDPE)
    'M05': 'plastic',          # Polypropylene (PP)
    'M06': 'plastic',          # Polystyrene (PS)
    'M07': 'plastic',          # Other Plastic (Other)
    'M20': 'paper_cardboard',  # Cardboard (PAP)
    'M21': 'paper_cardboard',  # Paperboard (PAP)
    'M22': 'paper_cardboard',  # Paper (PAP)
    'M40': 'metal',            # Steel (FE)
    'M41': 'metal',            # Aluminium (ALU)
    'M70': 'glass',            # Clear Glass (GL)
    'M71': 'glass',            # Green Glass (GL)
    'M72': 'glass',            # Brown Glass (GL)
    'M81': 'composite',        # Paper/Cardboard + Plastic (C/PAP)
    'M84': 'composite',        # Paper/Cardboard + Plastic + Aluminum (C/PAP)
    'M90': 'composite',        # Plastic + Aluminium (C/PE)
}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def audit_mmorwad(root: Path, threshold: int = 6) -> dict:
    base = root / 'MMoRWaD'
    csv_path = base / 'dataset.csv'
    jsonl_path = base / 'item_counts.jsonl'
    img_dir = base / 'color_img' / 'color_img'
    for req in (csv_path, jsonl_path, img_dir):
        if not req.exists():
            raise FileNotFoundError(f'Missing required MMoRWaD path: {req}')

    out = root / 'audit' / 'mmorwad'
    out.mkdir(parents=True, exist_ok=True)

    with csv_path.open(encoding='utf-8-sig', newline='') as f:
        csv_rows = list(csv.DictReader(f))

    id_to_img: dict[int, tuple[Path, str]] = {}
    ignored = []
    for p in sorted(img_dir.iterdir()):
        if not p.is_file():
            continue
        m = FILENAME_RE.match(p.name)
        if not m:
            ignored.append({'path': p.relative_to(root).as_posix()})
            continue
        sample_id = int(m.group(1))
        if sample_id in id_to_img:
            raise ValueError(f'Duplicate sample ID in image directory: {sample_id}')
        id_to_img[sample_id] = (p, m.group(2))

    if len(csv_rows) != 3300 or len(id_to_img) != 3300:
        raise ValueError(f'Expected 3,300 samples, got csv={len(csv_rows)}, imgs={len(id_to_img)}')

    csv_ids = {int(r['ID']) for r in csv_rows}
    if csv_ids != set(id_to_img):
        raise ValueError('Mismatch between dataset.csv IDs and color_img filenames')

    # Cross-check item_counts.jsonl
    jl_counts = {}
    with jsonl_path.open(encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                jl_counts[obj['item_name']] = int(obj['number_of_samples'])
    csv_item_counts = Counter(r['Item'] for r in csv_rows)
    if dict(csv_item_counts) != jl_counts:
        raise ValueError('item_counts.jsonl does not match dataset.csv Item counts')

    rows, errors = [], []
    mat18_counts = Counter()
    mat18_code = {}
    item_to_mat18 = defaultdict(Counter)
    item_to_class5 = defaultdict(Counter)

    print(f'mmorwad: hashing {len(csv_rows):,} RGB images...', flush=True)
    for idx, meta in enumerate(sorted(csv_rows, key=lambda r: int(r['ID'])), 1):
        sid = int(meta['ID'])
        img_path, mcode = id_to_img[sid]
        if mcode not in MATERIAL_CODE_TO_CLASS5:
            raise ValueError(f'Unknown material code {mcode} for sample {sid}')
        label5 = MATERIAL_CODE_TO_CLASS5[mcode]
        mat18 = meta['Material']
        item_name = meta['Item']
        rel = img_path.relative_to(root).as_posix()

        mat18_counts[mat18] += 1
        mat18_code[mat18] = mcode
        item_to_mat18[item_name][mat18] += 1
        item_to_class5[item_name][label5] += 1

        try:
            file_hash = hashlib.sha256(img_path.read_bytes()).hexdigest()
            with Image.open(img_path) as im:
                im.load()
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                w, h = rgb.size
                pixel_hash = hashlib.sha256(f'{w}x{h}:'.encode() + rgb.tobytes()).hexdigest()
                phash = str(imagehash.phash(rgb, hash_size=8))
            rows.append({
                'path': rel,
                'label': label5,
                'width': w,
                'height': h,
                'sha256': file_hash,
                'pixel_sha256': pixel_hash,
                'phash': phash,
                'sample_id': sid,
                'item_name': item_name,
                'material_code': mcode,
                'material_18': mat18,
                'hue': meta['Hue'],
                'top_cap': meta['Top/Cap'],
                'label_present': meta['Label'],
                'contaminates': meta['Contaminates'],
                'deformation': meta['Deformation'],
            })
        except Exception as e:
            errors.append({'path': rel, 'label': label5, 'error': f'{type(e).__name__}: {e}'})
        if idx % 500 == 0 or idx == len(csv_rows):
            print(f'  hashed {idx:,}/{len(csv_rows):,}', flush=True)

    image_fields = [
        'path', 'label', 'width', 'height', 'sha256', 'pixel_sha256', 'phash',
        'sample_id', 'item_name', 'material_code', 'material_18',
        'hue', 'top_cap', 'label_present', 'contaminates', 'deformation',
    ]
    write_csv(out / 'images.csv', image_fields, rows)
    write_csv(out / 'unreadable.csv', ['path', 'label', 'error'], errors)
    write_csv(out / 'ignored_files.csv', ['path'], ignored)

    counts5 = Counter(r['label'] for r in rows)
    cand5 = Counter(MATERIAL_CODE_TO_CLASS5[id_to_img[int(r['ID'])][1]] for r in csv_rows)
    write_csv(
        out / 'class_counts.csv',
        ['label', 'candidate_images', 'readable_images'],
        [{'label': k, 'candidate_images': cand5[k], 'readable_images': counts5[k]} for k in sorted(cand5)],
    )
    write_csv(
        out / 'material18_counts.csv',
        ['material_code', 'material_18', 'macro_class_5', 'count'],
        [
            {
                'material_code': mat18_code[m],
                'material_18': m,
                'macro_class_5': MATERIAL_CODE_TO_CLASS5[mat18_code[m]],
                'count': c,
            }
            for m, c in sorted(mat18_counts.items(), key=lambda kv: mat18_code[kv[0]])
        ],
    )

    multi_label_rows = []
    for item_name, mat_ctr in sorted(item_to_mat18.items()):
        if len(mat_ctr) > 1:
            cls5_ctr = item_to_class5[item_name]
            multi_label_rows.append({
                'item_name': item_name,
                'total_samples': sum(mat_ctr.values()),
                'cross_macro_class_5': len(cls5_ctr) > 1,
                'macro_class_5_counts': json.dumps(dict(sorted(cls5_ctr.items()))),
                'material_18_counts': json.dumps(dict(sorted(mat_ctr.items()))),
            })
    write_csv(
        out / 'multi_label_items.csv',
        ['item_name', 'total_samples', 'cross_macro_class_5', 'macro_class_5_counts', 'material_18_counts'],
        multi_label_rows,
    )

    summary = {
        'expected_images': 3300,
        'expected_classes': 5,
        'material_18_classes': len(mat18_counts),
        'unique_items': len(csv_item_counts),
        'singleton_items': sum(1 for c in csv_item_counts.values() if c == 1),
        'max_item_samples': max(csv_item_counts.values()),
        'multi_material18_items': len(multi_label_rows),
        'multi_class5_items': sum(1 for r in multi_label_rows if r['cross_macro_class_5']),
        'candidate_images': len(csv_rows),
        'readable_images': len(rows),
        'unreadable_images': len(errors),
        'ignored_files': len(ignored),
        'class_counts': dict(sorted(counts5.items())),
        'material_mapping': MATERIAL_CODE_TO_CLASS5,
        'dataset_csv_sha256': hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        'item_counts_jsonl_sha256': hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
    }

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
                dup_rows.append({
                    'group_id': k,
                    'group_size': len(members),
                    'cross_label': conflict,
                    'label': r['label'],
                    'item_name': r['item_name'],
                    'path': r['path'],
                    'hash': r[field],
                })
        write_csv(
            out / f'{prefix}_duplicates.csv',
            ['group_id', 'group_size', 'cross_label', 'label', 'item_name', 'path', 'hash'],
            dup_rows,
        )
        summary[f'{prefix}_groups'] = len(dup)
        summary[f'{prefix}_images_in_groups'] = sum(map(len, dup))
        summary[f'{prefix}_extra_copies'] = sum(len(g) - 1 for g in dup)
        summary[f'{prefix}_cross_label_groups'] = conflicts

    # Pigeonhole band indexing for exact Hamming search <= threshold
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

    near_count = cross_count = same_item_near = 0
    near_fields = ['path_a', 'label_a', 'item_a', 'path_b', 'label_b', 'item_b',
                   'hamming_distance', 'cross_label', 'same_item']
    near_tmp = (out / 'near_duplicate_candidates.csv').with_suffix('.tmp')
    with near_tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=near_fields)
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
                    same_item = a['item_name'] == b['item_name']
                    near_count += 1
                    cross_count += conflict
                    same_item_near += same_item
                    writer.writerow({
                        'path_a': a['path'],
                        'label_a': a['label'],
                        'item_a': a['item_name'],
                        'path_b': b['path'],
                        'label_b': b['label'],
                        'item_b': b['item_name'],
                        'hamming_distance': distance,
                        'cross_label': conflict,
                        'same_item': same_item,
                    })
            for bucket, key in zip(index, keys):
                bucket[key].append(i)
    near_tmp.replace(out / 'near_duplicate_candidates.csv')

    summary.update({
        'phash_threshold': threshold,
        'near_candidate_pairs': near_count,
        'near_cross_label_pairs': cross_count,
        'near_same_item_pairs': same_item_near,
    })
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')

    # Merge into audit/summary.json without modifying trashnet/realwaste entries
    summary_path = root / 'audit' / 'summary.json'
    report = json.loads(summary_path.read_text(encoding='utf-8-sig')) if summary_path.exists() else {}
    report['mmorwad'] = summary
    summary_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    print(
        f"mmorwad audit complete: readable={len(rows):,} | exact_file={summary['exact_file_groups']} | "
        f"exact_pixel={summary['exact_pixel_groups']} | near_phash={near_count:,} "
        f"(same_item={same_item_near:,}, cross_label={cross_count:,})",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--threshold', type=int, default=6)
    args = ap.parse_args()
    audit_mmorwad(args.root.resolve(), args.threshold)


if __name__ == '__main__':
    main()
