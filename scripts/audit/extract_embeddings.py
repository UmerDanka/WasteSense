"""Extract L2-normalized SSCD and DINOv2-Small embeddings for WasteSense datasets.

Matches the exact model weights, preprocessing, precision, and pixel-representative
deduplication used for existing TrashNet and RealWaste embeddings recorded in
audit/embeddings/metadata.json.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn.functional import normalize
from torchvision import transforms as T

SSCD_URL = 'https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt'
DINO_REPO = 'facebookresearch/dinov2:main'


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        v = v.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def load_unique_pixel_paths(root: Path, dataset: str) -> tuple[list[str], str]:
    manifest = root / 'audit' / dataset / 'images.csv'
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    seen_pixels = set()
    paths = []
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            px = row['pixel_sha256']
            if px in seen_pixels:
                continue
            seen_pixels.add(px)
            paths.append(row['path'])
    return paths, manifest_sha


def load_model(name: str):
    if name == 'sscd':
        weights = Path(torch.hub.get_dir()) / 'checkpoints' / SSCD_URL.rsplit('/', 1)[-1]
        weights.parent.mkdir(parents=True, exist_ok=True)
        if not weights.is_file():
            print('Downloading official SSCD checkpoint...', flush=True)
            tmp = weights.with_suffix('.download')
            torch.hub.download_url_to_file(SSCD_URL, str(tmp), progress=True)
            tmp.replace(weights)
        model = torch.jit.load(str(weights), map_location='cpu').eval()
        info = {
            'model': 'sscd',
            'weight_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
            'weight_hash_type': 'checkpoint_file',
            'resize': [320, 320],
            'interpolation': 'bilinear',
            'normalization': 'ImageNet mean/std',
            'precision': 'float32',
            'source': SSCD_URL,
        }
        resize = T.Resize((320, 320), interpolation=T.InterpolationMode.BILINEAR)
    elif name == 'dinov2':
        hub_dir = Path(torch.hub.get_dir()) / 'facebookresearch_dinov2_main'
        if hub_dir.is_dir():
            print(f'Loading cached DINOv2-Small from {hub_dir}...', flush=True)
            model = torch.hub.load(str(hub_dir), 'dinov2_vits14', source='local').eval()
        else:
            print('Loading official DINOv2-Small checkpoint...', flush=True)
            model = torch.hub.load(DINO_REPO, 'dinov2_vits14', trust_repo=True).eval()
        info = {
            'model': 'dinov2',
            'weight_sha256': state_hash(model),
            'weight_hash_type': 'state_dict',
            'resize': [224, 224],
            'interpolation': 'bicubic',
            'normalization': 'ImageNet mean/std',
            'precision': 'float32',
            'source': DINO_REPO,
        }
        resize = T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC)
    else:
        raise ValueError(f'Unknown model: {name}')

    transform = T.Compose([resize, T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    return model, transform, info


def extract_dataset(root: Path, dataset: str, model_name: str, batch_size: int = 32, force: bool = False) -> None:
    out_dir = root / 'audit' / 'embeddings'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{dataset}_{model_name}.npz'
    meta_path = out_dir / 'metadata.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8-sig')) if meta_path.exists() else {'models': {}, 'manifests': {}, 'counts': {}}

    if out_path.exists() and not force:
        print(f'{out_path.name} already exists; skipping (use --force to recompute).')
        return

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available. Run on GPU for consistent float32 extraction.')

    paths, manifest_sha = load_unique_pixel_paths(root, dataset)
    model, transform, info = load_model(model_name)

    # Verify exact weight checksum match against previously extracted embeddings
    prev = meta.get('models', {}).get(model_name)
    if prev and prev.get('weight_sha256') and prev['weight_sha256'] != info['weight_sha256']:
        raise RuntimeError(
            f"Weight SHA-256 mismatch for {model_name}: expected {prev['weight_sha256']}, got {info['weight_sha256']}"
        )

    model = model.to('cuda')
    feats = []
    bs = batch_size
    i = 0
    print(f'Extracting {model_name} embeddings for {dataset} ({len(paths):,} images, bs={bs})...', flush=True)
    with torch.inference_mode():
        while i < len(paths):
            batch_paths = paths[i:i + bs]
            imgs = []
            for rel in batch_paths:
                with Image.open(root / rel) as im:
                    rgb = ImageOps.exif_transpose(im).convert('RGB')
                    imgs.append(transform(rgb))
            x = torch.stack(imgs).to('cuda', non_blocking=True)
            try:
                y = model(x)
                y = normalize(y.float(), p=2, dim=1).cpu().numpy().astype(np.float32)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                print(f'  CUDA OOM, reducing batch size to {bs}', flush=True)
                continue
            feats.append(y)
            i += len(batch_paths)
            if i % 500 < bs or i == len(paths):
                print(f'  {model_name} {dataset}: {i:,}/{len(paths):,}', flush=True)

    embeddings = np.concatenate(feats, axis=0)
    assert embeddings.shape[0] == len(paths)
    assert np.isfinite(embeddings).all(), 'Non-finite values in embeddings!'

    tmp_path = out_path.with_suffix('.tmp.npz')
    np.savez(tmp_path, paths=np.array(paths), embeddings=embeddings)
    tmp_path.replace(out_path)

    info['batch_size_final'] = bs
    meta.setdefault('models', {})[model_name] = info
    meta.setdefault('manifests', {})[dataset] = manifest_sha
    meta.setdefault('counts', {})[f'{dataset}_{model_name}'] = int(len(paths))
    meta['torch'] = torch.__version__
    meta_path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {out_path.name}: {embeddings.shape} {embeddings.dtype}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--dataset', choices=['trashnet', 'realwaste', 'mmorwad'], required=True)
    ap.add_argument('--models', nargs='+', choices=['sscd', 'dinov2'], default=['sscd', 'dinov2'])
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    root = args.root.resolve()
    for m in args.models:
        extract_dataset(root, args.dataset, m, batch_size=args.batch_size, force=args.force)


if __name__ == '__main__':
    main()
