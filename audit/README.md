# WasteSense Dataset Audit

Evaluated datasets: **TrashNet** (2,527 raw / 2,524 audited images, 6 classes), **RealWaste** (4,752 images, 9 classes), and **MMoRWaD** (3,300 images, 5 canonical classes).

## Preserved Artifacts
- `trashnet/`, `realwaste/`, & `mmorwad/`: Complete SHA-256 file hash, SHA-256 pixel hash, and pHash (distance <= 6) audit manifests across all 10,579 raw images.
- `manual_review.csv`: 110 manually reviewed within-dataset relationships (36 TrashNet, 74 RealWaste).
- `cross_dataset/manual_review.csv`: 14 manually reviewed TrashNet–RealWaste relationships (all `different`; cross-dataset hashing found 0 exact or pHash pairs involving MMoRWaD).
- `exact_conflict_decisions.csv`: Three resolved TrashNet exact-duplicate label conflicts (source image files remain untouched).
- `embeddings/`: Precomputed SSCD (`*_sscd.npz`) and DINOv2-Small (`*_dinov2.npz`) embeddings plus `metadata.json` with exact model checksums and preprocessing metadata.

## Policy
- Do not modify physical source dataset images or folder labels.
- Run all scripts from the repository root.
