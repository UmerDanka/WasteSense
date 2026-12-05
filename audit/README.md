# WasteSense Dataset Audit

Active datasets: **TrashNet** (2,527 images, 6 classes), **RealWaste** (4,752 images, 9 classes), and **MMoRWaD** (3,300 images, 5 proposed classes).
Household Garbage and HGI-30 are excluded and archived outside the active repository.

## Preserved Valid Artifacts
- `trashnet/`, `realwaste/`, & `mmorwad/`: Complete SHA-256 file hash, SHA-256 pixel hash, and pHash (distance <= 6) audit manifests across all 10,579 active images.
- `manual_review.csv`: Original 110 carefully reviewed within-dataset relationships (36 TrashNet, 74 RealWaste).
- `cross_dataset/manual_review.csv`: Original 14 carefully reviewed TrashNet–RealWaste relationships (all `different`). Cross-dataset screening found 0 exact or pHash pairs involving MMoRWaD. Together with `manual_review.csv`, these preserve the 124 original reviewed pairs.
- `exact_conflict_decisions.csv`: Three resolved TrashNet exact-duplicate label conflicts (three corrected effective labels; source files untouched).
- `embeddings/`: Precomputed SSCD (`*_sscd.npz`) and DINOv2-Small (`*_dinov2.npz`) embeddings for TrashNet (2,524 unique-pixel reps), RealWaste (4,752), and MMoRWaD (3,300), plus `metadata.json` with verified identical model checksums and preprocessing metadata.

## Policy
- Do not modify physical source dataset images or folder labels.
- Run all scripts from the repository root.
- Rushed supplementary manual decisions and HGI-30 reports are archived outside this repository and excluded from active grouping.
