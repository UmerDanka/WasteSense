# WasteSense

**Leakage-Conscious Evaluation of Pretrained Vision Models for Waste Classification**

WasteSense evaluates modern pretrained vision backbones for waste classification under a reproducible, leakage-conscious dataset auditing and partitioning protocol.

## Datasets

| Dataset | Images | Classes | Licence | Notes |
|---|---:|---:|---|---|
| **TrashNet** | 2,527 | 6 | MIT | Audited (exact/pixel hashes, pHash, SSCD, DINOv2); 3 exact-duplicate label conflicts resolved |
| **RealWaste** | 4,752 | 9 | CC BY 4.0 | Audited (exact/pixel hashes, pHash, SSCD, DINOv2) |
| **MMoRWaD** | 3,300 | 5 (proposed) | CC BY 4.0 | Includes physical item identifiers and official object-disjoint partitions |
| **Total** | **10,579** | — | — | Household Garbage and HGI-30 excluded due to provenance/documentation issues |

## Methodology Overview

1. **Dataset Integrity Audit**: SHA-256 file hashing, SHA-256 decoded pixel hashing, perceptual hashing (pHash distance ≤ 6), SSCD (similarity ≥ 0.63), and DINOv2-Small (similarity ≥ 0.89).
2. **Automated Similarity Grouping & Validation**: Connected-component similarity graphs preserving the original 124 manually verified pairs and 3 corrected TrashNet labels, validated quantitatively against MMoRWaD physical item identifiers.
3. **Evaluation Protocols**: Fixed-seed comparison of stratified random splitting vs. similarity-aware stratified splitting (plus official object-disjoint partitions on MMoRWaD), with augmentation applied strictly to training splits.
4. **Model Benchmarking**: MobileNetV4, ConvNeXt V2-Base, ViT-B/16, DINOv3-Base, SigLIP2-Base, and EVA-02 Base (WasteSense), plus cross-dataset generalization, fine-tuning regimes, seed/resolution sensitivity, and efficiency/latency profiling.

## Repository Structure

```text
WasteSense/
├── audit/
│   ├── trashnet/                # Hash & pHash audit manifests
│   ├── realwaste/               # Hash & pHash audit manifests
│   ├── cross_dataset/           # Cross-dataset screening & 14 verified pairs
│   ├── embeddings/              # Metadata for precomputed SSCD & DINOv2 embeddings (.npz gitignored)
│   ├── manual_review.csv        # 110 preserved within-dataset manual review decisions
│   ├── exact_conflict_decisions.csv  # 3 resolved TrashNet exact-duplicate label conflicts
│   ├── final_review_summary.json
│   ├── summary.json
│   └── README.md
├── scripts/
│   └── audit/
│       ├── audit_datasets.py        # Read-only SHA-256 / pixel / pHash dataset auditing
│       └── audit_cross_dataset.py   # Cross-dataset hash screening
├── .gitignore
└── README.md
```

> Raw datasets (`trashnet/`, `RealWaste/`, `MMoRWaD/`), `.venv/`, large `.npz` embedding matrices, and the `Paper/` directory are kept locally via `.gitignore`.
