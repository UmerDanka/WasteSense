# WasteSense Agent Instructions

This repository implements the revised **WasteSense** research study: a leakage-conscious, reproducible evaluation of pretrained vision backbones for waste image classification.

## Environment & Hardware
- **Workspace root:** `C:\Users\Umer\repository\waste`
- **Python venv:** `.venv\Scripts\python.exe` (PyTorch `2.6.0+cu126`, CUDA available on NVIDIA GeForce RTX 3060 Laptop GPU)
- **GitHub remote:** `https://github.com/WhoCares258/WasteSense` (`main` branch, **public repository**)
- Always run scripts from the repository root.

## Non-Negotiable Data & Repo Rules
1. **Never modify source images or folder labels** inside `trashnet/`, `RealWaste/`, or `MMoRWaD/`.
2. **Never recompute completed TrashNet or RealWaste audit work:**
   - Hash/pHash manifests: `audit/trashnet/*`, `audit/realwaste/*`, `audit/mmorwad/*`
   - Embeddings (bit-for-bit verified, same SSCD & DINOv2-Small weights): `audit/embeddings/{trashnet,realwaste,mmorwad}_{sscd,dinov2}.npz` + `audit/embeddings/metadata.json`
   - Preserved original 124 manual review pairs: `audit/manual_review.csv` (110) + `audit/cross_dataset/manual_review.csv` (14)
   - Preserved 3 corrected TrashNet labels: `audit/exact_conflict_decisions.csv`
3. **Excluded datasets & rushed decisions stay archived outside this repo** (`C:\Users\Umer\repository\waste_archive_20261205`). Do not reintroduce Household Garbage, HGI-30, or the disregarded rushed supplementary manual decisions.
4. **Public repo hygiene:** Keep `/trashnet/`, `/RealWaste/`, `/MMoRWaD/`, `/Paper/`, `.venv/`, `audit/embeddings/*.npz`, and `audit/mmorwad/near_duplicate_candidates.csv` gitignored. Continuously commit clean code, audit CSV/JSON summaries, split manifests, and experiment logs to `main`.
5. **Manuscript tracking:** Continuously update the local LaTeX paper (`Paper/WasteSense.tex`) and check off items in `Paper/SUPERVISOR_CHECKLIST.md` as milestones complete.

## Final Dataset Scope (10,579 images)
| Dataset | Images | Classes | Licence | Notes |
|---|---:|---:|---|---|
| TrashNet | 2,527 | 6 | MIT | 3 exact-duplicate label conflicts resolved in `exact_conflict_decisions.csv` |
| RealWaste | 4,752 | 9 | CC BY 4.0 | 0 exact duplicates |
| MMoRWaD | 3,300 | 5 macro (from 18 EU codes) | CC BY 4.0 | 721 physical items; static RVM background causes pHash false positives (0.92% precision) — ideal for validating SSCD/DINOv2 grouping |

## Current Progress & Next Milestones
- [x] Repository cleanup & GitHub setup (`7068cf9`)
- [x] Supervisor review comments catalogued in `Paper/SUPERVISOR_CHECKLIST.md`
- [x] MMoRWaD metadata verification, 5-class mapping, SHA-256/pixel/pHash audit, SSCD & DINOv2 embeddings, and 3-dataset cross-dataset hash check (`076baf8`)
- [ ] **Next:** Fetch official MMoRWaD train/val/test split CSVs (Zenodo `10.5281/zenodo.18364275`) if available
- [ ] **Next:** Automated connected-component similarity grouping across TrashNet, RealWaste, and MMoRWaD + validation against MMoRWaD's 721 item IDs (pairwise precision/recall, group-size distribution, class balance, cross-partition overlap)
- [ ] Targeted label-conflict / large-group investigation (no exhaustive manual pairwise review)
- [ ] Final fixed-seed partitions: stratified random vs. similarity-aware stratified (+ official MMoRWaD object-disjoint splits)
- [ ] Controlled multi-model benchmarking (MobileNetV4, ConvNeXt V2-Base, ViT-B/16, DINOv3-Base, SigLIP2-Base, EVA-02 Base) on identical splits, saving per-image predictions, checkpoint metadata, and per-stage latency/VRAM profiles
- [ ] Supplementary experiments: random vs. group-aware splitting, cross-dataset generalization, frozen-head vs. immediate full fine-tuning vs. two-stage training (matched budget), seed & resolution sensitivity
- [ ] Publication figures/tables + `Paper/WasteSense.tex` revision & versioned GitHub release
