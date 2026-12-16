# WasteSense

**Leakage-conscious, deployment-aware vision benchmarking for automated waste sorting.**

[![Paper Status](https://img.shields.io/badge/paper-under%20review-orange.svg)](#publication--citation)
[![License: CC BY 4.0](https://img.shields.io/badge/license-CC%20BY%204.0%20(must%20cite)-blue.svg)](LICENSE)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.6-ee4c2c.svg)](https://pytorch.org/)

<p align="center">
  <img src="assets/pipeline.png" alt="WasteSense 5-Stage Reproducible Pipeline" width="100%">
</p>

## Why WasteSense?

Optical sorters and reverse-vending systems need reliable material separation, not inflated accuracy from leaked near-duplicate views. **WasteSense** combines rigorous data integrity auditing with real hardware profiling to evaluate pretrained vision backbones across studio, landfill, and reverse-vending-machine (RVM) imagery.

- **Lower sorting contamination:** Focuses on hard minority and composite classes alongside confidence-based deferral (`AURC`) to protect recyclable stream purity.
- **Realistic hardware sizing:** Profiles CPU preprocessing, host-to-device transfer, GPU forward latency, batch throughput, and peak VRAM for deployment planning.
- **Zero-leakage evaluation:** Replaces random splits with dual-embedding (`SSCD + DINOv2`) visual grouping and physical object-ID isolation across 5-fold cross-validation.
- **Unified reproducibility:** Standardized training, zero-shot cross-dataset evaluation, and Colab L4 / local CUDA workflows across 10 CNN and ViT configurations (`timm`).

## Quickstart

```powershell
# 1. Install environment (CUDA 12.6)
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r requirements.txt
```

Download the original datasets into root folders (`trashnet/`, `RealWaste/`, `MMoRWaD/` — raw images are not redistributed):
- **TrashNet** ([MIT](https://github.com/garythung/trashnet)) · **RealWaste** ([CC BY 4.0](https://archive.ics.uci.edu/dataset/908/realwaste)) · **MMoRWaD** ([CC BY 4.0 · Zenodo](https://doi.org/10.5281/zenodo.18364275))

```powershell
# 2. Reproduce training, cross-dataset evaluation, and latency profiling
.venv\Scripts\python.exe scripts/train/run_suite.py --dataset trashnet --models dinov3_base siglip2_base_384 --folds 0 1 2 3 4
.venv\Scripts\python.exe scripts/eval/aggregate_results.py
.venv\Scripts\python.exe scripts/eval/run_cross_dataset_suite.py
.venv\Scripts\python.exe scripts/train/profile_models.py --from-checkpoints
```

Cloud GPU runs: [`scripts/cloud/run_colab_l4_job.py`](scripts/cloud/run_colab_l4_job.py) · [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb).

## Repository Layout

```text
assets/     Workflow diagram
audit/      SHA-256 / pixel / pHash manifests & grouping sweeps
splits/     Frozen 5-fold group-disjoint, random, and item-ID manifests
scripts/    audit · splits · train · eval · cloud · paper assets
docs/       Error-review annotation guide
```

> **Note:** Full benchmark tables, trained evaluation results, and manuscript links are withheld while the paper is **under review** and will be released here upon acceptance.

## Publication & Citation

The WasteSense manuscript is **currently under review**; full results and citation details will be linked upon acceptance.

Licensed under **[CC BY 4.0](LICENSE)** — **citation is required** when reusing this code, audit pipeline, or split manifests:

```bibtex
@misc{danka2026wastesense,
  author       = {Danka, Muhammad Umer},
  title        = {WasteSense: Leakage-Conscious Benchmarking of Pretrained Vision Backbones for Waste Image Classification},
  year         = {2026},
  howpublished = {\url{https://github.com/UmerDanka/WasteSense}},
  note         = {Paper under review}
}
```
