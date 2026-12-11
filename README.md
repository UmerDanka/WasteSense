# WasteSense

Leakage-conscious, reproducible evaluation of pretrained vision backbones for waste image classification on **TrashNet**, **RealWaste** and **MMoRWaD**.

[![Release](https://img.shields.io/github/v/release/UmerDanka/WasteSense)](https://github.com/UmerDanka/WasteSense/releases/latest)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](requirements.txt)

## At a glance

| | |
|---|---|
| **Data** | 10,576 audited images, 3 datasets, 3 licences |
| **Audit** | SHA-256 + pHash + SSCD/DINOv2 grouping, 0 cross-fold duplicates |
| **Models** | 10 configurations from 6 families (`timm`) |
| **Protocol** | 5-fold group CV (60/20/20), immediate full fine-tuning, seed 42 |
| **Extras** | Cross-dataset transfer, calibration, error review, RTX 3060 profiles |

Similarity-aware splits remove all near-duplicate/same-item leakage between train and test (7.4%, 11.4% and 89.9% of random-split test images were affected on TrashNet, RealWaste and MMoRWaD respectively). Every accuracy is paired with latency measured on the same implementation; nothing from the literature is mixed into the local benchmark.

## Quickstart

```powershell
# Environment (CUDA 12.6 PyTorch installed separately)
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r requirements.txt

# Train, aggregate, and rebuild the paper assets
.venv\Scripts\python.exe scripts/train/run_suite.py --dataset trashnet --models eva02_base_448 --folds 0 1 2 3 4 --cache-images-ram
.venv\Scripts\python.exe scripts/eval/aggregate_results.py
.venv\Scripts\python.exe scripts/paper/build_assets.py --tables --figures
```

Cloud GPU runs: `scripts/cloud/run_colab_l4_job.py` (see `notebooks/colab_runner.ipynb`).

## Repository layout

```
audit/     integrity-audit manifests, grouping validation, label decisions
splits/    group-aware, random and sensitivity split manifests
scripts/   audit · splits · train · eval · paper · cloud
results/   per-fold metrics/predictions + summary/ aggregates + profiles/
docs/      annotation guide and documentation
```

The paper-ready numbers live in `results/summary/`: `benchmark_summary.csv`, `per_class_summary.csv`, `paired_deltas.csv`, `seed_variance_summary.csv`, `top_confusions.csv`, `calibration_and_risk_coverage.json` and `annotator_agreement.json`. Latency/VRAM profiles for all 10 configurations are in `results/profiles/local_rtx3060_profile.json`.

Raw dataset images are **not** redistributed; download them from the original sources under their licences.

## Reproducibility & citation

All manifests, configs, per-image predictions, audit outputs and the table/figure generator are archived in release **[v1.0.1](https://github.com/UmerDanka/WasteSense/releases/tag/v1.0.1)**.

Code is [MIT licensed](LICENSE). If you use it, please cite the repository as described in [CITATION.cff](CITATION.cff). Dataset images remain under their original licences (TrashNet: MIT; RealWaste and MMoRWaD: CC BY 4.0).
