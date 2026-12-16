# WasteSense

**Leakage-conscious, latency-aware benchmarking of pretrained vision backbones for waste classification.**

[![Paper Status](https://img.shields.io/badge/paper-under%20review-orange.svg)](#publication--citation)
[![License: CC BY 4.0](https://img.shields.io/badge/license-CC%20BY%204.0%20(must%20cite)-blue.svg)](LICENSE)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.6-ee4c2c.svg)](https://pytorch.org/)

<p align="center">
  <img src="assets/pipeline.png" alt="WasteSense 5-Stage Pipeline" width="100%">
</p>

## Why WasteSense?

Random image splits leak near-identical views across train and test sets (`7.37%` in TrashNet, `11.43%` in RealWaste, `89.91%` in MMoRWaD). WasteSense eliminates cross-fold leakage (`0.00%`) and evaluates **10 pretrained CNN & ViT backbones** on identical 5-fold group splits, cross-dataset transfer, and RTX 3060 BF16 inference speed.

## Results at a Glance

| Dataset | Framing | Audited | Leak Removed | 5-Fold Macro-F1 Leader | Acc / Macro-F1 | RTX 3060 Median |
|---|---|---:|---:|---|---:|---:|
| **TrashNet** | Studio tabletop | `2,524` · 6 cls | `7.37% → 0%` | **DINOv3-Base@256** | `96.12% / 95.12%` | `41.4 ms` |
| **RealWaste** | Landfill clutter | `4,752` · 9 cls | `11.43% → 0%` | **SigLIP 2-Base@384** | `95.85% / 95.95%` | `36.5 ms` |
| **MMoRWaD** | RVM chamber | `3,300` · 5 cls | `89.91% → 0%` | **SigLIP 2-Base@512** | `93.18% / 88.67%` | `41.9 ms` |

<p align="center">
  <img src="assets/pareto_frontier.png" alt="Accuracy vs RTX 3060 Latency Pareto Frontier" width="96%"><br>
  <sub><b>Accuracy–latency frontier:</b> 5-fold Macro-F1 vs. median RTX 3060 BF16 single-image latency.</sub>
</p>

<p align="center">
  <img src="assets/cross_dataset.png" alt="Bidirectional Zero-Shot Cross-Dataset Transfer Heatmap" width="90%"><br>
  <sub><b>Cross-domain transfer:</b> Zero-shot Fold-0 masked Macro-F1 (%) across shared classes without target tuning.</sub>
</p>

- **Resolution matters inside enclosures:** High token resolution yields **+8.37 to +9.03 pp** Macro-F1 in MMoRWaD's chamber (`SigLIP 2: 256→512 px`, `EVA-02: 224→448 px`).
- **Transfer is asymmetric:** `EVA-02@448` transfers up to **86.02%** between close-up datasets, while close-up models drop to **6.64–52.47%** inside RVM chambers.
- **CPU prep sets the speed floor:** End-to-end latency spans **32.9–47.6 ms**, bounded primarily by host preprocessing (`20.8–24.1 ms`).

## Quickstart

```powershell
# 1. Install environment (CUDA 12.6)
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r requirements.txt
```

Download datasets into root folders (`trashnet/`, `RealWaste/`, `MMoRWaD/` — raw images are not redistributed):
- **TrashNet** ([MIT](https://github.com/garythung/trashnet)) · **RealWaste** ([CC BY 4.0](https://archive.ics.uci.edu/dataset/908/realwaste)) · **MMoRWaD** ([CC BY 4.0 · Zenodo](https://doi.org/10.5281/zenodo.18364275))

```powershell
# 2. Train, evaluate cross-dataset transfer, and profile latency
.venv\Scripts\python.exe scripts/train/run_suite.py --dataset trashnet --models dinov3_base siglip2_base_384 --folds 0 1 2 3 4
.venv\Scripts\python.exe scripts/eval/aggregate_results.py
.venv\Scripts\python.exe scripts/eval/run_cross_dataset_suite.py
.venv\Scripts\python.exe scripts/train/profile_models.py --from-checkpoints
```

Cloud GPU runner: [`scripts/cloud/run_colab_l4_job.py`](scripts/cloud/run_colab_l4_job.py) · [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb).

## Repository Layout

```text
assets/     README diagrams (pipeline, Pareto frontier, cross-dataset heatmap)
audit/      SHA-256 / pixel / pHash manifests & grouping sweeps
splits/     Frozen 5-fold group-disjoint, random, and item-ID manifests
scripts/    audit · splits · train · eval · cloud · figures
results/    summary CSV/JSONs, per-fold runs, and RTX 3060 BF16 profiles
docs/       Error-review annotation guide
```

Ready-to-use benchmark tables live in [`results/summary/`](results/summary/) and [`results/profiles/local_rtx3060_profile.json`](results/profiles/local_rtx3060_profile.json).

## Publication & Citation

> **Status:** The WasteSense research paper is **currently under review** and will be linked here once released.

Licensed under **[CC BY 4.0](LICENSE)** — **attribution/citation is required** if you use this code, split manifests, or results:

```bibtex
@misc{danka2026wastesense,
  author       = {Danka, Muhammad Umer},
  title        = {WasteSense: Leakage-Conscious Benchmarking of Pretrained Vision Backbones for Waste Image Classification},
  year         = {2026},
  howpublished = {\url{https://github.com/UmerDanka/WasteSense}},
  note         = {Paper under review}
}
```
