# WasteSense

**Leakage-conscious, latency-aware benchmarking of pretrained vision backbones for waste image classification.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.6-ee4c2c.svg)](https://pytorch.org/)

Standard waste-classification benchmarks frequently split multi-view or near-duplicate images randomly across train and test sets, masking severe generalization and minority-class failures behind inflated headline accuracy. **WasteSense** audits 10,579 raw images across three distinct acquisition settings—studio photography (**TrashNet**), landfill clutter (**RealWaste**), and reverse-vending-machine enclosures (**MMoRWaD**)—eliminates cross-fold object/duplicate leakage to **0.00%**, and benchmarks **10 pretrained model configurations across 6 architectural families** under identical 5-fold group cross-validation, zero-shot cross-dataset transfer, calibration/selective risk, and measured RTX 3060 BF16 inference latency.

## Benchmark Highlights

| Dataset | Setting | Audited Data | Random-Split Exposure Eliminated | 5-Fold Macro-F1 Leader | Accuracy (%) | Macro-F1 (%) | RTX 3060 Median Latency |
|---|---|---:|---:|---|---:|---:|---:|
| **TrashNet** | Studio tabletop | 2,524 images · 6 classes | `7.37% → 0.00%` | **DINOv3-Base (256 px)** | `96.12 ± 0.62` | `95.12 ± 0.67` | `41.4 ms` |
| **RealWaste** | Landfill clutter | 4,752 images · 9 classes | `11.43% → 0.00%` | **SigLIP 2-Base (384 px)** | `95.85 ± 0.51` | `95.95 ± 0.58` | `36.5 ms` |
| **MMoRWaD** | Reverse vending machine | 3,300 images · 5 classes | `89.91% → 0.00%` | **SigLIP 2-Base (512 px)** | `93.18 ± 1.62` | `88.67 ± 3.20` | `41.9 ms` |

### Key Findings
- **Framing dictates architecture and resolution:** Near-tie performance on close-up datasets gives way inside MMoRWaD's chamber, where upgrading native token resolution drives **+8.37 pp** (`SigLIP 2: 256 → 512 px`) and **+9.03 pp** (`EVA-02: 224 → 448 px`) Macro-F1 gains.
- **Cross-domain transfer is asymmetric:** Zero-shot transfer between close-up domains remains viable (`EVA-02@448` reaches **86.02%** masked Macro-F1 on RealWaste → TrashNet), whereas close-up models degrade sharply when dropped unseen into reverse-vending-machine enclosures (`6.64–52.47%`).
- **Host preprocessing bounds real-time latency:** Across all 10 saved `Fold-0` checkpoints timed on an RTX 3060 Laptop GPU (BF16), single-image end-to-end medians span **32.9–47.6 ms**, because CPU image preparation (`20.8–24.1 ms`) rivals or exceeds GPU forward time (`11.9–23.2 ms`).

## Backbones Evaluated

All models use `timm` pretrained weights trained under a deterministic **20-epoch full fine-tuning** schedule (2-epoch linear warmup + 18-epoch cosine decay, AdamW, `seed=42`, unsmoothed cross-entropy):

- **CNNs:** `MobileNetV4-Conv-M` (256 px), `ConvNeXt V2-Base` (224 & 384 px)
- **Supervised ViT:** `ViT-B/16` AugReg2 (224 px)
- **Self-Supervised ViT:** `DINOv3-Base` (256 px)
- **Vision–Language ViT:** `SigLIP 2-Base` (256, 384 & 512 px)
- **MIM-Distilled ViT:** `EVA-02 Base` (224 & 448 px)

## Quickstart

### 1. Environment
```powershell
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r requirements.txt
```

### 2. Datasets
Raw images are **not** redistributed in this repository. Download the datasets from their official maintainers and extract them at the repository root (`trashnet/`, `RealWaste/`, `MMoRWaD/`) preserving original class folders:
- **TrashNet:** MIT License ([thung/trashnet](https://github.com/garythung/trashnet))
- **RealWaste:** CC BY 4.0 ([Single et al., *Information* 2023](https://archive.ics.uci.edu/dataset/908/realwaste))
- **MMoRWaD:** CC BY 4.0 (Zenodo [`10.5281/zenodo.18364275`](https://doi.org/10.5281/zenodo.18364275))

### 3. Run Experiments & Profiling
```powershell
# Train any backbone across the 5 frozen group-disjoint folds (RAM-cached)
.venv\Scripts\python.exe scripts/train/run_suite.py --dataset trashnet --models dinov3_base siglip2_base_384 --folds 0 1 2 3 4

# Aggregate benchmark metrics, per-class stats, paired deltas, and calibration/AURC
.venv\Scripts\python.exe scripts/eval/aggregate_results.py

# Run zero-shot cross-dataset transfer suite across saved Fold-0 checkpoints
.venv\Scripts\python.exe scripts/eval/run_cross_dataset_suite.py

# Benchmark saved checkpoints (RTX 3060 / CUDA BF16 single-image breakdown & batch-32 throughput)
.venv\Scripts\python.exe scripts/train/profile_models.py --from-checkpoints

# Regenerate all result tables and charts
.venv\Scripts\python.exe scripts/paper/build_assets.py --tables --figures
```

For Google Colab L4 execution, see [`scripts/cloud/run_colab_l4_job.py`](scripts/cloud/run_colab_l4_job.py) and [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb).

## Repository Layout

```text
WasteSense/
├── audit/          # SHA-256 / pixel-hash / pHash manifests & similarity-grouping sweeps
├── splits/         # Frozen 5-fold group-disjoint, random, and MMoRWaD item-ID manifests
├── scripts/
│   ├── audit/      # Deduplication, SSCD/DINOv2 embedding extraction, connected-component grouping
│   ├── splits/     # Stratified group-disjoint and random split generators
│   ├── train/      # Model registry, RAM-cached trainer, suite runner, and latency/VRAM profiler
│   ├── eval/       # Result aggregation, cross-dataset evaluation, and 2-annotator error review tool
│   ├── cloud/      # Google Colab L4 execution helper
│   └── paper/      # Matplotlib & LaTeX table/figure generator
├── results/
│   ├── summary/    # Aggregated CSV/JSON tables, per-class stats, ECE/AURC, confusions, error audit
│   ├── profiles/   # RTX 3060 BF16 per-stage latency & peak VRAM JSON (`local_rtx3060_profile.json`)
│   └── ...         # Per-fold `metrics.json` & `test_predictions.csv` across all 181 training runs
├── docs/           # Error-review annotation guide
└── notebooks/      # Colab GPU runner notebook
```

Ready-to-analyze outputs are checked directly into [`results/summary/`](results/summary/) and [`results/profiles/local_rtx3060_profile.json`](results/profiles/local_rtx3060_profile.json).

## License & Citation

Source code and audit/benchmark metadata are released under the **[MIT License](LICENSE)**; source datasets remain under their respective original licenses. If you use this benchmark or split manifests in your work, please cite using [`CITATION.cff`](CITATION.cff).
