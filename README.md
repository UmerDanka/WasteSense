# WasteSense

A leakage-conscious, reproducible evaluation of pretrained vision backbones for waste image classification across three openly licensed datasets: **TrashNet**, **RealWaste** and **MMoRWaD**.

[![Release](https://img.shields.io/github/v/release/UmerDanka/WasteSense)](https://github.com/UmerDanka/WasteSense/releases/latest)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](requirements.txt)

## Datasets & Image-Level Integrity Audit (10,576 audited images)

| Dataset | Licence | Raw / Audited | Classes | Primary Grouping Basis | Random $\rightarrow$ Group Test Leakage |
|---|---|---:|---:|---|---:|
| **TrashNet** | MIT | 2,527 / 2,524 | 6 | `SSCD >= 0.60 & DINOv2 >= 0.84` + manual union | 7.37% $\rightarrow$ **0.00%** |
| **RealWaste** | CC BY 4.0 | 4,752 / 4,752 | 9 | `SSCD >= 0.60 & DINOv2 >= 0.84` + manual union | 11.43% $\rightarrow$ **0.00%** |
| **MMoRWaD** | CC BY 4.0 | 3,300 / 3,300 | 5 (from 18 EU codes) | Ground-truth 721 physical Item IDs | 89.91% $\rightarrow$ **0.00%** |

- **Exact hashes & cross-dataset check:** 3 TrashNet exact-duplicate label conflicts resolved (`audit/exact_conflict_decisions.csv`); 0 exact duplicates in RealWaste or MMoRWaD; 0 cross-dataset overlaps across all 35.9M cross-dataset pairs (14/14 pHash pairs manually verified different; max cross-dataset SSCD = `0.468`).
- **Partitions (`splits/`):** cyclic 5-fold stratified group cross-validation (**60% train / 20% val / 20% test**, seed `42`) ensuring every audited image is tested once and validated once with zero group/item overlap. Matched random 5-fold splits and `SSCD >= 0.70` sensitivity splits are archived alongside.
- **Raw images are not redistributed**; download them from the original sources under their licences.

## Controlled Benchmark

Ten configurations from six pretrained families (`timm`), all trained under one pre-fixed protocol on identical splits:

| Model | `timm` identifier | Input(s) |
|---|---|---:|
| MobileNetV4-Conv-M | `mobilenetv4_conv_medium.e500_r256_in1k` | 256 |
| ConvNeXt V2-Base | `convnextv2_base.fcmae_ft_in22k_in1k` | 224, 384 |
| ViT-B/16 | `vit_base_patch16_224.augreg2_in21k_ft_in1k` | 224 |
| DINOv3-Base | `vit_base_patch16_dinov3.lvd1689m` | 256 |
| SigLIP 2-Base | `vit_base_patch16_siglip_{256,384,512}.v2_webli` | 256, 384, 512 |
| EVA-02 Base | `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | 224, 448 |

- **Protocol (`full_ft`):** 20 epochs immediate full fine-tuning, 2-epoch linear warm-up + cosine decay to 1%, AdamW (`wd=0.01`, `grad_clip=1.0`), effective batch 32, BF16 AMP, unsmoothed cross-entropy for train/val/test.
- **Checkpoint selection:** highest validation macro-F1 (tie-break: lowest val loss, then earliest global epoch) — identical rule for every model.
- **Reported values:** mean ± sample SD across the 5 partitions (seed fixed at 42). Leakage sensitivity (group vs. random splits) and training-seed variability (seeds 42/43/44 on a fixed fold) are reported separately in `results/summary/`.
- **Supplemental experiments:** input-resolution pairs, cross-dataset transfer over shared canonical classes (36 directed model-pair evaluations), two-annotator error review (Cohen's κ = 0.19), calibration/risk–coverage, and per-stage RTX 3060 latency/VRAM profiling.

## Repository Layout

```
audit/     SHA-256/pHash/SSCD/DINOv2 manifests, grouping validation and label decisions
splits/    Group-aware, random and sensitivity split manifests (CSV + summary)
scripts/   audit/ splits/ train/ eval/ paper/ cloud/ pipeline code
results/   per-fold metrics, predictions, checkpoints (local), and summary/ aggregates
docs/      annotation guide and supporting documentation
Paper/     local manuscript sources (gitignored)
```

- `results/summary/` holds the paper-ready aggregates: `benchmark_summary.csv`, `per_class_summary.csv`, `paired_deltas.csv`, `seed_variance_summary.csv`, `top_confusions.csv`, `calibration_and_risk_coverage.json`, `annotator_agreement.json`, plus `annotations/` and the 60-error review sample.
- `results/profiles/local_rtx3060_profile.json` contains the per-stage latency/VRAM profile of all 10 configurations.
- `scripts/paper/build_assets.py` regenerates every LaTeX table and figure in the manuscript.

## Quickstart

```powershell
# 1. Environment (Windows shown; CUDA 12.6 PyTorch installed separately)
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -r requirements.txt

# 2. Train one model on one dataset (5 group-aware folds)
.venv\Scripts\python.exe scripts/train/run_suite.py --dataset trashnet --models eva02_base_448 --folds 0 1 2 3 4 --cache-images-ram

# 3. Aggregate all runs into results/summary/
.venv\Scripts\python.exe scripts/eval/aggregate_results.py

# 4. Rebuild publication tables and figures
.venv\Scripts\python.exe scripts/paper/build_assets.py --tables --figures
```

Cloud runs are supported through the Colab CLI wrapper (`scripts/cloud/run_colab_l4_job.py`, `notebooks/colab_runner.ipynb`).

## Reproducibility & Citation

All split manifests, configs, per-image predictions, audit outputs and the table/figure generator are archived in release **[v1.0.1](https://github.com/UmerDanka/WasteSense/releases/tag/v1.0.1)**. Code is MIT-licensed (see [LICENSE](LICENSE)); if you use it, please cite the repository as described in [CITATION.cff](CITATION.cff). Dataset images remain under their original licences.
