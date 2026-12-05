# WasteSense

A leakage-conscious, reproducible evaluation of modern pretrained vision backbones for waste image classification across three openly licensed datasets (**TrashNet**, **RealWaste**, and **MMoRWaD**).

## Datasets & Image-Level Integrity Audit (10,576 Audited Images)

| Dataset | Licence | Raw / Audited | Classes | Primary Grouping Basis | Random $\rightarrow$ Group Test Leakage |
|---|---|---:|---:|---|---:|
| **TrashNet** | MIT | 2,527 / 2,524 | 6 | `SSCD >= 0.60 & DINOv2 >= 0.84` + manual union | 7.37% $\rightarrow$ **0.00%** |
| **RealWaste** | CC BY 4.0 | 4,752 / 4,752 | 9 | `SSCD >= 0.60 & DINOv2 >= 0.84` + manual union | 11.43% $\rightarrow$ **0.00%** |
| **MMoRWaD** | CC BY 4.0 | 3,300 / 3,300 | 5 (from 18 EU codes) | Ground-truth 721 physical Item IDs | 89.91% $\rightarrow$ **0.00%** |

- **Exact hashes & cross-dataset check:** 3 TrashNet exact-duplicate label conflicts resolved (`audit/exact_conflict_decisions.csv`); 0 exact duplicates in RealWaste or MMoRWaD; 0 cross-dataset overlaps across all 35.9M cross-dataset pairs (14/14 pHash pairs manually verified different; max cross-dataset SSCD = `0.468`).
- **Partitions (`splits/`):** Cyclic 5-fold stratified group cross-validation (**60% train / 20% val / 20% test**, seed `42`) ensuring every audited image is tested once and validated once with zero group/item overlap. Matched random 5-fold splits and `SSCD >= 0.70` sensitivity splits are also archived under `splits/`.

## Controlled 6-Model Benchmark & Training Protocol

All six pretrained backbones (`timm==1.0.31`) are trained under a unified, pre-fixed protocol (locked before evaluating any of the 5 folds):

| Key | Model | `timm` Identifier | Input | Family | Backbone / Head LR |
|---|---|---|---:|---|---:|
| `mobilenetv4` | MobileNetV4-Conv-M | `mobilenetv4_conv_medium.e500_r256_in1k` | 256 | CNN | `1e-4` / `1e-3` |
| `convnextv2_base` | ConvNeXt V2-Base | `convnextv2_base.fcmae_ft_in22k_in1k_384` | 384 | CNN | `1e-4` / `1e-3` |
| `vit_b16` | ViT-B/16 | `vit_base_patch16_224.augreg2_in21k_ft_in1k` | 224 | ViT | `3e-5` / `3e-4` |
| `dinov3_base` | DINOv3-Base | `vit_base_patch16_dinov3.lvd1689m` | 224 | ViT | `3e-5` / `3e-4` |
| `siglip2_base` | SigLIP 2-Base | `vit_base_patch16_siglip_384.v2_webli` | 384 | ViT | `3e-5` / `3e-4` |
| `eva02_base` | EVA-02 Base | `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | 448 | ViT | `3e-5` / `3e-4` |

- **Primary schedule (`full_ft`):** 20 epochs immediate full fine-tuning, 2-epoch (10%) linear LR warmup + 18-epoch cosine decay to 1%, AdamW (`wd=0.01`, `grad_clip=1.0`), effective batch size `32`, BF16 AMP, unsmoothed Cross-Entropy across train/val/test.
- **Checkpoint selection:** Highest validation macro-F1 (tie-break: lowest val loss, then earliest global epoch).
- **Ablations supported:** Matched-budget schedule ablation (`frozen_head`, `full_ft`, `two_stage`), random vs. group-aware splits, input resolution (`224` vs. `448`), multi-seed variance (`--seeds 42 43 44`), and cross-dataset generalization.

## Repository Layout

- `scripts/audit/` — SHA-256, pHash, SSCD/DINOv2 embedding extraction, similarity grouping, and MMoRWaD 721-item validation.
- `scripts/splits/` — Cyclic 60/20/20 5-fold split generator with hard zero-leakage assertions.
- `scripts/train/` — `model_registry.py`, `run_experiment.py`, `run_suite.py` (shared RAM tensor cache + pre-cached val/test tensors + checkpoint saving), and `profile_models.py` (per-stage local RTX 3060 latency/VRAM profiler).
- `scripts/eval/` — `aggregate_results.py` (5-fold mean ± SD, ECE, risk–coverage, ranked confusions) and `error_review_app.py` (2-annotator HTML error review + Cohen's κ).
- `scripts/paper/` — `build_assets.py` (auto-generates LaTeX tables & figures) and `compile_paper.ps1`.
- `results/profiles/local_rtx3060_profile.json` — Standardized local RTX 3060 per-stage latency & peak VRAM profile for all 6 models.

## Running Training (Colab CLI L4 or Local GPU)

```powershell
# Local GPU (shared RAM cache, saves metrics.json + test_predictions.csv + best_model.pt)
.venv\Scripts\python.exe -u scripts/train/run_suite.py --dataset trashnet --models mobilenetv4 --folds 0 1 2 3 4 --cache-images-ram

# Google Colab CLI (provision L4, run, download results/checkpoints locally, auto-stop)
.venv\Scripts\colab.exe new -s wastesense-l4 --gpu L4
.venv\Scripts\colab.exe usage
```
