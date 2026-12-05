"""Unified, fast, RAM-cached training and evaluation pipeline for WasteSense.

Supports:
- All 6 canonical backbones in ``scripts/train/model_registry.py``
- Three matched-budget fine-tuning regimes: ``two_stage``, ``full_ft``, ``frozen_head``
- Automatic RAM image caching (``--cache-images-ram``) for zero-I/O epochs on Colab L4 / local GPU
- Full CUDA speedups: TF32, cuDNN benchmark, BF16/FP16 AMP, fused AdamW, non-blocking transfers
- Full reproducibility & traceability: saves ``metrics.json`` and per-image ``test_predictions.csv``
  (including full class probabilities for calibration, risk-coverage, and 2-annotator error review).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
import warnings

# Suppress harmless symlink / progress noise before importing HF/timm
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
import timm
from timm.data import resolve_model_data_config
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_registry import MODEL_REGISTRY, PRIMARY_SPLIT_REGIME


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_cuda_speed() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def load_and_prescale_image(path: Path, max_side: int) -> torch.Tensor:
    """Decode image to RGB uint8 CHW tensor and cap longest side for fast RAM caching."""
    with Image.open(path) as im:
        img = im.convert("RGB")
        if max_side > 0 and max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
        else:
            img.load()
        return v2.functional.pil_to_tensor(img)


class WasteDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        label_to_idx: dict[str, int],
        transform: v2.Compose,
        data_root: Path,
        ram_cache: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.paths = df["path"].astype(str).tolist()
        self.labels = [label_to_idx[lbl] for lbl in df["label"].astype(str).tolist()]
        self.sample_indices = df["sample_idx"].astype(int).tolist()
        self.transform = transform
        self.data_root = data_root
        self.ram_cache = ram_cache

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        rel = self.paths[idx]
        if self.ram_cache is not None and rel in self.ram_cache:
            img_t = self.ram_cache[rel]
        else:
            with Image.open(self.data_root / rel) as im:
                img_t = v2.functional.pil_to_tensor(im.convert("RGB"))
        tensor = self.transform(img_t)
        return tensor, self.labels[idx], self.sample_indices[idx]


def build_transforms(
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    eval_crop_pct: float = 0.875,
) -> tuple[v2.Compose, v2.Compose, dict[str, object]]:
    """Explicit, fast torchvision.v2 uint8-tensor preprocessing pipeline (~3.3x faster than PIL)."""
    resize_size = int(round(img_size / eval_crop_pct))
    train_tf = v2.Compose([
        v2.RandomResizedCrop(
            img_size,
            scale=(0.8, 1.0),
            ratio=(0.75, 1.3333),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=list(mean), std=list(std)),
    ])
    eval_tf = v2.Compose([
        v2.Resize(resize_size, interpolation=InterpolationMode.BICUBIC, antialias=True),
        v2.CenterCrop(img_size),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=list(mean), std=list(std)),
    ])
    meta = {
        "img_size": img_size,
        "eval_resize_shorter_side": resize_size,
        "eval_crop_pct": eval_crop_pct,
        "interpolation": "bicubic_antialias",
        "train_transforms": [
            f"RandomResizedCrop({img_size}, scale=(0.8, 1.0), ratio=(0.75, 1.3333), bicubic)",
            "RandomHorizontalFlip(0.5)",
            "ColorJitter(0.2, 0.2, 0.2, 0.05)",
            "ToDtype(float32, scale=True)",
            f"Normalize(mean={list(mean)}, std={list(std)})",
        ],
        "eval_transforms": [
            f"Resize({resize_size}, bicubic)",
            f"CenterCrop({img_size})",
            "ToDtype(float32, scale=True)",
            f"Normalize(mean={list(mean)}, std={list(std)})",
        ],
    }
    return train_tf, eval_tf, meta


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze backbone while keeping the classification head trainable."""
    for p in model.parameters():
        p.requires_grad = trainable
    classifier = model.get_classifier()
    if isinstance(classifier, nn.Module):
        for p in classifier.parameters():
            p.requires_grad = True
    elif isinstance(classifier, (list, tuple)):
        for m in classifier:
            if isinstance(m, nn.Module):
                for p in m.parameters():
                    p.requires_grad = True
    # Fallback by parameter name if classifier wasn't an nn.Module
    if not any(p.requires_grad for p in model.parameters()):
        for name, p in model.named_parameters():
            if any(k in name.lower() for k in ("head", "fc", "classifier")):
                p.requires_grad = True


def create_optimizer(model: nn.Module, lr: float, weight_decay: float, device: torch.device) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    kwargs = {"lr": lr, "weight_decay": weight_decay}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(params, **kwargs)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_sample_idx: list[np.ndarray] = []

    for x, y, sidx in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(x)
            loss = criterion(logits, y)
        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y.cpu().numpy())
        all_sample_idx.append(sidx.numpy())

    y_true = np.concatenate(all_targets)
    probs_arr = np.concatenate(all_probs, axis=0)
    y_pred = probs_arr.argmax(axis=1)
    sample_idx = np.concatenate(all_sample_idx)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    worst_rec = float(np.min(rec))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "loss": total_loss / max(total_n, 1),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "worst_class_recall": worst_rec,
        "kappa": kappa,
        "mcc": mcc,
        "per_class_precision": prec.tolist(),
        "per_class_recall": rec.tolist(),
        "per_class_f1": f1.tolist(),
        "per_class_support": sup.tolist(),
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_arr,
        "sample_idx": sample_idx,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    grad_accum: int,
    max_grad_norm: float = 1.0,
    backbone_frozen: bool = False,
) -> float:
    model.train()
    if backbone_frozen:
        # Keep frozen BatchNorm running statistics intact during Stage-1 / frozen-head training
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                if all(not p.requires_grad for p in m.parameters()):
                    m.eval()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_n = 0

    for step, (x, y, _) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(x)
            loss = criterion(logits, y)
            scaled_loss = loss / grad_accum

        scaler.scale(scaled_loss).backward()
        if step % grad_accum == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

    return total_loss / max(total_n, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate a WasteSense backbone on a frozen fold.")
    parser.add_argument("--dataset", required=True, choices=["trashnet", "realwaste", "mmorwad"])
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--regime", default=None, help="Split regime folder under splits/<dataset>/ (defaults to primary).")
    parser.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--ft-mode", default="two_stage", choices=["two_stage", "full_ft", "frozen_head"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Stage-1 frozen-head epochs for two_stage mode.")
    parser.add_argument("--img-size", type=int, default=None, help="Override model native input resolution.")
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size (defaults to model spec).")
    parser.add_argument("--effective-batch-size", type=int, default=32, help="Effective batch size via grad accumulation.")
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--ft-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--cache-images-ram", action="store_true", help="Preload decoded RGB images into RAM.")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--save-checkpoint", action="store_true", help="Save best model weights (.pt) alongside metrics.")
    parser.add_argument("--run-tag", default=None, help="Optional suffix for run output folder.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    configure_cuda_speed()

    spec = MODEL_REGISTRY[args.model]
    regime = args.regime or PRIMARY_SPLIT_REGIME[args.dataset]
    img_size = args.img_size or spec.native_img_size
    batch_size = args.batch_size or spec.default_batch_size
    grad_accum = max(1, int(round(args.effective_batch_size / batch_size)))
    head_lr = args.head_lr or spec.default_head_lr
    ft_lr = args.ft_lr or spec.default_ft_lr

    split_csv = REPO_ROOT / "splits" / args.dataset / regime / f"fold_{args.fold}.csv"
    if not split_csv.exists():
        raise FileNotFoundError(f"Split manifest not found: {split_csv}")

    df = pd.read_csv(split_csv)
    classes = sorted(df["label"].astype(str).unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(classes)}

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    t_start = time.perf_counter()
    print(f"[WasteSense] {spec.display_name} ({spec.timm_id}) | {args.dataset}/{regime}/fold_{args.fold}")
    print(f"  mode={args.ft_mode} epochs={args.epochs} img={img_size} bs={batch_size}x{grad_accum} device={device} amp={amp_dtype}")

    # Create model (passing img_size if supported by ViT/EVA/SigLIP/DINO)
    create_kwargs: dict[str, object] = {"pretrained": True, "num_classes": len(classes)}
    try:
        model = timm.create_model(spec.timm_id, img_size=img_size, **create_kwargs)
    except TypeError:
        model = timm.create_model(spec.timm_id, **create_kwargs)
    model.to(device)

    data_cfg = resolve_model_data_config(model)
    mean = tuple(float(v) for v in data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in data_cfg.get("std", (0.229, 0.224, 0.225)))
    train_tf, eval_tf, tf_meta = build_transforms(img_size, mean, std)

    # Optional RAM image caching (uint8 CHW tensors — huge speedup on Colab L4 & local SSD)
    ram_cache: dict[str, torch.Tensor] | None = None
    cache_sec = 0.0
    if args.cache_images_ram:
        t_c = time.perf_counter()
        cap_side = max(int(round(img_size / 0.875)) + 32, 512)
        all_rel = df["path"].astype(str).unique().tolist()
        max_io_workers = min(16, (os.cpu_count() or 4) * 2)
        with ThreadPoolExecutor(max_workers=max_io_workers) as pool:
            imgs = list(pool.map(lambda p: load_and_prescale_image(args.data_root / p, cap_side), all_rel))
        ram_cache = dict(zip(all_rel, imgs))
        cache_sec = time.perf_counter() - t_c
        print(f"  RAM-cached {len(ram_cache)} images (max_side={cap_side}) in {cache_sec:.2f}s")

    # On Windows with RAM caching, num_workers=0 avoids expensive spawn pickling of cached PIL images
    if args.num_workers is not None:
        num_workers = args.num_workers
    elif args.cache_images_ram and platform.system() == "Windows":
        num_workers = 0
    else:
        num_workers = 0 if platform.system() == "Windows" else min(4, os.cpu_count() or 2)

    loader_kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(WasteDataset(train_df, label_to_idx, train_tf, args.data_root, ram_cache), shuffle=True, **loader_kwargs)
    val_loader = DataLoader(WasteDataset(val_df, label_to_idx, eval_tf, args.data_root, ram_cache), shuffle=False, **loader_kwargs)
    test_loader = DataLoader(WasteDataset(test_df, label_to_idx, eval_tf, args.data_root, ram_cache), shuffle=False, **loader_kwargs)

    # Unsmoothed CE consistently across train, val, and test (Prof. Jhanjhi #21, #62)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, object]] = []
    best_key: tuple[float, float, int] = (-1.0, float("-inf"), 0)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    warmup_epochs = args.warmup_epochs if args.ft_mode == "two_stage" else 0
    if args.ft_mode == "frozen_head":
        set_backbone_trainable(model, False)
        optimizer = create_optimizer(model, lr=head_lr, weight_decay=args.weight_decay, device=device)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    elif args.ft_mode == "full_ft":
        set_backbone_trainable(model, True)
        optimizer = create_optimizer(model, lr=ft_lr, weight_decay=args.weight_decay, device=device)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    else:
        # two_stage: Stage 1 (frozen head) then Stage 2 (full fine-tuning)
        if warmup_epochs > 0:
            set_backbone_trainable(model, False)
            optimizer = create_optimizer(model, lr=head_lr, weight_decay=args.weight_decay, device=device)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(warmup_epochs, 1))
        else:
            set_backbone_trainable(model, True)
            optimizer = create_optimizer(model, lr=ft_lr, weight_decay=args.weight_decay, device=device)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    for epoch in range(1, args.epochs + 1):
        stage = 1
        if args.ft_mode == "two_stage" and epoch == warmup_epochs + 1 and warmup_epochs > 0:
            set_backbone_trainable(model, True)
            optimizer = create_optimizer(model, lr=ft_lr, weight_decay=args.weight_decay, device=device)
            rem = max(args.epochs - warmup_epochs, 1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=rem)
        if args.ft_mode == "two_stage" and epoch > warmup_epochs:
            stage = 2
        elif args.ft_mode == "full_ft":
            stage = 2

        t_ep = time.perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, amp_dtype, grad_accum,
            backbone_frozen=(stage == 1),
        )
        scheduler.step()
        val_res = evaluate(model, val_loader, criterion, device, amp_dtype)
        ep_sec = time.perf_counter() - t_ep

        # Selection rule: highest val_macro_f1, tie-break lowest val_loss, then earliest global epoch
        cand_key = (val_res["macro_f1"], -val_res["loss"], -epoch)
        if cand_key > best_key:
            best_key = cand_key
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        row = {
            "epoch": epoch,
            "stage": stage,
            "train_loss": round(train_loss, 6),
            "val_loss": round(float(val_res["loss"]), 6),
            "val_acc": round(float(val_res["accuracy"]), 6),
            "val_macro_f1": round(float(val_res["macro_f1"]), 6),
            "val_worst_recall": round(float(val_res["worst_class_recall"]), 6),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)
        print(
            f"  Ep {epoch:02d}/{args.epochs:02d} (S{stage}) | tr_loss={train_loss:.4f} "
            f"val_loss={val_res['loss']:.4f} val_acc={100*val_res['accuracy']:.2f}% "
            f"val_f1={100*val_res['macro_f1']:.2f}% worst_rec={100*val_res['worst_class_recall']:.2f}% ({ep_sec:.1f}s)",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    test_res = evaluate(model, test_loader, criterion, device, amp_dtype)
    total_sec = time.perf_counter() - t_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda" else 0.0
    )

    # Save structured outputs
    run_name = f"{args.model}_{args.ft_mode}_r{img_size}_s{args.seed}"
    if args.run_tag:
        run_name = f"{run_name}_{args.run_tag}"
    out_dir = args.output_dir / args.dataset / regime / run_name / f"fold_{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-image predictions CSV
    idx_to_label = {i: c for i, c in enumerate(classes)}
    pred_df = pd.DataFrame({
        "sample_idx": test_res["sample_idx"],
        "path": test_df["path"].values,
        "group_id": test_df["group_id"].values,
        "true_label": [idx_to_label[int(i)] for i in test_res["y_true"]],
        "pred_label": [idx_to_label[int(i)] for i in test_res["y_pred"]],
        "correct": (test_res["y_true"] == test_res["y_pred"]).astype(int),
        "confidence": test_res["probs"].max(axis=1),
    })
    if "item_name" in test_df.columns:
        pred_df["item_name"] = test_df["item_name"].values
    for ci, cname in enumerate(classes):
        pred_df[f"prob_{cname}"] = np.round(test_res["probs"][:, ci], 6)
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)

    # Optional item-weighted metrics on MMoRWaD
    item_level_metrics = None
    if "item_name" in pred_df.columns:
        # Majority vote per physical item (and mean item accuracy)
        item_acc = float(pred_df.groupby("item_name")["correct"].mean().mean())
        item_maj_true = pred_df.groupby("item_name")["true_label"].agg(lambda s: s.mode().iloc[0])
        item_maj_pred = pred_df.groupby("item_name")["pred_label"].agg(lambda s: s.mode().iloc[0])
        item_level_metrics = {
            "n_test_items": int(len(item_maj_true)),
            "item_mean_accuracy": round(item_acc, 6),
            "item_majority_macro_f1": round(float(f1_score(item_maj_true, item_maj_pred, average="macro", zero_division=0)), 6),
        }

    total_params = int(sum(p.numel() for p in model.parameters()))
    per_class = {
        cname: {
            "precision": round(float(test_res["per_class_precision"][i]), 6),
            "recall": round(float(test_res["per_class_recall"][i]), 6),
            "f1": round(float(test_res["per_class_f1"][i]), 6),
            "support": int(test_res["per_class_support"][i]),
        }
        for i, cname in enumerate(classes)
    }

    metrics = {
        "dataset": args.dataset,
        "regime": regime,
        "fold": args.fold,
        "model_key": args.model,
        "display_name": spec.display_name,
        "timm_id": spec.timm_id,
        "total_params": total_params,
        "ft_mode": args.ft_mode,
        "epochs": args.epochs,
        "warmup_epochs": warmup_epochs,
        "best_epoch": best_epoch,
        "checkpoint_selection": "max_val_macro_f1_tiebreak_min_val_loss_earliest_epoch",
        "loss_function": "CrossEntropyLoss(label_smoothing=0.0)",
        "img_size": img_size,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "head_lr": head_lr,
        "ft_lr": ft_lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "preprocessing": tf_meta,
        "environment": {
            "torch": torch.__version__,
            "timm": timm.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "amp_dtype": str(amp_dtype),
            "ram_cached": args.cache_images_ram,
            "ram_cache_sec": round(cache_sec, 2),
        },
        "test_metrics": {
            "loss": round(float(test_res["loss"]), 6),
            "accuracy": round(float(test_res["accuracy"]), 6),
            "macro_f1": round(float(test_res["macro_f1"]), 6),
            "balanced_accuracy": round(float(test_res["balanced_accuracy"]), 6),
            "worst_class_recall": round(float(test_res["worst_class_recall"]), 6),
            "kappa": round(float(test_res["kappa"]), 6),
            "mcc": round(float(test_res["mcc"]), 6),
            "per_class": per_class,
            "confusion_matrix": test_res["confusion_matrix"],
            "classes": classes,
            "item_level": item_level_metrics,
        },
        "peak_vram_mb": peak_vram_mb,
        "total_wall_sec": round(total_sec, 2),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.save_checkpoint:
        torch.save({"model_state_dict": best_state, "classes": classes, "timm_id": spec.timm_id}, out_dir / "best_model.pt")

    print(
        f"[DONE] Test Acc={100*test_res['accuracy']:.2f}% | Macro-F1={100*test_res['macro_f1']:.2f}% "
        f"| Worst-Rec={100*test_res['worst_class_recall']:.2f}% | Peak VRAM={peak_vram_mb:.0f} MB | {total_sec:.1f}s"
    )
    print(f"  Saved -> {out_dir}")


if __name__ == "__main__":
    main()
