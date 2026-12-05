"""Unified, fast, RAM-cached training and evaluation pipeline for WasteSense.

Primary protocol (locked strictly before evaluating any of the 5 folds):
- Schedule: Immediate full fine-tuning (``full_ft``) with 2-epoch (10%) linear
  LR warmup + 18-epoch cosine decay to 1e-6 (total 20 epochs).
  Also supports ``frozen_head`` and ``two_stage`` for matched-budget schedule ablation.
- Optimizer: AdamW (weight_decay=0.01, grad_clip=1.0), effective batch size 32,
  universal 10x differential head LR (ViTs: backbone 3e-5 / head 3e-4;
  CNNs: backbone 1e-4 / head 1e-3).
- Loss & selection: Unsmoothed CrossEntropyLoss across train/val/test; best
  checkpoint selected by max validation macro-F1 (tie-break: min val loss,
  then earliest global epoch).
- Speedups: Shared RAM uint8 tensor cache, torchvision.v2 tensor transforms,
  pre-cached deterministic val/test tensors, BF16/FP16 AMP, TF32, fused AdamW.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
import warnings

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


def choose_micro_batch_size(requested_bs: int, img_size: int, device: torch.device) -> int:
    """Use native batch_size=32 on 24GB+ L4 GPUs; halve gracefully on <=8GB laptop GPUs for >=384px."""
    if device.type != "cuda":
        return requested_bs
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    if total_gb < 10.0 and img_size >= 384 and requested_bs > 16:
        return 16
    return requested_bs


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
        return self.transform(img_t), self.labels[idx], self.sample_indices[idx]


class PrecomputedEvalDataset(Dataset):
    """Pre-resized & pre-cropped deterministic uint8 tensors for ultra-fast val/test epochs."""

    def __init__(
        self,
        df: pd.DataFrame,
        label_to_idx: dict[str, int],
        eval_spatial_tf: v2.Compose,
        eval_norm_tf: v2.Compose,
        data_root: Path,
        ram_cache: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.labels = [label_to_idx[lbl] for lbl in df["label"].astype(str).tolist()]
        self.sample_indices = df["sample_idx"].astype(int).tolist()
        self.eval_norm_tf = eval_norm_tf
        paths = df["path"].astype(str).tolist()
        self.tensors: list[torch.Tensor] = []
        for rel in paths:
            if ram_cache is not None and rel in ram_cache:
                raw_t = ram_cache[rel]
            else:
                with Image.open(data_root / rel) as im:
                    raw_t = v2.functional.pil_to_tensor(im.convert("RGB"))
            self.tensors.append(eval_spatial_tf(raw_t))

    def __len__(self) -> int:
        return len(self.tensors)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        return self.eval_norm_tf(self.tensors[idx]), self.labels[idx], self.sample_indices[idx]


def build_transforms(
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    eval_crop_pct: float = 0.875,
) -> tuple[v2.Compose, v2.Compose, v2.Compose, v2.Compose, dict[str, object]]:
    """Explicit, fast torchvision.v2 preprocessing pipeline."""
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
    eval_spatial_tf = v2.Compose([
        v2.Resize(resize_size, interpolation=InterpolationMode.BICUBIC, antialias=True),
        v2.CenterCrop(img_size),
    ])
    eval_norm_tf = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=list(mean), std=list(std)),
    ])
    eval_tf = v2.Compose([*eval_spatial_tf.transforms, *eval_norm_tf.transforms])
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
    return train_tf, eval_tf, eval_spatial_tf, eval_norm_tf, meta


def split_head_and_backbone_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return (head_params, backbone_params) using timm's get_classifier()."""
    head_ids: set[int] = set()
    classifier = model.get_classifier()
    if isinstance(classifier, nn.Module):
        for p in classifier.parameters():
            head_ids.add(id(p))
    elif isinstance(classifier, (list, tuple)):
        for m in classifier:
            if isinstance(m, nn.Module):
                for p in m.parameters():
                    head_ids.add(id(p))
    if not head_ids:
        for name, p in model.named_parameters():
            if any(k in name.lower() for k in ("head", "fc", "classifier")):
                head_ids.add(id(p))

    head_params = [p for p in model.parameters() if id(p) in head_ids]
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return head_params, backbone_params


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    head_params, backbone_params = split_head_and_backbone_params(model)
    for p in backbone_params:
        p.requires_grad = trainable
    for p in head_params:
        p.requires_grad = True


def create_optimizer(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    device: torch.device,
    head_only: bool = False,
) -> torch.optim.Optimizer:
    head_params, backbone_params = split_head_and_backbone_params(model)
    if head_only:
        groups = [{"params": [p for p in head_params if p.requires_grad], "lr": head_lr}]
    else:
        groups = [
            {"params": [p for p in backbone_params if p.requires_grad], "lr": backbone_lr},
            {"params": [p for p in head_params if p.requires_grad], "lr": head_lr},
        ]
        groups = [g for g in groups if g["params"]]

    kwargs = {"weight_decay": weight_decay}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(groups, **kwargs)


def create_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    lr_warmup_epochs: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear LR warmup over ``lr_warmup_epochs`` followed by cosine decay to ``min_lr_ratio``."""

    def lr_lambda(current_epoch: int) -> float:
        # current_epoch is 0-indexed during epoch 1..total_epochs
        if lr_warmup_epochs > 0 and current_epoch < lr_warmup_epochs:
            return float(current_epoch + 1) / float(lr_warmup_epochs)
        denom = max(total_epochs - lr_warmup_epochs, 1)
        progress = float(current_epoch - lr_warmup_epochs) / float(denom)
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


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
    parser.add_argument("--regime", default=None)
    parser.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--ft-mode", default="full_ft", choices=["full_ft", "two_stage", "frozen_head"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr-warmup-epochs", type=int, default=2, help="Linear LR warmup epochs for full_ft/frozen_head.")
    parser.add_argument("--stage1-epochs", type=int, default=5, help="Frozen-backbone Stage-1 epochs for two_stage ablation.")
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--effective-batch-size", type=int, default=32)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--ft-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--cache-images-ram", action="store_true")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--run-tag", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    configure_cuda_speed()

    spec = MODEL_REGISTRY[args.model]
    regime = args.regime or PRIMARY_SPLIT_REGIME[args.dataset]
    img_size = args.img_size or spec.native_img_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = choose_micro_batch_size(args.batch_size or spec.default_batch_size, img_size, device)
    grad_accum = max(1, int(round(args.effective_batch_size / batch_size)))
    ft_lr = args.ft_lr or spec.default_ft_lr
    head_lr = args.head_lr or (ft_lr * 10.0)

    split_csv = REPO_ROOT / "splits" / args.dataset / regime / f"fold_{args.fold}.csv"
    df = pd.read_csv(split_csv)
    classes = sorted(df["label"].astype(str).unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(classes)}

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    t_start = time.perf_counter()
    print(f"[WasteSense] {spec.display_name} ({spec.timm_id}) | {args.dataset}/{regime}/fold_{args.fold}", flush=True)
    print(
        f"  mode={args.ft_mode} epochs={args.epochs} lr={ft_lr}/{head_lr} img={img_size} "
        f"bs={batch_size}x{grad_accum} device={device} amp={amp_dtype}",
        flush=True,
    )

    create_kwargs: dict[str, object] = {"pretrained": True, "num_classes": len(classes)}
    try:
        model = timm.create_model(spec.timm_id, img_size=img_size, **create_kwargs)
    except TypeError:
        model = timm.create_model(spec.timm_id, **create_kwargs)
    model.to(device)

    data_cfg = resolve_model_data_config(model)
    mean = tuple(float(v) for v in data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in data_cfg.get("std", (0.229, 0.224, 0.225)))
    train_tf, _, eval_spatial_tf, eval_norm_tf, tf_meta = build_transforms(img_size, mean, std)

    ram_cache: dict[str, torch.Tensor] | None = None
    cache_sec = 0.0
    if args.cache_images_ram:
        t_c = time.perf_counter()
        cap_side = max(int(round(img_size / 0.875)) + 32, 512)
        all_rel = df["path"].astype(str).unique().tolist()
        with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2)) as pool:
            imgs = list(pool.map(lambda p: load_and_prescale_image(args.data_root / p, cap_side), all_rel))
        ram_cache = dict(zip(all_rel, imgs))
        cache_sec = time.perf_counter() - t_c
        print(f"  RAM-cached {len(ram_cache)} uint8 tensors (max_side={cap_side}) in {cache_sec:.2f}s", flush=True)

    num_workers = args.num_workers if args.num_workers is not None else (0 if platform.system() == "Windows" else min(4, os.cpu_count() or 2))
    train_loader_kw: dict[str, object] = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": (device.type == "cuda")}
    if num_workers > 0:
        train_loader_kw["persistent_workers"] = True

    train_loader = DataLoader(WasteDataset(train_df, label_to_idx, train_tf, args.data_root, ram_cache), shuffle=True, **train_loader_kw)
    val_ds = PrecomputedEvalDataset(val_df, label_to_idx, eval_spatial_tf, eval_norm_tf, args.data_root, ram_cache)
    test_ds = PrecomputedEvalDataset(test_df, label_to_idx, eval_spatial_tf, eval_norm_tf, args.data_root, ram_cache)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, object]] = []
    best_key: tuple[float, float, int] = (-1.0, float("-inf"), 0)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    s1_ep = args.stage1_epochs if args.ft_mode == "two_stage" else 0
    if args.ft_mode == "frozen_head":
        set_backbone_trainable(model, False)
        optimizer = create_optimizer(model, ft_lr, head_lr, args.weight_decay, device, head_only=True)
        scheduler = create_warmup_cosine_scheduler(optimizer, args.epochs, args.lr_warmup_epochs)
    elif args.ft_mode == "full_ft" or s1_ep == 0:
        set_backbone_trainable(model, True)
        optimizer = create_optimizer(model, ft_lr, head_lr, args.weight_decay, device, head_only=False)
        scheduler = create_warmup_cosine_scheduler(optimizer, args.epochs, args.lr_warmup_epochs)
    else:
        set_backbone_trainable(model, False)
        optimizer = create_optimizer(model, ft_lr, head_lr, args.weight_decay, device, head_only=True)
        scheduler = create_warmup_cosine_scheduler(optimizer, s1_ep, lr_warmup_epochs=1)

    for epoch in range(1, args.epochs + 1):
        backbone_frozen = (args.ft_mode == "frozen_head") or (args.ft_mode == "two_stage" and epoch <= s1_ep)
        stage = 1 if backbone_frozen else 2
        if args.ft_mode == "two_stage" and epoch == s1_ep + 1 and s1_ep > 0:
            set_backbone_trainable(model, True)
            optimizer = create_optimizer(model, ft_lr, head_lr, args.weight_decay, device, head_only=False)
            scheduler = create_warmup_cosine_scheduler(optimizer, max(args.epochs - s1_ep, 1), lr_warmup_epochs=1)

        t_ep = time.perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, amp_dtype, grad_accum,
            backbone_frozen=backbone_frozen,
        )
        scheduler.step()
        val_res = evaluate(model, val_loader, criterion, device, amp_dtype)
        ep_sec = time.perf_counter() - t_ep

        cand_key = (float(val_res["macro_f1"]), -float(val_res["loss"]), -epoch)
        if cand_key > best_key:
            best_key = cand_key
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append({
            "epoch": epoch,
            "stage": stage,
            "train_loss": round(train_loss, 6),
            "val_loss": round(float(val_res["loss"]), 6),
            "val_acc": round(float(val_res["accuracy"]), 6),
            "val_macro_f1": round(float(val_res["macro_f1"]), 6),
            "val_worst_recall": round(float(val_res["worst_class_recall"]), 6),
            "epoch_sec": round(ep_sec, 2),
        })
        print(
            f"  Ep {epoch:02d}/{args.epochs:02d} (S{stage}) | tr={train_loss:.4f} val={val_res['loss']:.4f} "
            f"acc={100*val_res['accuracy']:.2f}% f1={100*val_res['macro_f1']:.2f}% "
            f"worst={100*val_res['worst_class_recall']:.2f}% ({ep_sec:.1f}s)",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    test_res = evaluate(model, test_loader, criterion, device, amp_dtype)
    total_sec = time.perf_counter() - t_start
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    run_name = f"{args.model}_{args.ft_mode}_r{img_size}_s{args.seed}"
    if args.run_tag:
        run_name = f"{run_name}_{args.run_tag}"
    out_dir = args.output_dir / args.dataset / regime / run_name / f"fold_{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    item_level_metrics = None
    if "item_name" in pred_df.columns:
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
        "family": spec.family,
        "total_params": total_params,
        "ft_mode": args.ft_mode,
        "epochs": args.epochs,
        "lr_warmup_epochs": args.lr_warmup_epochs,
        "stage1_epochs": s1_ep,
        "best_epoch": best_epoch,
        "checkpoint_selection": "max_val_macro_f1_tiebreak_min_val_loss_earliest_epoch",
        "loss_function": "CrossEntropyLoss(label_smoothing=0.0)",
        "img_size": img_size,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "backbone_lr": ft_lr,
        "head_lr": head_lr,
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
        torch.save(
            {"model_state_dict": best_state, "classes": classes, "timm_id": spec.timm_id, "img_size": img_size},
            out_dir / "best_model.pt",
        )

    print(
        f"[DONE] Test Acc={100*test_res['accuracy']:.2f}% | Macro-F1={100*test_res['macro_f1']:.2f}% "
        f"| Worst-Rec={100*test_res['worst_class_recall']:.2f}% | Peak VRAM={peak_vram_mb:.0f} MB | {total_sec:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
