"""Unified, Q1-audited, RAM-cached training and evaluation engine for WasteSense.

Fixes all Phase 2 pre-GPU audit blockers & warnings:
- B1/W5: RAM cache stores raw compressed file bytes (bit-identical to disk,
  zero downscaling blur, ~200-400 MB RAM, zero Linux CoW amplification).
- B2: Step-level linear LR warmup + cosine decay to 1% of peak LR (works cleanly
  for full_ft, frozen_head, and both stages of two_stage); logs LRs per epoch.
- B3: ``drop_last=True`` on train_loader (prevents BatchNorm 1-sample crash) and
  exact micro-batch divisor on partial final accumulation windows.
- B4 (#62): Logs both running ``train_loss`` and deterministic ``train_eval_loss``
  using the exact same ``eval_tf`` and unsmoothed CrossEntropyLoss as ``val_loss``.
- B5 (#21): Logs ``hf_hub_id``, resolved HuggingFace commit SHA, all package
  versions (torch, torchvision, timm, numpy, sklearn, pillow, huggingface_hub,
  python), GPU/CUDA info, and repo git commit hash.
- B7: Atomic write order (test_predictions.csv -> best_model.pt -> metrics.json
  last as completion sentinel) + ``shutil.copy2`` for Drive syncing.
- W1: Excludes biases, 1D norm/LayerScale params, and ``model.no_weight_decay()``
  tokens from weight decay.
- W4: Exposes ``run_fold(...)`` imported directly by ``run_suite.py`` (zero drift).
- W7/W8/P4: Logs ``best_stage``, passes explicit ``labels=`` to sklearn metrics,
  uses seeded DataLoader generator, and asserts 1:1 test_predictions alignment.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

import huggingface_hub
import numpy as np
import pandas as pd
import PIL
from PIL import Image
import sklearn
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
import torchvision
import torchvision.io as tvio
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


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def configure_cuda_speed() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def choose_micro_batch_size(requested_bs: int, img_size: int, device: torch.device) -> int:
    """Keep effective_batch_size=32 via grad_accum while fitting safely inside L4 (22GB) and 8GB GPUs."""
    if device.type != "cuda":
        return requested_bs
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    if total_gb < 10.0 and img_size >= 448 and requested_bs > 8:
        return 8
    if total_gb < 28.0 and img_size >= 384 and requested_bs > 16:
        return 16
    return requested_bs


def get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or None
    except Exception:
        return None


def resolve_hf_revision(hf_hub_id: str | None) -> str | None:
    """Resolve HF commit SHA from local cache or HF Hub without failing offline."""
    if not hf_hub_id:
        return None
    # Check local HF cache refs/main first (instant, works offline)
    try:
        cache_dir = Path(huggingface_hub.constants.HF_HUB_CACHE)
        repo_dir = cache_dir / f"models--{hf_hub_id.replace('/', '--')}"
        ref_main = repo_dir / "refs" / "main"
        if ref_main.exists():
            sha = ref_main.read_text(encoding="utf-8").strip()
            if sha:
                return sha
        snaps = sorted((repo_dir / "snapshots").iterdir()) if (repo_dir / "snapshots").exists() else []
        if snaps:
            return snaps[-1].name
    except Exception:
        pass
    try:
        info = huggingface_hub.HfApi().model_info(hf_hub_id)
        return getattr(info, "sha", None)
    except Exception:
        return None


def collect_checkpoint_and_env_metadata(
    model: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    ram_cached: bool,
    ram_cache_sec: float = 0.0,
) -> dict[str, object]:
    pretrained_cfg = getattr(model, "pretrained_cfg", None) or {}
    hf_hub_id = pretrained_cfg.get("hf_hub_id")
    gp = getattr(model, "global_pool", None)
    gp_str = gp.pool_type if hasattr(gp, "pool_type") else (str(gp) if gp is not None else None)
    return {
        "hf_hub_id": hf_hub_id,
        "hf_commit_sha": resolve_hf_revision(hf_hub_id),
        "timm_global_pool": gp_str,
        "git_commit": get_git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "amp_dtype": str(amp_dtype),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if device.type == "cuda" else False,
        "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else False,
        "ram_cached_raw_bytes": ram_cached,
        "ram_cache_sec": round(ram_cache_sec, 2),
    }


def preload_raw_bytes(rel_paths: list[str], data_root: Path) -> dict[str, bytes]:
    """Read raw compressed image bytes into RAM (bit-identical to disk, ~200-400MB/dataset)."""
    def _read_one(rel: str) -> bytes:
        return (data_root / rel).read_bytes()

    with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2)) as pool:
        blobs = list(pool.map(_read_one, rel_paths))
    return dict(zip(rel_paths, blobs))


def decode_rgb_tensor(rel_path: str, data_root: Path, raw_cache: dict[str, bytes] | None) -> torch.Tensor:
    """Decode full-resolution RGB uint8 CHW tensor via C++ libjpeg/libpng (PIL fallback)."""
    raw = raw_cache.get(rel_path) if raw_cache is not None else None
    if raw is None:
        raw = (data_root / rel_path).read_bytes()
    try:
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        return tvio.decode_image(buf, mode=tvio.ImageReadMode.RGB)
    except Exception:
        with Image.open(io.BytesIO(raw)) as im:
            return v2.functional.pil_to_tensor(im.convert("RGB"))


class ThreadedTrainLoader:
    """Zero-pickle multithreaded batch loader for in-process RAM cache (releases GIL in C++ decode/v2)."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        drop_last: bool,
        generator: torch.Generator,
        pin_memory: bool = False,
        num_threads: int | None = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.generator = generator
        self.pin_memory = pin_memory
        self.num_threads = num_threads or min(8, os.cpu_count() or 4)
        self._pool = ThreadPoolExecutor(max_workers=self.num_threads)

    def __len__(self) -> int:
        n = len(self.dataset)
        return (n // self.batch_size) if self.drop_last else math.ceil(n / self.batch_size)

    def _build_batch(self, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        items = list(self._pool.map(self.dataset.__getitem__, indices))
        xs = torch.stack([it[0] for it in items], dim=0)
        ys = torch.tensor([it[1] for it in items], dtype=torch.long)
        sids = torch.tensor([it[2] for it in items], dtype=torch.long)
        if self.pin_memory:
            xs = xs.pin_memory()
            ys = ys.pin_memory()
        return xs, ys, sids

    def __iter__(self):
        n = len(self.dataset)
        perm = torch.randperm(n, generator=self.generator).tolist()
        limit = (n // self.batch_size) * self.batch_size if self.drop_last else n
        batches = [perm[i : i + self.batch_size] for i in range(0, limit, self.batch_size)]
        for batch_indices in batches:
            yield self._build_batch(batch_indices)

    def close(self) -> None:
        self._pool.shutdown(wait=False)


class WasteDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        label_to_idx: dict[str, int],
        transform: v2.Compose,
        data_root: Path,
        raw_cache: dict[str, bytes] | None = None,
    ) -> None:
        self.paths = df["path"].astype(str).tolist()
        self.labels = [label_to_idx[lbl] for lbl in df["label"].astype(str).tolist()]
        self.sample_indices = df["sample_idx"].astype(int).tolist()
        self.transform = transform
        self.data_root = data_root
        self.raw_cache = raw_cache

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        img_t = decode_rgb_tensor(self.paths[idx], self.data_root, self.raw_cache)
        return self.transform(img_t), self.labels[idx], self.sample_indices[idx]


class PrecomputedEvalDataset(Dataset):
    """Pre-resized & pre-cropped deterministic uint8 tensors for fast eval passes."""

    def __init__(
        self,
        df: pd.DataFrame,
        label_to_idx: dict[str, int],
        eval_spatial_tf: v2.Compose,
        eval_norm_tf: v2.Compose,
        data_root: Path,
        raw_cache: dict[str, bytes] | None = None,
    ) -> None:
        self.labels = [label_to_idx[lbl] for lbl in df["label"].astype(str).tolist()]
        self.sample_indices = df["sample_idx"].astype(int).tolist()
        self.eval_norm_tf = eval_norm_tf
        paths = df["path"].astype(str).tolist()

        def _prep(rel: str) -> torch.Tensor:
            return eval_spatial_tf(decode_rgb_tensor(rel, data_root, raw_cache))

        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
            self.tensors = list(pool.map(_prep, paths))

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
    """Explicit, bit-identical torchvision.v2 preprocessing pipeline."""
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
        "eval_crop_note": "Uniform 0.875 aspect-preserving Resize+CenterCrop across all 6 backbones (deliberately standardized over timm crop_pct=1.0 squash defaults to preserve aspect ratio).",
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
    """Create AdamW with proper no-weight-decay exclusions (biases, 1D norms/LayerScale, tokens)."""
    head_params, _ = split_head_and_backbone_params(model)
    head_ids = {id(p) for p in head_params}
    no_wd_names = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()

    bb_decay, bb_nodecay, hd_decay, hd_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            p.ndim <= 1
            or name.endswith(".bias")
            or name in no_wd_names
            or any(name.endswith(f".{tok}") for tok in no_wd_names)
        )
        if id(p) in head_ids:
            (hd_nodecay if is_no_decay else hd_decay).append(p)
        elif not head_only:
            (bb_nodecay if is_no_decay else bb_decay).append(p)

    groups: list[dict[str, object]] = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay, "group_name": "backbone_decay"})
    if bb_nodecay:
        groups.append({"params": bb_nodecay, "lr": backbone_lr, "weight_decay": 0.0, "group_name": "backbone_nodecay"})
    if hd_decay:
        groups.append({"params": hd_decay, "lr": head_lr, "weight_decay": weight_decay, "group_name": "head_decay"})
    if hd_nodecay:
        groups.append({"params": hd_nodecay, "lr": head_lr, "weight_decay": 0.0, "group_name": "head_nodecay"})

    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(groups)


def create_step_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Step-level linear LR warmup (from >0 to 1.0) followed by cosine decay to min_lr_ratio."""
    total_steps = max(total_steps, 1)
    warmup_steps = min(max(warmup_steps, 0), max(total_steps - 1, 0))

    def lr_lambda(step: int) -> float:
        # step is 0-indexed before each optimizer.step()
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(total_steps - warmup_steps, 1)
        progress = float(step - warmup_steps) / float(denom)
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_current_lrs(optimizer: torch.optim.Optimizer) -> tuple[float, float]:
    bb_lr = 0.0
    hd_lr = 0.0
    for g in optimizer.param_groups:
        gname = str(g.get("group_name", ""))
        if gname.startswith("backbone"):
            bb_lr = float(g["lr"])
        elif gname.startswith("head"):
            hd_lr = float(g["lr"])
    return bb_lr, hd_lr


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    num_classes: int,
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
    labels_list = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels_list, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels_list, zero_division=0)
    worst_rec = float(np.min(rec))
    kappa = float(cohen_kappa_score(y_true, y_pred, labels=labels_list))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels_list).tolist()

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
    scheduler: torch.optim.lr_scheduler.LRScheduler,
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
    num_batches = len(loader)

    for step, (x, y, _) in enumerate(loader, start=1):
        # Exact window size for proper gradient scaling on any final partial accumulation window
        window_start = ((step - 1) // grad_accum) * grad_accum
        window_size = min(grad_accum, num_batches - window_start)

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(x)
            loss = criterion(logits, y)
            scaled_loss = loss / float(window_size)

        scaler.scale(scaled_loss).backward()
        if step % grad_accum == 0 or step == num_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

    return total_loss / max(total_n, 1)


def is_run_complete(out_dir: Path, save_checkpoint: bool) -> bool:
    if not ((out_dir / "metrics.json").exists() and (out_dir / "test_predictions.csv").exists()):
        return False
    if save_checkpoint and not (out_dir / "best_model.pt").exists():
        return False
    return True


def run_fold(
    *,
    dataset: str,
    model_key: str,
    fold: int,
    regime: str | None = None,
    ft_mode: str = "full_ft",
    epochs: int = 20,
    lr_warmup_epochs: int = 2,
    stage1_epochs: int = 5,
    img_size_override: int | None = None,
    batch_size_override: int | None = None,
    effective_batch_size: int = 32,
    ft_lr_override: float | None = None,
    head_lr_override: float | None = None,
    weight_decay: float = 1e-2,
    seed: int = 42,
    num_workers_override: int | None = None,
    raw_cache: dict[str, bytes] | None = None,
    ram_cache_sec: float = 0.0,
    data_root: Path = REPO_ROOT,
    output_dir: Path = REPO_ROOT / "results",
    sync_dir: Path | None = None,
    save_checkpoint: bool = True,
    checkpoint_fp16: bool = True,
    skip_existing: bool = True,
    run_tag: str | None = None,
) -> Path:
    """Single canonical fold training & evaluation entrypoint (shared by run_experiment & run_suite)."""
    spec = MODEL_REGISTRY[model_key]
    regime_resolved = regime or PRIMARY_SPLIT_REGIME[dataset]
    img_size = img_size_override or spec.native_img_size
    run_name = f"{model_key}_{ft_mode}_r{img_size}_s{seed}"
    if run_tag:
        run_name = f"{run_name}_{run_tag}"
    out_dir = output_dir / dataset / regime_resolved / run_name / f"fold_{fold}"

    if skip_existing and is_run_complete(out_dir, save_checkpoint):
        if sync_dir is None or is_run_complete(sync_dir / out_dir.relative_to(output_dir), save_checkpoint):
            print(f"[SKIP] Already completed: {out_dir}", flush=True)
            return out_dir

    seed_everything(seed)
    configure_cuda_speed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = choose_micro_batch_size(batch_size_override or spec.default_batch_size, img_size, device)
    grad_accum = max(1, int(round(effective_batch_size / batch_size)))
    ft_lr = ft_lr_override or spec.default_ft_lr
    head_lr = head_lr_override or (ft_lr * 10.0)

    split_csv = REPO_ROOT / "splits" / dataset / regime_resolved / f"fold_{fold}.csv"
    df = pd.read_csv(split_csv)
    classes = sorted(df["label"].astype(str).unique().tolist())
    num_classes = len(classes)
    label_to_idx = {c: i for i, c in enumerate(classes)}

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    t_start = time.perf_counter()
    print(
        f"\n[WasteSense] {spec.display_name} ({spec.timm_id}) | {dataset}/{regime_resolved}/fold_{fold} | "
        f"{ft_mode} {epochs}ep | lr={ft_lr}/{head_lr} | {img_size}px | bs={batch_size}x{grad_accum}",
        flush=True,
    )

    create_kwargs: dict[str, object] = {"pretrained": True, "num_classes": num_classes}
    try:
        model = timm.create_model(spec.timm_id, img_size=img_size, **create_kwargs)
    except TypeError:
        model = timm.create_model(spec.timm_id, **create_kwargs)
    model.to(device)

    data_cfg = resolve_model_data_config(model)
    mean = tuple(float(v) for v in data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in data_cfg.get("std", (0.229, 0.224, 0.225)))
    train_tf, _, eval_spatial_tf, eval_norm_tf, tf_meta = build_transforms(img_size, mean, std)

    if num_workers_override is not None:
        num_workers = num_workers_override
    else:
        num_workers = 0 if platform.system() == "Windows" else min(8, os.cpu_count() or 4)

    g_train = torch.Generator().manual_seed(seed)
    drop_last = len(train_df) >= batch_size
    train_ds = WasteDataset(train_df, label_to_idx, train_tf, data_root, raw_cache)
    if num_workers == 0 and raw_cache is not None:
        train_loader = ThreadedTrainLoader(
            train_ds,
            batch_size=batch_size,
            drop_last=drop_last,
            generator=g_train,
            pin_memory=(device.type == "cuda"),
        )
    else:
        train_loader_kw: dict[str, object] = {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "pin_memory": (device.type == "cuda"),
            "drop_last": drop_last,
            "generator": g_train,
        }
        if num_workers > 0:
            train_loader_kw["persistent_workers"] = True
            train_loader_kw["prefetch_factor"] = 2
            train_loader_kw["worker_init_fn"] = seed_worker
        train_loader = DataLoader(train_ds, shuffle=True, **train_loader_kw)
    # Deterministic precomputed datasets for comparable train_eval_loss (#62), val_loss, and test
    train_eval_ds = PrecomputedEvalDataset(train_df, label_to_idx, eval_spatial_tf, eval_norm_tf, data_root, raw_cache)
    val_ds = PrecomputedEvalDataset(val_df, label_to_idx, eval_spatial_tf, eval_norm_tf, data_root, raw_cache)
    test_ds = PrecomputedEvalDataset(test_df, label_to_idx, eval_spatial_tf, eval_norm_tf, data_root, raw_cache)

    eval_kw = {"batch_size": batch_size, "shuffle": False, "num_workers": 0, "pin_memory": (device.type == "cuda")}
    train_eval_loader = DataLoader(train_eval_ds, **eval_kw)
    val_loader = DataLoader(val_ds, **eval_kw)
    test_loader = DataLoader(test_ds, **eval_kw)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    optim_steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    history: list[dict[str, object]] = []
    best_key: tuple[float, float, int] = (-1.0, float("-inf"), 0)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    s1_ep = stage1_epochs if ft_mode == "two_stage" else 0
    if ft_mode == "frozen_head":
        set_backbone_trainable(model, False)
        optimizer = create_optimizer(model, ft_lr, head_lr, weight_decay, device, head_only=True)
        scheduler = create_step_warmup_cosine_scheduler(
            optimizer, total_steps=epochs * optim_steps_per_epoch, warmup_steps=lr_warmup_epochs * optim_steps_per_epoch
        )
    elif ft_mode == "full_ft" or s1_ep == 0:
        set_backbone_trainable(model, True)
        optimizer = create_optimizer(model, ft_lr, head_lr, weight_decay, device, head_only=False)
        scheduler = create_step_warmup_cosine_scheduler(
            optimizer, total_steps=epochs * optim_steps_per_epoch, warmup_steps=lr_warmup_epochs * optim_steps_per_epoch
        )
    else:
        set_backbone_trainable(model, False)
        optimizer = create_optimizer(model, ft_lr, head_lr, weight_decay, device, head_only=True)
        scheduler = create_step_warmup_cosine_scheduler(
            optimizer, total_steps=s1_ep * optim_steps_per_epoch, warmup_steps=max(1, optim_steps_per_epoch)
        )

    for epoch in range(1, epochs + 1):
        backbone_frozen = (ft_mode == "frozen_head") or (ft_mode == "two_stage" and epoch <= s1_ep)
        stage = 1 if backbone_frozen else 2
        if ft_mode == "two_stage" and epoch == s1_ep + 1 and s1_ep > 0:
            set_backbone_trainable(model, True)
            optimizer = create_optimizer(model, ft_lr, head_lr, weight_decay, device, head_only=False)
            rem_epochs = max(epochs - s1_ep, 1)
            scheduler = create_step_warmup_cosine_scheduler(
                optimizer, total_steps=rem_epochs * optim_steps_per_epoch, warmup_steps=max(1, optim_steps_per_epoch)
            )

        t_ep = time.perf_counter()
        tr_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device, amp_dtype, grad_accum,
            backbone_frozen=backbone_frozen,
        )
        bb_lr_now, hd_lr_now = get_current_lrs(optimizer)
        tr_eval_res = evaluate(model, train_eval_loader, criterion, device, amp_dtype, num_classes)
        val_res = evaluate(model, val_loader, criterion, device, amp_dtype, num_classes)
        ep_sec = time.perf_counter() - t_ep

        cand_key = (float(val_res["macro_f1"]), -float(val_res["loss"]), -epoch)
        if cand_key > best_key:
            best_key = cand_key
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append({
            "epoch": epoch,
            "stage": stage,
            "backbone_lr": round(bb_lr_now, 8),
            "head_lr": round(hd_lr_now, 8),
            "train_loss": round(tr_loss, 6),
            "train_eval_loss": round(float(tr_eval_res["loss"]), 6),
            "train_eval_acc": round(float(tr_eval_res["accuracy"]), 6),
            "val_loss": round(float(val_res["loss"]), 6),
            "val_acc": round(float(val_res["accuracy"]), 6),
            "val_macro_f1": round(float(val_res["macro_f1"]), 6),
            "val_worst_recall": round(float(val_res["worst_class_recall"]), 6),
            "epoch_sec": round(ep_sec, 2),
        })
        print(
            f"  Ep {epoch:02d}/{epochs:02d} (S{stage}) | tr={tr_loss:.4f} tr_eval={tr_eval_res['loss']:.4f} "
            f"val={val_res['loss']:.4f} acc={100*val_res['accuracy']:.2f}% f1={100*val_res['macro_f1']:.2f}% "
            f"worst={100*val_res['worst_class_recall']:.2f}% lr={bb_lr_now:.1e}/{hd_lr_now:.1e} ({ep_sec:.1f}s)",
            flush=True,
        )

    assert best_state is not None
    best_stage = 1 if (ft_mode == "frozen_head" or (ft_mode == "two_stage" and best_epoch <= s1_ep)) else 2
    model.load_state_dict(best_state)
    test_res = evaluate(model, test_loader, criterion, device, amp_dtype, num_classes)
    assert np.array_equal(test_res["sample_idx"], test_df["sample_idx"].to_numpy()), "test_predictions sample_idx alignment mismatch!"

    total_sec = time.perf_counter() - t_start
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0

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

    # Atomic write order (B7): test_predictions.csv -> best_model.pt -> metrics.json LAST
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)
    saved_files = ["test_predictions.csv"]

    if save_checkpoint:
        state_to_save = (
            {k: (v.half() if v.is_floating_point() else v) for k, v in best_state.items()}
            if checkpoint_fp16 else best_state
        )
        torch.save(
            {
                "model_state_dict": state_to_save,
                "checkpoint_dtype": "float16" if checkpoint_fp16 else "float32",
                "classes": classes,
                "timm_id": spec.timm_id,
                "img_size": img_size,
                "dataset": dataset,
                "regime": regime_resolved,
                "fold": fold,
            },
            out_dir / "best_model.pt",
        )
        saved_files.append("best_model.pt")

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

    env_meta = collect_checkpoint_and_env_metadata(model, device, amp_dtype, raw_cache is not None, ram_cache_sec)
    metrics = {
        "dataset": dataset,
        "regime": regime_resolved,
        "fold": fold,
        "model_key": model_key,
        "display_name": spec.display_name,
        "timm_id": spec.timm_id,
        "family": spec.family,
        "total_params": total_params,
        "ft_mode": ft_mode,
        "epochs": epochs,
        "lr_warmup_epochs": lr_warmup_epochs,
        "stage1_epochs": s1_ep,
        "best_epoch": best_epoch,
        "best_stage": best_stage,
        "checkpoint_selection": "max_val_macro_f1_tiebreak_min_val_loss_earliest_epoch",
        "loss_function": "CrossEntropyLoss(label_smoothing=0.0)",
        "scheduler": "step_level_linear_warmup_cosine_to_1pct",
        "img_size": img_size,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "drop_last": drop_last,
        "backbone_lr": ft_lr,
        "head_lr": head_lr,
        "weight_decay": weight_decay,
        "weight_decay_exclusions": "1D_params_biases_LayerScale_no_weight_decay_tokens",
        "seed": seed,
        "checkpoint_saved": save_checkpoint,
        "checkpoint_dtype": "float16" if (save_checkpoint and checkpoint_fp16) else ("float32" if save_checkpoint else None),
        "preprocessing": tf_meta,
        "environment": env_meta,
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
    # Write metrics.json LAST so partial runs are never mistakenly skipped
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    saved_files.append("metrics.json")

    print(
        f"[DONE] {model_key} fold_{fold} (best ep={best_epoch}, S{best_stage}) | "
        f"Acc={100*test_res['accuracy']:.2f}% Macro-F1={100*test_res['macro_f1']:.2f}% "
        f"Worst={100*test_res['worst_class_recall']:.2f}% | VRAM={peak_vram_mb:.0f}MB | {total_sec:.1f}s",
        flush=True,
    )

    if sync_dir is not None:
        dst = sync_dir / out_dir.relative_to(output_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for fname in saved_files:
            shutil.copy2(out_dir / fname, dst / fname)

    del model, optimizer, scheduler, best_state, train_loader, train_eval_loader, val_loader, test_loader, train_eval_ds, val_ds, test_ds
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate a WasteSense backbone on a frozen fold.")
    parser.add_argument("--dataset", required=True, choices=["trashnet", "realwaste", "mmorwad"])
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--regime", default=None)
    parser.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--ft-mode", default="full_ft", choices=["full_ft", "two_stage", "frozen_head"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr-warmup-epochs", type=int, default=2)
    parser.add_argument("--stage1-epochs", type=int, default=5)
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
    parser.add_argument("--sync-dir", type=Path, default=None)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--no-fp16-checkpoint", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--run-tag", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    regime = args.regime or PRIMARY_SPLIT_REGIME[args.dataset]
    raw_cache = None
    cache_sec = 0.0
    if args.cache_images_ram:
        t0 = time.perf_counter()
        df0 = pd.read_csv(REPO_ROOT / "splits" / args.dataset / regime / f"fold_{args.fold}.csv")
        raw_cache = preload_raw_bytes(df0["path"].astype(str).unique().tolist(), args.data_root)
        cache_sec = time.perf_counter() - t0
        mb = sum(len(b) for b in raw_cache.values()) / (1024 ** 2)
        print(f"  RAM-cached {len(raw_cache)} raw image files ({mb:.1f} MB) in {cache_sec:.2f}s", flush=True)

    run_fold(
        dataset=args.dataset,
        model_key=args.model,
        fold=args.fold,
        regime=regime,
        ft_mode=args.ft_mode,
        epochs=args.epochs,
        lr_warmup_epochs=args.lr_warmup_epochs,
        stage1_epochs=args.stage1_epochs,
        img_size_override=args.img_size,
        batch_size_override=args.batch_size,
        effective_batch_size=args.effective_batch_size,
        ft_lr_override=args.ft_lr,
        head_lr_override=args.head_lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        num_workers_override=args.num_workers,
        raw_cache=raw_cache,
        ram_cache_sec=cache_sec,
        data_root=args.data_root,
        output_dir=args.output_dir,
        sync_dir=args.sync_dir,
        save_checkpoint=args.save_checkpoint,
        checkpoint_fp16=not args.no_fp16_checkpoint,
        skip_existing=not args.no_skip_existing,
        run_tag=args.run_tag,
    )


if __name__ == "__main__":
    main()
