"""Shared-RAM-cache multi-model / multi-fold runner for Colab L4 and local GPU.

Primary protocol:
- Immediate full fine-tuning (``full_ft``), 20 epochs, 2-epoch linear LR warmup +
  18-epoch cosine decay, AdamW (wd=0.01, grad_clip=1.0), effective batch size 32,
  pre-fixed family LRs (ViTs: 3e-5/3e-4; CNNs: 1e-4/1e-3), unsmoothed CE loss.
- Decodes dataset images ONCE into RAM as uint8 tensors, pre-caches deterministic
  val/test tensors, skips completed folds for seamless resume, and saves
  ``metrics.json``, ``test_predictions.csv``, and ``best_model.pt`` per fold.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import platform
import sys
import time
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import timm
from timm.data import resolve_model_data_config
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_registry import MODEL_REGISTRY, PRIMARY_SPLIT_REGIME
from run_experiment import (
    PrecomputedEvalDataset,
    WasteDataset,
    build_transforms,
    choose_micro_batch_size,
    configure_cuda_speed,
    create_optimizer,
    create_warmup_cosine_scheduler,
    evaluate,
    load_and_prescale_image,
    seed_everything,
    set_backbone_trainable,
    train_one_epoch,
)


def run_single(
    dataset: str,
    regime: str,
    model_key: str,
    fold: int,
    ft_mode: str,
    epochs: int,
    lr_warmup_epochs: int,
    stage1_epochs: int,
    img_size_override: int | None,
    effective_batch_size: int,
    weight_decay: float,
    seed: int,
    data_root: Path,
    output_dir: Path,
    ram_cache: dict[str, torch.Tensor] | None,
    sync_dir: Path | None,
    save_checkpoint: bool,
    skip_existing: bool,
) -> Path:
    spec = MODEL_REGISTRY[model_key]
    img_size = img_size_override or spec.native_img_size
    run_name = f"{model_key}_{ft_mode}_r{img_size}_s{seed}"
    out_dir = output_dir / dataset / regime / run_name / f"fold_{fold}"
    metrics_path = out_dir / "metrics.json"
    if skip_existing and metrics_path.exists():
        print(f"[SKIP] Already completed: {metrics_path}", flush=True)
        return out_dir

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = choose_micro_batch_size(spec.default_batch_size, img_size, device)
    grad_accum = max(1, int(round(effective_batch_size / batch_size)))
    ft_lr = spec.default_ft_lr
    head_lr = spec.default_head_lr

    split_csv = REPO_ROOT / "splits" / dataset / regime / f"fold_{fold}.csv"
    df = pd.read_csv(split_csv)
    classes = sorted(df["label"].astype(str).unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    t_start = time.perf_counter()
    print(
        f"\n[WasteSense Suite] {spec.display_name} | {dataset}/{regime}/fold_{fold} | "
        f"{ft_mode} {epochs}ep | lr={ft_lr}/{head_lr} | {img_size}px | bs={batch_size}x{grad_accum}",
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

    num_workers = 0 if platform.system() == "Windows" else min(4, os.cpu_count() or 2)
    tr_kw: dict[str, object] = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": (device.type == "cuda")}
    if num_workers > 0:
        tr_kw["persistent_workers"] = True

    train_loader = DataLoader(WasteDataset(train_df, label_to_idx, train_tf, data_root, ram_cache), shuffle=True, **tr_kw)
    val_ds = PrecomputedEvalDataset(val_df, label_to_idx, eval_spatial_tf, eval_norm_tf, data_root, ram_cache)
    test_ds = PrecomputedEvalDataset(test_df, label_to_idx, eval_spatial_tf, eval_norm_tf, data_root, ram_cache)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, object]] = []
    best_key: tuple[float, float, int] = (-1.0, float("-inf"), 0)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    s1_ep = stage1_epochs if ft_mode == "two_stage" else 0
    if ft_mode == "frozen_head":
        set_backbone_trainable(model, False)
        optimizer = create_optimizer(model, ft_lr, head_lr, weight_decay, device, head_only=True)
        scheduler = create_warmup_cosine_scheduler(optimizer, epochs, lr_warmup_epochs)
    elif ft_mode == "full_ft" or s1_ep == 0:
        set_backbone_trainable(model, True)
        optimizer = create_optimizer(model, ft_lr, head_lr, weight_decay, device, head_only=False)
        scheduler = create_warmup_cosine_scheduler(optimizer, epochs, lr_warmup_epochs)
    else:
        set_backbone_trainable(model, False)
        optimizer = create_optimizer(model, ft_lr, head_lr, weight_decay, device, head_only=True)
        scheduler = create_warmup_cosine_scheduler(optimizer, s1_ep, lr_warmup_epochs=1)

    for epoch in range(1, epochs + 1):
        backbone_frozen = (ft_mode == "frozen_head") or (ft_mode == "two_stage" and epoch <= s1_ep)
        stage = 1 if backbone_frozen else 2
        if ft_mode == "two_stage" and epoch == s1_ep + 1 and s1_ep > 0:
            set_backbone_trainable(model, True)
            optimizer = create_optimizer(model, ft_lr, head_lr, weight_decay, device, head_only=False)
            scheduler = create_warmup_cosine_scheduler(optimizer, max(epochs - s1_ep, 1), lr_warmup_epochs=1)

        t_ep = time.perf_counter()
        tr_loss = train_one_epoch(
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
            "train_loss": round(tr_loss, 6),
            "val_loss": round(float(val_res["loss"]), 6),
            "val_acc": round(float(val_res["accuracy"]), 6),
            "val_macro_f1": round(float(val_res["macro_f1"]), 6),
            "val_worst_recall": round(float(val_res["worst_class_recall"]), 6),
            "epoch_sec": round(ep_sec, 2),
        })
        print(
            f"  Ep {epoch:02d}/{epochs:02d} (S{stage}) | tr={tr_loss:.4f} val={val_res['loss']:.4f} "
            f"acc={100*val_res['accuracy']:.2f}% f1={100*val_res['macro_f1']:.2f}% "
            f"worst={100*val_res['worst_class_recall']:.2f}% ({ep_sec:.1f}s)",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    test_res = evaluate(model, test_loader, criterion, device, amp_dtype)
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
        "dataset": dataset,
        "regime": regime,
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
        "checkpoint_selection": "max_val_macro_f1_tiebreak_min_val_loss_earliest_epoch",
        "loss_function": "CrossEntropyLoss(label_smoothing=0.0)",
        "img_size": img_size,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "backbone_lr": ft_lr,
        "head_lr": head_lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "preprocessing": tf_meta,
        "environment": {
            "torch": torch.__version__,
            "timm": timm.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "amp_dtype": str(amp_dtype),
            "ram_cached": ram_cache is not None,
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
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    saved_files = ["metrics.json", "test_predictions.csv"]
    if save_checkpoint:
        ckpt_path = out_dir / "best_model.pt"
        torch.save(
            {"model_state_dict": best_state, "classes": classes, "timm_id": spec.timm_id, "img_size": img_size},
            ckpt_path,
        )
        saved_files.append("best_model.pt")

    print(
        f"[DONE] {model_key} fold_{fold} | Acc={100*test_res['accuracy']:.2f}% "
        f"Macro-F1={100*test_res['macro_f1']:.2f}% Worst={100*test_res['worst_class_recall']:.2f}% "
        f"| VRAM={peak_vram_mb:.0f}MB | {total_sec:.1f}s",
        flush=True,
    )

    if sync_dir is not None:
        rel_out = out_dir.relative_to(output_dir)
        dst = sync_dir / rel_out
        dst.mkdir(parents=True, exist_ok=True)
        for fname in saved_files:
            (dst / fname).write_bytes((out_dir / fname).read_bytes())

    del model, optimizer, scheduler, best_state, train_loader, val_loader, test_loader, val_ds, test_ds
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a multi-model / multi-fold WasteSense suite with shared RAM cache.")
    parser.add_argument("--dataset", required=True, choices=["trashnet", "realwaste", "mmorwad"])
    parser.add_argument("--regime", default=None)
    parser.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY.keys()), choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--ft-mode", default="full_ft", choices=["full_ft", "two_stage", "frozen_head"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr-warmup-epochs", type=int, default=2)
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--effective-batch-size", type=int, default=32)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--cache-images-ram", action="store_true")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--sync-dir", type=Path, default=None)
    parser.add_argument("--no-save-checkpoint", action="store_true", help="Disable saving best_model.pt per fold.")
    parser.add_argument("--no-skip-existing", action="store_true")
    args = parser.parse_args()

    configure_cuda_speed()
    regime = args.regime or PRIMARY_SPLIT_REGIME[args.dataset]

    ram_cache: dict[str, torch.Tensor] | None = None
    if args.cache_images_ram:
        t0 = time.perf_counter()
        max_img_size = args.img_size or max(MODEL_REGISTRY[m].native_img_size for m in args.models)
        cap_side = max(int(round(max_img_size / 0.875)) + 32, 544)
        sample_df = pd.read_csv(REPO_ROOT / "splits" / args.dataset / regime / "fold_0.csv")
        all_rel = sample_df["path"].astype(str).unique().tolist()
        with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2)) as pool:
            imgs = list(pool.map(lambda p: load_and_prescale_image(args.data_root / p, cap_side), all_rel))
        ram_cache = dict(zip(all_rel, imgs))
        print(f"[Suite] Shared RAM cache loaded {len(ram_cache)} uint8 tensors (max_side={cap_side}) in {time.perf_counter() - t0:.2f}s", flush=True)

    for model_key in args.models:
        for seed in args.seeds:
            for fold in args.folds:
                run_single(
                    dataset=args.dataset,
                    regime=regime,
                    model_key=model_key,
                    fold=fold,
                    ft_mode=args.ft_mode,
                    epochs=args.epochs,
                    lr_warmup_epochs=args.lr_warmup_epochs,
                    stage1_epochs=args.stage1_epochs,
                    img_size_override=args.img_size,
                    effective_batch_size=args.effective_batch_size,
                    weight_decay=args.weight_decay,
                    seed=seed,
                    data_root=args.data_root,
                    output_dir=args.output_dir,
                    ram_cache=ram_cache,
                    sync_dir=args.sync_dir,
                    save_checkpoint=not args.no_save_checkpoint,
                    skip_existing=not args.no_skip_existing,
                )


if __name__ == "__main__":
    main()
