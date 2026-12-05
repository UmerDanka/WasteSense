"""Targeted zero-shot cross-dataset generalization evaluator (#66).

Evaluates a saved checkpoint (e.g., Fold-0 ``best_model.pt`` trained on Dataset A)
directly on genuinely comparable classes of Dataset B with zero target-domain tuning.

Comparable canonical material mappings:
- TrashNet <-> RealWaste (5 shared classes):
    cardboard, glass, metal, paper, plastic
- TrashNet <-> MMoRWaD (4 shared macro-classes; TrashNet cardboard+paper -> paper_cardboard):
    paper_cardboard, glass, metal, plastic
- RealWaste <-> MMoRWaD (4 shared macro-classes; RealWaste Cardboard+Paper -> paper_cardboard):
    paper_cardboard, glass, metal, plastic

Reports BOTH:
1. Shared-class masked inference (restricting argmax/probabilities to mapped source classes),
2. Unmasked full-output inference (counting predictions outside shared classes as errors),
with macro-F1, accuracy, and per-class recall.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
import timm
from timm.data import resolve_model_data_config
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = REPO_ROOT / "scripts" / "train"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from model_registry import PRIMARY_SPLIT_REGIME
from run_experiment import PrecomputedEvalDataset, build_transforms, configure_cuda_speed

# Maps (dataset_name, raw_label) -> canonical material label for a given pair
PAIR_MAPPINGS: dict[tuple[str, str], tuple[dict[str, str], dict[str, str]]] = {
    ("trashnet", "realwaste"): (
        {"cardboard": "cardboard", "glass": "glass", "metal": "metal", "paper": "paper", "plastic": "plastic"},
        {"Cardboard": "cardboard", "Glass": "glass", "Metal": "metal", "Paper": "paper", "Plastic": "plastic"},
    ),
    ("realwaste", "trashnet"): (
        {"Cardboard": "cardboard", "Glass": "glass", "Metal": "metal", "Paper": "paper", "Plastic": "plastic"},
        {"cardboard": "cardboard", "glass": "glass", "metal": "metal", "paper": "paper", "plastic": "plastic"},
    ),
    ("trashnet", "mmorwad"): (
        {"cardboard": "paper_cardboard", "paper": "paper_cardboard", "glass": "glass", "metal": "metal", "plastic": "plastic"},
        {"paper_cardboard": "paper_cardboard", "glass": "glass", "metal": "metal", "plastic": "plastic"},
    ),
    ("mmorwad", "trashnet"): (
        {"paper_cardboard": "paper_cardboard", "glass": "glass", "metal": "metal", "plastic": "plastic"},
        {"cardboard": "paper_cardboard", "paper": "paper_cardboard", "glass": "glass", "metal": "metal", "plastic": "plastic"},
    ),
    ("realwaste", "mmorwad"): (
        {"Cardboard": "paper_cardboard", "Paper": "paper_cardboard", "Glass": "glass", "Metal": "metal", "Plastic": "plastic"},
        {"paper_cardboard": "paper_cardboard", "glass": "glass", "metal": "metal", "plastic": "plastic"},
    ),
    ("mmorwad", "realwaste"): (
        {"paper_cardboard": "paper_cardboard", "glass": "glass", "metal": "metal", "plastic": "plastic"},
        {"Cardboard": "paper_cardboard", "Paper": "paper_cardboard", "Glass": "glass", "Metal": "metal", "Plastic": "plastic"},
    ),
}


@torch.inference_mode()
def evaluate_cross_dataset(
    checkpoint_path: Path,
    target_dataset: str,
    target_split: str = "all",
    target_fold: int = 0,
    batch_size: int = 32,
    data_root: Path = REPO_ROOT,
) -> dict[str, object]:
    configure_cuda_speed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    src_dataset = str(ckpt["dataset"])
    src_classes: list[str] = list(ckpt["classes"])
    timm_id = str(ckpt["timm_id"])
    img_size = int(ckpt["img_size"])

    pair_key = (src_dataset, target_dataset)
    if pair_key not in PAIR_MAPPINGS:
        raise ValueError(f"Unsupported cross-dataset pair: {pair_key}")
    src_map, tgt_map = PAIR_MAPPINGS[pair_key]
    canonical_classes = sorted(set(src_map.values()) & set(tgt_map.values()))
    c2i = {c: i for i, c in enumerate(canonical_classes)}

    # Load target manifest (all audited images or test fold only)
    tgt_regime = PRIMARY_SPLIT_REGIME[target_dataset]
    tgt_df = pd.read_csv(REPO_ROOT / "splits" / target_dataset / tgt_regime / f"fold_{target_fold}.csv")
    if target_split == "test":
        tgt_df = tgt_df[tgt_df["split"] == "test"].reset_index(drop=True)
    # Keep only images belonging to comparable canonical classes
    tgt_df = tgt_df[tgt_df["label"].isin(tgt_map)].copy().reset_index(drop=True)
    tgt_df["canonical_label"] = tgt_df["label"].map(tgt_map)

    try:
        model = timm.create_model(timm_id, pretrained=False, num_classes=len(src_classes), img_size=img_size)
    except TypeError:
        model = timm.create_model(timm_id, pretrained=False, num_classes=len(src_classes))
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model.eval().to(device)

    data_cfg = resolve_model_data_config(model)
    mean = tuple(float(v) for v in data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in data_cfg.get("std", (0.229, 0.224, 0.225)))
    _, _, eval_spatial_tf, eval_norm_tf, _ = build_transforms(img_size, mean, std)

    eval_df = tgt_df.copy()
    eval_df["label"] = eval_df["canonical_label"]
    ds = PrecomputedEvalDataset(eval_df, c2i, eval_spatial_tf, eval_norm_tf, data_root)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    all_probs = []
    all_true = []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(x)
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        all_true.append(y.numpy())

    probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_true)

    # Aggregate source probabilities into canonical classes (summing cardboard+paper -> paper_cardboard when needed)
    canon_probs = np.zeros((len(y_true), len(canonical_classes)), dtype=np.float64)
    for si, sname in enumerate(src_classes):
        if sname in src_map and src_map[sname] in c2i:
            canon_probs[:, c2i[src_map[sname]]] += probs[:, si]
    y_pred_masked = canon_probs.argmax(axis=1)

    # Unmasked: if argmax over all source classes falls outside shared classes, mark as -1 (wrong)
    raw_pred_idx = probs.argmax(axis=1)
    y_pred_unmasked = np.array([
        c2i[src_map[src_classes[i]]] if (src_classes[i] in src_map and src_map[src_classes[i]] in c2i) else -1
        for i in raw_pred_idx
    ])

    labels_idx = list(range(len(canonical_classes)))
    prec_m, rec_m, f1_m, sup_m = precision_recall_fscore_support(y_true, y_pred_masked, labels=labels_idx, zero_division=0)
    prec_u, rec_u, f1_u, _ = precision_recall_fscore_support(y_true, y_pred_unmasked, labels=labels_idx, zero_division=0)

    return {
        "checkpoint": str(checkpoint_path),
        "source_dataset": src_dataset,
        "target_dataset": target_dataset,
        "target_split": target_split,
        "timm_id": timm_id,
        "img_size": img_size,
        "n_target_samples": int(len(y_true)),
        "canonical_classes": canonical_classes,
        "source_to_canonical": src_map,
        "target_to_canonical": tgt_map,
        "masked_shared_classes": {
            "accuracy": round(float(accuracy_score(y_true, y_pred_masked)), 6),
            "macro_f1": round(float(f1_score(y_true, y_pred_masked, labels=labels_idx, average="macro", zero_division=0)), 6),
            "worst_class_recall": round(float(np.min(rec_m)), 6),
            "per_class": {
                c: {"precision": round(float(prec_m[i]), 6), "recall": round(float(rec_m[i]), 6), "f1": round(float(f1_m[i]), 6), "support": int(sup_m[i])}
                for i, c in enumerate(canonical_classes)
            },
        },
        "unmasked_full_output": {
            "accuracy": round(float(np.mean(y_pred_unmasked == y_true)), 6),
            "macro_f1": round(float(f1_score(y_true, y_pred_unmasked, labels=labels_idx, average="macro", zero_division=0)), 6),
            "pct_predicted_outside_shared": round(100.0 * float(np.mean(y_pred_unmasked == -1)), 2),
            "per_class_recall": {c: round(float(rec_u[i]), 6) for i, c in enumerate(canonical_classes)},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot cross-dataset evaluation on mapped comparable classes (#66).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--target-dataset", required=True, choices=["trashnet", "realwaste", "mmorwad"])
    parser.add_argument("--target-split", default="all", choices=["all", "test"])
    parser.add_argument("--target-fold", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate_cross_dataset(args.checkpoint, args.target_dataset, args.target_split, args.target_fold, args.batch_size)
    print(json.dumps(res, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
