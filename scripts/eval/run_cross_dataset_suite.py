"""Run zero-shot cross-dataset generalization suite (#66) across representative models.

Evaluates Fold-0 checkpoints of 6 representative models spanning every evaluated
architectural family and resolution tier across all 6 directed dataset pairs
(TrashNet <-> RealWaste <-> MMoRWaD) on comparable canonical material classes.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "scripts" / "eval"
TRAIN_DIR = REPO_ROOT / "scripts" / "train"
for d in (EVAL_DIR, TRAIN_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from cross_dataset_eval import evaluate_cross_dataset
from model_registry import MODEL_REGISTRY, PRIMARY_SPLIT_REGIME

REPRESENTATIVE_MODELS = [
    "dinov3_base",
    "siglip2_base_384",
    "siglip2_base_512",
    "eva02_base_448",
    "convnextv2_base_384",
    "mobilenetv4",
]

DIRECTED_PAIRS = [
    ("trashnet", "realwaste"),
    ("realwaste", "trashnet"),
    ("trashnet", "mmorwad"),
    ("mmorwad", "trashnet"),
    ("realwaste", "mmorwad"),
    ("mmorwad", "realwaste"),
]


def main() -> None:
    out_dir = REPO_ROOT / "results" / "cross_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    t0 = time.perf_counter()

    for model_key in REPRESENTATIVE_MODELS:
        spec = MODEL_REGISTRY[model_key]
        run_tag = f"{model_key}_full_ft_r{spec.native_img_size}_s42"
        bs = 16 if spec.native_img_size >= 384 else 32

        for src, tgt in DIRECTED_PAIRS:
            regime = PRIMARY_SPLIT_REGIME[src]
            ckpt = REPO_ROOT / "results" / src / regime / run_tag / "fold_0" / "best_model.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
            out_json = out_dir / f"{model_key}_{src}_to_{tgt}.json"
            if out_json.exists():
                res = json.loads(out_json.read_text(encoding="utf-8"))
                status = "cached"
            else:
                res = evaluate_cross_dataset(
                    checkpoint_path=ckpt,
                    target_dataset=tgt,
                    target_split="all",
                    target_fold=0,
                    batch_size=bs,
                )
                out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
                status = "done"

            m = res["masked_shared_classes"]
            u = res["unmasked_full_output"]
            print(
                f"[{status:6s}] {model_key:20s} {src:9s} -> {tgt:9s} | "
                f"masked F1={m['macro_f1']*100:5.2f}% Acc={m['accuracy']*100:5.2f}% | "
                f"unmasked F1={u['macro_f1']*100:5.2f}% OOS={u['pct_predicted_outside_shared']:4.1f}%",
                flush=True,
            )
            rows.append(
                {
                    "model_key": model_key,
                    "display_name": spec.display_name,
                    "img_size": spec.native_img_size,
                    "source_dataset": src,
                    "target_dataset": tgt,
                    "num_samples": res["n_target_samples"],
                    "num_canonical_classes": len(res["canonical_classes"]),
                    "masked_accuracy": m["accuracy"],
                    "masked_macro_f1": m["macro_f1"],
                    "masked_worst_class_recall": m["worst_class_recall"],
                    "unmasked_accuracy": u["accuracy"],
                    "unmasked_macro_f1": u["macro_f1"],
                    "pct_predicted_outside_shared": u["pct_predicted_outside_shared"],
                }
            )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    print(f"\nCompleted {len(rows)} cross-dataset evaluations in {time.perf_counter() - t0:.1f}s -> {out_dir / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
