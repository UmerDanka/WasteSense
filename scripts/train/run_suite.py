"""Shared-RAM-cache multi-model / multi-fold suite runner for WasteSense.

Delegates directly to ``run_experiment.run_fold()`` (single source of truth,
zero code drift) while caching raw compressed dataset image bytes ONCE in RAM
(~200-400 MB) across every model, seed, and fold in the sweep.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_registry import MODEL_REGISTRY, PRIMARY_SPLIT_REGIME
from run_experiment import preload_raw_bytes, run_fold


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
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--effective-batch-size", type=int, default=32)
    parser.add_argument("--ft-lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--cache-images-ram", action="store_true")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--sync-dir", type=Path, default=None)
    parser.add_argument("--no-save-checkpoint", action="store_true", help="Disable saving fp16 best_model.pt per fold.")
    parser.add_argument("--no-fp16-checkpoint", action="store_true", help="Save full fp32 checkpoints instead of fp16.")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--run-tag", default=None)
    args = parser.parse_args()

    regime = args.regime or PRIMARY_SPLIT_REGIME[args.dataset]
    raw_cache = None
    cache_sec = 0.0
    if args.cache_images_ram:
        t0 = time.perf_counter()
        sample_df = pd.read_csv(REPO_ROOT / "splits" / args.dataset / regime / "fold_0.csv")
        raw_cache = preload_raw_bytes(sample_df["path"].astype(str).unique().tolist(), args.data_root)
        cache_sec = time.perf_counter() - t0
        mb = sum(len(b) for b in raw_cache.values()) / (1024 ** 2)
        print(f"[Suite] Shared RAM cache loaded {len(raw_cache)} raw image files ({mb:.1f} MB) in {cache_sec:.2f}s", flush=True)

    for model_key in args.models:
        for seed in args.seeds:
            for fold in args.folds:
                run_fold(
                    dataset=args.dataset,
                    model_key=model_key,
                    fold=fold,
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
                    seed=seed,
                    num_workers_override=args.num_workers,
                    raw_cache=raw_cache,
                    ram_cache_sec=cache_sec,
                    data_root=args.data_root,
                    output_dir=args.output_dir,
                    sync_dir=args.sync_dir,
                    save_checkpoint=not args.no_save_checkpoint,
                    checkpoint_fp16=not args.no_fp16_checkpoint,
                    skip_existing=not args.no_skip_existing,
                    run_tag=args.run_tag,
                )


if __name__ == "__main__":
    main()
