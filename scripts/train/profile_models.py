"""Standardized per-stage latency and peak VRAM profiler for all WasteSense models.

Benchmark protocol highlights:
- Warm-up includes the exact softmax + argmax readback kernel (zero cold p99 spike)
- Supports ``model_key`` or ``model_key@img_size`` specs (e.g., ``eva02_base@224``
  alongside native ``eva02_base@448`` and ``dinov3_base@256``)
- Supports direct profiling from saved Fold-0 ``.pt`` checkpoints via ``--from-checkpoints``
- Logs sample image resolution, ``disk_decode_excluded=True``,
  ``param_scope="vision_encoder_plus_classifier_head"``, and full env/git versions.
"""

from __future__ import annotations

import argparse
import hashlib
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
import PIL
from PIL import Image
import timm
from timm.data import resolve_model_data_config
import torch
import torchvision
from torchvision.transforms import v2

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_registry import MODEL_REGISTRY, PRIMARY_SPLIT_REGIME
from run_experiment import build_transforms, configure_cuda_speed, get_git_commit

CHECKPOINT_RUN_DIR: dict[tuple[str, int], str] = {
    ("mobilenetv4", 256): "mobilenetv4_full_ft_r256_s42",
    ("convnextv2_base", 224): "convnextv2_base_full_ft_r224_s42",
    ("convnextv2_base_384", 384): "convnextv2_base_384_full_ft_r384_s42",
    ("vit_b16", 224): "vit_b16_full_ft_r224_s42",
    ("dinov3_base", 256): "dinov3_base_full_ft_r256_s42",
    ("siglip2_base", 256): "siglip2_base_full_ft_r256_s42",
    ("siglip2_base_384", 384): "siglip2_base_384_full_ft_r384_s42",
    ("siglip2_base_512", 512): "siglip2_base_512_full_ft_r512_s42",
    ("eva02_base", 224): "eva02_base_full_ft_r224_s42",
    ("eva02_base_448", 448): "eva02_base_448_full_ft_r448_s42",
}


def sha256_prefix(path: Path, n_chars: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def pct_stats(vals_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(vals_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


@torch.inference_mode()
def profile_single_model(
    model_key: str,
    sample_img: Image.Image,
    device: torch.device,
    warmup: int = 20,
    iters: int = 100,
    batch_throughput: int = 32,
    img_size_override: int | None = None,
    checkpoint_path: Path | None = None,
    run_b1: bool = True,
    run_b32: bool = True,
) -> dict[str, object]:
    spec = MODEL_REGISTRY[model_key]
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        img_size = int(ckpt.get("img_size", img_size_override or spec.native_img_size))
        timm_id = str(ckpt.get("timm_id", spec.timm_id))
        classes = list(ckpt["classes"])
        num_classes = len(classes)
        dataset_name = str(ckpt.get("dataset", ""))
        fold_idx = int(ckpt.get("fold", 0))
        ckpt_sha = sha256_prefix(checkpoint_path)
    else:
        ckpt = None
        img_size = img_size_override or spec.native_img_size
        timm_id = spec.timm_id
        num_classes = 6
        dataset_name = "synthetic_6class"
        fold_idx = -1
        ckpt_sha = ""

    amp_dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda" else None
    )

    create_kwargs: dict[str, object] = {"pretrained": False, "num_classes": num_classes}
    try:
        model = timm.create_model(timm_id, img_size=img_size, **create_kwargs)
    except TypeError:
        model = timm.create_model(timm_id, **create_kwargs)
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval().to(device)

    data_cfg = resolve_model_data_config(model)
    mean = tuple(float(v) for v in data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in data_cfg.get("std", (0.229, 0.224, 0.225)))
    _, eval_tf, _, _, _ = build_transforms(img_size, mean, std)

    total_params = int(sum(p.numel() for p in model.parameters()))

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    prep_ms, h2d_ms, fwd_ms, read_ms, tot_ms = [], [], [], [], []
    peak_vram_b1_mb = 0.0
    if run_b1:
        # Warm-up (batch=1) — includes exact softmax + argmax path (fixes W3 cold p99 spike)
        for _ in range(warmup):
            x = eval_tf(v2.functional.pil_to_tensor(sample_img)).unsqueeze(0).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                logits = model(x)
            _ = torch.softmax(logits.float(), dim=1).argmax(dim=1).item()
        sync()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        import gc
        was_gc = gc.isenabled()
        gc.disable()
        try:
            for _ in range(iters):
                t0 = time.perf_counter()
                x_cpu = eval_tf(v2.functional.pil_to_tensor(sample_img)).unsqueeze(0)
                t1 = time.perf_counter()

                sync()
                x_gpu = x_cpu.to(device, non_blocking=True)
                sync()
                t2 = time.perf_counter()

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    logits = model(x_gpu)
                sync()
                t3 = time.perf_counter()

                _ = torch.softmax(logits.float(), dim=1).argmax(dim=1).item()
                sync()
                t4 = time.perf_counter()

                prep_ms.append((t1 - t0) * 1000.0)
                h2d_ms.append((t2 - t1) * 1000.0)
                fwd_ms.append((t3 - t2) * 1000.0)
                read_ms.append((t4 - t3) * 1000.0)
                tot_ms.append((t4 - t0) * 1000.0)
        finally:
            if was_gc:
                gc.enable()

        peak_vram_b1_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    bs_used = batch_throughput
    batch_throughput_ips = 0.0
    peak_vram_batch_mb = 0.0
    while run_b32 and bs_used >= 1:
        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            x_b = torch.randn((bs_used, 3, img_size, img_size), device=device)
            for _ in range(5):
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    _ = model(x_b)
            sync()
            b_iters = 20
            tb0 = time.perf_counter()
            for _ in range(b_iters):
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    _ = model(x_b)
            sync()
            elapsed = time.perf_counter() - tb0
            batch_throughput_ips = round((bs_used * b_iters) / elapsed, 2)
            peak_vram_batch_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
            del x_b
            break
        except torch.cuda.OutOfMemoryError:
            bs_used //= 2

    del model, ckpt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mean_tot_s = (float(np.mean(tot_ms)) / 1000.0) if tot_ms else 1.0
    zero_stats = {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    label_suffix = f" ({img_size}px)" if img_size_override else ""
    record: dict[str, object] = {
        "model_key": model_key,
        "profile_id": f"{model_key}_r{img_size}",
        "display_name": f"{spec.display_name}{label_suffix}",
        "timm_id": timm_id,
        "family": spec.family,
        "param_scope": "vision_encoder_plus_classifier_head",
        "img_size": img_size,
        "num_classes": num_classes,
        "dataset": dataset_name,
        "fold": fold_idx,
        "total_params": total_params,
        "params_m": round(total_params / 1e6, 2),
        "precision": str(amp_dtype),
        "warmup_iters": warmup,
        "timed_iters": iters,
        "preprocess": pct_stats(prep_ms) if tot_ms else zero_stats,
        "h2d_transfer": pct_stats(h2d_ms) if tot_ms else zero_stats,
        "forward_inference": pct_stats(fwd_ms) if tot_ms else zero_stats,
        "prediction_readback": pct_stats(read_ms) if tot_ms else zero_stats,
        "total_end_to_end": pct_stats(tot_ms) if tot_ms else zero_stats,
        "throughput_b1_img_s": round(1.0 / max(mean_tot_s, 1e-9), 2) if tot_ms else 0.0,
        "peak_vram_b1_mb": peak_vram_b1_mb,
        "throughput_batch_size": bs_used,
        "throughput_batch_img_s": batch_throughput_ips,
        "peak_vram_batch_mb": peak_vram_batch_mb,
    }
    if checkpoint_path is not None:
        record["checkpoint_path"] = checkpoint_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        record["checkpoint_sha256"] = ckpt_sha
    return record


def parse_model_spec(raw: str) -> tuple[str, int | None]:
    if "@" in raw:
        k, r = raw.split("@", 1)
        return k, int(r)
    return raw, None


def main() -> None:
    default_specs = list(MODEL_REGISTRY.keys())
    parser = argparse.ArgumentParser(description="Profile all WasteSense saved checkpoints on local GPU.")
    parser.add_argument("--models", nargs="+", default=default_specs, help="Model keys or key@img_size (e.g. eva02_base@224).")
    parser.add_argument("--datasets", nargs="+", default=["trashnet", "realwaste", "mmorwad"], help="Datasets whose Fold-0 checkpoints are profiled.")
    parser.add_argument("--from-checkpoints", dest="from_checkpoints", action="store_true", default=True, help="Load actual saved Fold-0 .pt checkpoints (default).")
    parser.add_argument("--synthetic", dest="from_checkpoints", action="store_false", help="Profile uninitialized 6-class wrappers instead of saved .pt checkpoints.")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "profiles" / "local_rtx3060_profile.json")
    args = parser.parse_args()

    configure_cuda_speed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sample_candidates = sorted((REPO_ROOT / "trashnet" / "plastic").glob("*.jpg"))
    sample_img = Image.open(sample_candidates[0]).convert("RGB") if sample_candidates else Image.fromarray(
        np.random.randint(0, 255, (512, 384, 3), dtype=np.uint8)
    )

    dataset_profiles: dict[str, list[dict[str, object]]] = {}
    if args.from_checkpoints:
        # Phase 1: Batch-1 across all 30 saved checkpoints cleanly (no thermal contamination from Batch-32 loops)
        print("=== Phase 1: Batch-1 Latency (30 saved Fold-0 checkpoints) ===", flush=True)
        jobs: list[tuple[str, str, int | None, Path]] = []
        for ds in args.datasets:
            regime = PRIMARY_SPLIT_REGIME[ds]
            dataset_profiles[ds] = []
            for raw_spec in args.models:
                mkey, r_ov = parse_model_spec(raw_spec)
                r_eff = r_ov or MODEL_REGISTRY[mkey].native_img_size
                run_name = CHECKPOINT_RUN_DIR[(mkey, r_eff)]
                ckpt_path = REPO_ROOT / "results" / ds / regime / run_name / "fold_0" / "best_model.pt"
                if not ckpt_path.exists():
                    raise FileNotFoundError(f"Missing saved checkpoint: {ckpt_path}")
                rec = profile_single_model(
                    mkey, sample_img, device, warmup=args.warmup, iters=args.iters,
                    img_size_override=r_ov, checkpoint_path=ckpt_path, run_b1=True, run_b32=False,
                )
                dataset_profiles[ds].append(rec)
                jobs.append((ds, raw_spec, r_ov, ckpt_path))
                print(
                    f"[B1 {ds:9s}] {rec['display_name']:24s} (C={rec['num_classes']}) | "
                    f"prep={rec['preprocess']['median_ms']:5.2f}ms fwd={rec['forward_inference']['median_ms']:5.2f}ms "
                    f"tot={rec['total_end_to_end']['median_ms']:5.2f}ms (p95={rec['total_end_to_end']['p95_ms']:5.1f}ms) | "
                    f"VRAM(b1)={rec['peak_vram_b1_mb']:5.1f}MB",
                    flush=True,
                )

        print("\n=== Phase 2: Batch-32 GPU Throughput & Peak VRAM ===", flush=True)
        b32_lookup: dict[tuple[str, str], dict[str, object]] = {}
        for ds, raw_spec, r_ov, ckpt_path in jobs:
            mkey, _ = parse_model_spec(raw_spec)
            rec_b32 = profile_single_model(
                mkey, sample_img, device, warmup=args.warmup, iters=args.iters,
                img_size_override=r_ov, checkpoint_path=ckpt_path, run_b1=False, run_b32=True,
            )
            b32_lookup[(ds, str(rec_b32["profile_id"]))] = rec_b32
            print(
                f"[B32 {ds:9s}] {rec_b32['display_name']:24s} (C={rec_b32['num_classes']}) | "
                f"b32={rec_b32['throughput_batch_img_s']:6.1f} img/s | VRAM(b32)={rec_b32['peak_vram_batch_mb']:6.1f}MB",
                flush=True,
            )

        for ds, recs in dataset_profiles.items():
            for rec in recs:
                b = b32_lookup[(ds, str(rec["profile_id"]))]
                rec["throughput_batch_size"] = b["throughput_batch_size"]
                rec["throughput_batch_img_s"] = b["throughput_batch_img_s"]
                rec["peak_vram_batch_mb"] = b["peak_vram_batch_mb"]

        primary_ds = "trashnet" if "trashnet" in dataset_profiles else args.datasets[0]
        records = dataset_profiles[primary_ds]
        # Summarize cross-dataset variance across saved 5/6/9-class heads
        by_ds = {ds: {r["profile_id"]: r for r in recs} for ds, recs in dataset_profiles.items()}
        fwd_diffs, b32_diffs, e2e_diffs = [], [], []
        if len(by_ds) >= 2:
            pids = list(next(iter(by_ds.values())).keys())
            for pid in pids:
                fwds = [by_ds[ds][pid]["forward_inference"]["median_ms"] for ds in dataset_profiles]
                e2es = [by_ds[ds][pid]["total_end_to_end"]["median_ms"] for ds in dataset_profiles]
                b32s = [by_ds[ds][pid]["throughput_batch_img_s"] for ds in dataset_profiles]
                fwd_diffs.append(max(fwds) - min(fwds))
                e2e_diffs.append(max(e2es) - min(e2es))
                b32_diffs.append(max(b32s) - min(b32s))
        cross_head_summary = {
            "datasets_compared": list(dataset_profiles.keys()),
            "checkpoints_profiled": sum(len(v) for v in dataset_profiles.values()),
            "max_fwd_median_spread_ms": round(max(fwd_diffs), 3) if fwd_diffs else 0.0,
            "mean_fwd_median_spread_ms": round(float(np.mean(fwd_diffs)), 3) if fwd_diffs else 0.0,
            "max_e2e_median_spread_ms": round(max(e2e_diffs), 3) if e2e_diffs else 0.0,
            "max_batch32_spread_img_s": round(max(b32_diffs), 2) if b32_diffs else 0.0,
        }
    else:
        records = []
        for raw_spec in args.models:
            mkey, r_ov = parse_model_spec(raw_spec)
            print(f"Profiling {raw_spec}...", flush=True)
            rec = profile_single_model(mkey, sample_img, device, warmup=args.warmup, iters=args.iters, img_size_override=r_ov)
            records.append(rec)
            print(
                f"  {rec['display_name']:32s} | {rec['params_m']:5.2f}M | {rec['img_size']}px | "
                f"fwd={rec['forward_inference']['median_ms']:6.2f}ms | "
                f"tot={rec['total_end_to_end']['median_ms']:6.2f}ms (p95={rec['total_end_to_end']['p95_ms']:6.2f}ms, p99={rec['total_end_to_end']['p99_ms']:6.2f}ms) | "
                f"VRAM(b1)={rec['peak_vram_b1_mb']:6.1f}MB | b{rec['throughput_batch_size']}={rec['throughput_batch_img_s']:6.1f} img/s",
                flush=True,
            )
        cross_head_summary = {"loaded_trained_checkpoints": False}

    payload = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "protocol_notes": {
            "sample_image_size_wh": list(sample_img.size),
            "disk_decode_excluded": True,
            "in_memory_pil_input": True,
            "cuda_synchronized": True,
            "loaded_trained_checkpoints": bool(args.from_checkpoints),
            "checkpoints_profiled": sum(len(v) for v in dataset_profiles.values()) if args.from_checkpoints else len(records),
            "param_scope": "vision_encoder_plus_classifier_head (excludes any detached text tower such as SigLIP 2 text encoder)",
        },
        "environment": {
            "git_commit": get_git_commit(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "timm": timm.__version__,
            "pillow": PIL.__version__,
            "cuda": torch.version.cuda,
        },
        "profiles": records,
        "dataset_profiles": dataset_profiles,
        "cross_dataset_head_check": cross_head_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved profile -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
