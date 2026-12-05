"""Standardized per-stage latency and peak VRAM profiler for all WasteSense models.

Addresses Prof. Jhanjhi's Section III-G protocol (#21) and Audit W3/B5/B6:
- Warm-up includes the exact softmax + argmax readback kernel (zero cold p99 spike)
- Supports ``model_key`` or ``model_key@img_size`` specs (e.g., ``eva02_base@224``
  alongside native ``eva02_base@448`` and ``dinov3_base@256``)
- Logs sample image resolution, ``disk_decode_excluded=True``,
  ``param_scope="vision_encoder_plus_classifier_head"``, and full env/git versions.
"""

from __future__ import annotations

import argparse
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

from model_registry import MODEL_REGISTRY
from run_experiment import build_transforms, configure_cuda_speed, get_git_commit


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
) -> dict[str, object]:
    spec = MODEL_REGISTRY[model_key]
    img_size = img_size_override or spec.native_img_size
    amp_dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda" else None
    )

    create_kwargs: dict[str, object] = {"pretrained": False, "num_classes": 6}
    try:
        model = timm.create_model(spec.timm_id, img_size=img_size, **create_kwargs)
    except TypeError:
        model = timm.create_model(spec.timm_id, **create_kwargs)
    model.eval().to(device)

    data_cfg = resolve_model_data_config(model)
    mean = tuple(float(v) for v in data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in data_cfg.get("std", (0.229, 0.224, 0.225)))
    _, eval_tf, _, _, _ = build_transforms(img_size, mean, std)

    total_params = int(sum(p.numel() for p in model.parameters()))

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Warm-up (batch=1) — includes exact softmax + argmax path (fixes W3 cold p99 spike)
    for _ in range(warmup):
        x = eval_tf(v2.functional.pil_to_tensor(sample_img)).unsqueeze(0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(x)
        _ = torch.softmax(logits.float(), dim=1).argmax(dim=1).item()
    sync()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    prep_ms, h2d_ms, fwd_ms, read_ms, tot_ms = [], [], [], [], []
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

    peak_vram_b1_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    bs_used = batch_throughput
    batch_throughput_ips = 0.0
    peak_vram_batch_mb = 0.0
    while bs_used >= 1:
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

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mean_tot_s = float(np.mean(tot_ms)) / 1000.0
    label_suffix = f" ({img_size}px)" if img_size_override else ""
    return {
        "model_key": model_key,
        "profile_id": f"{model_key}_r{img_size}",
        "display_name": f"{spec.display_name}{label_suffix}",
        "timm_id": spec.timm_id,
        "family": spec.family,
        "param_scope": "vision_encoder_plus_classifier_head",
        "img_size": img_size,
        "total_params": total_params,
        "params_m": round(total_params / 1e6, 2),
        "precision": str(amp_dtype),
        "warmup_iters": warmup,
        "timed_iters": iters,
        "preprocess": pct_stats(prep_ms),
        "h2d_transfer": pct_stats(h2d_ms),
        "forward_inference": pct_stats(fwd_ms),
        "prediction_readback": pct_stats(read_ms),
        "total_end_to_end": pct_stats(tot_ms),
        "throughput_b1_img_s": round(1.0 / max(mean_tot_s, 1e-9), 2),
        "peak_vram_b1_mb": peak_vram_b1_mb,
        "throughput_batch_size": bs_used,
        "throughput_batch_img_s": batch_throughput_ips,
        "peak_vram_batch_mb": peak_vram_batch_mb,
    }


def parse_model_spec(raw: str) -> tuple[str, int | None]:
    if "@" in raw:
        k, r = raw.split("@", 1)
        return k, int(r)
    return raw, None


def main() -> None:
    default_specs = [*MODEL_REGISTRY.keys(), "eva02_base@224"]
    parser = argparse.ArgumentParser(description="Profile all WasteSense models (plus EVA-02@224) on local GPU.")
    parser.add_argument("--models", nargs="+", default=default_specs, help="Model keys or key@img_size (e.g. eva02_base@224).")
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

    payload = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "protocol_notes": {
            "sample_image_size_wh": list(sample_img.size),
            "disk_decode_excluded": True,
            "in_memory_pil_input": True,
            "cuda_synchronized": True,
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
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved profile -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
