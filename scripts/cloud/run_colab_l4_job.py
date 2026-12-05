"""End-to-end Google Colab CLI L4 orchestrator for WasteSense.

Provisions an isolated Colab L4 session (using its own ``--config`` file so
multiple sessions run safely in parallel), uploads the dataset zip, clones
``WhoCares258/WasteSense``, runs ``scripts/train/run_suite.py`` with RAM caching,
archives results + fp16 checkpoints into a single tar.gz, downloads and extracts
them cleanly into local ``results/``, and ALWAYS stops the Colab VM in a
``finally`` block so zero idle compute units are wasted.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
COLAB_EXE = REPO_ROOT / ".venv" / "Scripts" / "colab.exe"
REPO_URL = "https://github.com/WhoCares258/WasteSense.git"


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a WasteSense training suite on an ephemeral Colab L4 VM.")
    parser.add_argument("--session", required=True, help="Unique Colab session name (e.g. ws-trashnet).")
    parser.add_argument("--dataset", required=True, choices=["trashnet", "realwaste", "mmorwad"])
    parser.add_argument("--dataset-zip", type=Path, required=True, help="Local path to STORED dataset zip.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--regime", default=None)
    parser.add_argument("--ft-mode", default="full_ft", choices=["full_ft", "two_stage", "frozen_head"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr-warmup-epochs", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--gpu", default="L4", choices=["T4", "L4", "A100", "H100"])
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / ".colab_sessions")
    parser.add_argument("--no-save-checkpoint", action="store_true")
    parser.add_argument("--run-tag", default=None)
    args = parser.parse_args()

    if not args.dataset_zip.exists():
        raise FileNotFoundError(f"Dataset zip not found: {args.dataset_zip}")

    args.config_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = args.config_dir / f"{args.session}.json"
    colab_base = [str(COLAB_EXE), "--config", str(cfg_path)]

    t0 = time.perf_counter()
    print(f"=== [{args.session}] Provisioning Colab {args.gpu} VM ===", flush=True)
    run_cmd([*colab_base, "new", "-s", args.session, "--gpu", args.gpu])

    try:
        # 1. Upload dataset zip directly to /content/<zip_name>
        remote_zip = f"/content/{args.dataset_zip.name}"
        print(f"=== [{args.session}] Uploading {args.dataset_zip.name} ===", flush=True)
        run_cmd([*colab_base, "upload", "-s", args.session, str(args.dataset_zip), remote_zip])

        # 2. Build remote Python driver script (clones repo, installs deps, unzips, runs run_suite.py, packs tar)
        suite_args = [
            "python3", "-u", "scripts/train/run_suite.py",
            "--dataset", args.dataset,
            "--models", *args.models,
            "--folds", *[str(f) for f in args.folds],
            "--ft-mode", args.ft_mode,
            "--epochs", str(args.epochs),
            "--lr-warmup-epochs", str(args.lr_warmup_epochs),
            "--seeds", *[str(s) for s in args.seeds],
            "--cache-images-ram",
            "--output-dir", "/content/WasteSense/results",
        ]
        if args.regime:
            suite_args.extend(["--regime", args.regime])
        if args.img_size:
            suite_args.extend(["--img-size", str(args.img_size)])
        if args.no_save_checkpoint:
            suite_args.append("--no-save-checkpoint")
        if args.run_tag:
            suite_args.extend(["--run-tag", args.run_tag])

        remote_tar = f"/content/{args.session}_results.tar"
        driver_code = f"""
import os, subprocess, tarfile, zipfile
from pathlib import Path

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

repo = Path("/content/WasteSense")
if not repo.exists():
    subprocess.run(["git", "clone", "--depth", "1", {REPO_URL!r}, str(repo)], check=True)
else:
    subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)

print("[remote] Installing requirements...", flush=True)
subprocess.run(["pip", "install", "-q", "-r", str(repo / "requirements.txt"), "hf_xet"], check=True)

print("[remote] Extracting dataset zip...", flush=True)
with zipfile.ZipFile({remote_zip!r}, "r") as zf:
    zf.extractall(repo)

subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=False)

cmd = {suite_args!r}
print("[remote] Launching:", " ".join(cmd), flush=True)
subprocess.run(cmd, cwd=str(repo), check=True)

res_root = repo / "results" / {args.dataset!r}
print("[remote] Archiving results (uncompressed tar for fast transfer)...", flush=True)
with tarfile.open({remote_tar!r}, "w") as tf:
    tf.add(res_root, arcname={args.dataset!r})
size_mb = Path({remote_tar!r}).stat().st_size / (1024 ** 2)
print(f"[remote] Archive ready: {remote_tar} ({{size_mb:.1f}} MB)", flush=True)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(driver_code)
            driver_path = Path(tmp.name)

        try:
            print(f"=== [{args.session}] Executing remote training suite ===", flush=True)
            run_cmd([*colab_base, "exec", "-s", args.session, "-f", str(driver_path)])
        finally:
            driver_path.unlink(missing_ok=True)

        # 3. Download results archive and extract cleanly into local results/
        local_tar = args.config_dir / f"{args.session}_results.tar"
        print(f"=== [{args.session}] Downloading results + checkpoints locally ===", flush=True)
        run_cmd([*colab_base, "download", "-s", args.session, remote_tar, str(local_tar)])

        results_dir = REPO_ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(local_tar, "r") as tf:
            tf.extractall(results_dir)
        local_tar.unlink(missing_ok=True)
        print(f"=== [{args.session}] Extracted all results & checkpoints into {results_dir / args.dataset} in {(time.perf_counter() - t0)/60:.1f} min ===", flush=True)

    finally:
        print(f"=== [{args.session}] Stopping Colab VM (zero idle billing) ===", flush=True)
        subprocess.run([*colab_base, "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
