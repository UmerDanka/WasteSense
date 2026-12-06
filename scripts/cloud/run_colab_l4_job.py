"""End-to-end Google Colab CLI L4 orchestrator for WasteSense.

Features:
- Isolated ``--config`` file per session so sessions never collide.
- Prevents Windows idle sleep while running (restored automatically in ``finally``).
- Prints the live Colab browser URL (``colab url``) right after provisioning.
- Fast dataset staging on the Colab VM:
  - ``--dataset-source uci_realwaste``: downloads RealWaste directly from UCI (~5s).
  - ``--dataset-source zenodo_mmorwad``: downloads MMoRWaD directly from Zenodo (~10s).
  - ``--dataset-zip <path>``: chunked upload (24 MB parts, SHA-256 verified).
- Verifies 100% of split manifest image paths exist on the VM before training starts.
- Streams every single epoch of ``run_suite.py`` live over IPython iopub (via Popen).
- Per-fold incremental chunked download (24 MB parts, 3x retry, SHA-256 verified) of
  ``metrics.json``, ``test_predictions.csv``, and fp16 ``best_model.pt`` checkpoints directly
  into local ``results/``, then cleans remote artifacts so disk stays lean.
- Automatically skips folds already completed locally (safe to resume at any point).
- ALWAYS runs ``colab stop`` in a ``finally`` block so zero idle compute units are wasted.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))
from model_registry import MODEL_REGISTRY, PRIMARY_SPLIT_REGIME  # noqa: E402

COLAB_EXE = REPO_ROOT / ".venv" / "Scripts" / "colab.exe"
REPO_URL = "https://github.com/WhoCares258/WasteSense.git"
CHUNK_BYTES = 24 * 1024 * 1024  # 24 MB (~32 MB base64 JSON — safely under Jupyter proxy limit)

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_windows_keep_awake(enable: bool) -> None:
    if platform.system() != "Windows":
        return
    try:
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def run_cmd(cmd: list[str], check: bool = True, retries: int = 1, retry_sleep: float = 5.0) -> int:
    for attempt in range(1, retries + 1):
        print(f"[cmd] {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        conn_lost = False
        for line in proc.stdout:
            print(line, end="", flush=True)
            if "RuntimeError: Connection was lost." in line:
                conn_lost = True
                # google-colab-cli leaves a non-daemon websocket thread hanging after this error;
                # terminate immediately so retry logic runs instead of hanging indefinitely.
                proc.kill()
                break
        rc = proc.wait()
        if rc == 0 and not conn_lost:
            return 0
        if attempt < retries:
            print(f"[warn] Command failed (exit {rc}, conn_lost={conn_lost}), retry {attempt}/{retries - 1} in {retry_sleep:.0f}s...", flush=True)
            time.sleep(retry_sleep)
        elif check:
            raise subprocess.CalledProcessError(rc if rc != 0 else 1, cmd)
    return 1


def exec_remote_python(colab_base: list[str], session: str, code: str, retries: int = 3) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        script_path = Path(tmp.name)
    try:
        run_cmd([*colab_base, "exec", "-s", session, "--timeout", "0", "-f", str(script_path)], check=True, retries=retries, retry_sleep=10.0)
    finally:
        script_path.unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def chunked_upload(colab_base: list[str], session: str, local_file: Path, remote_dest: str, work_dir: Path) -> None:
    total_size = local_file.stat().st_size
    expected_sha = sha256_file(local_file)
    num_parts = (total_size + CHUNK_BYTES - 1) // CHUNK_BYTES
    print(f"=== [{session}] Chunked upload: {local_file.name} ({total_size / 1e6:.1f} MB in {num_parts} parts) ===", flush=True)

    part_dir = work_dir / f"{session}_up_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    remote_parts: list[str] = []

    try:
        with open(local_file, "rb") as src:
            for idx in range(num_parts):
                data = src.read(CHUNK_BYTES)
                part_name = f"{session}_up_{idx:04d}.part"
                local_part = part_dir / part_name
                local_part.write_bytes(data)
                remote_part = f"/content/{part_name}"
                run_cmd([*colab_base, "upload", "-s", session, str(local_part), remote_part], check=True, retries=3)
                local_part.unlink(missing_ok=True)
                remote_parts.append(remote_part)
                if (idx + 1) % 10 == 0 or (idx + 1) == num_parts:
                    print(f"  [{session}] uploaded {idx + 1}/{num_parts} parts", flush=True)

        reassemble_code = f"""
import hashlib
from pathlib import Path

parts = {remote_parts!r}
dest = Path({remote_dest!r})
h = hashlib.sha256()
with open(dest, "wb") as out:
    for p in parts:
        pp = Path(p)
        data = pp.read_bytes()
        h.update(data)
        out.write(data)
        pp.unlink()

got = h.hexdigest()
assert got == {expected_sha!r}, f"Upload SHA-256 mismatch: {{got}} != {expected_sha!r}"
print(f"[remote] Reassembled {{dest}} ({{dest.stat().st_size / 1e6:.1f}} MB), SHA-256 verified.", flush=True)
"""
        exec_remote_python(colab_base, session, reassemble_code)
    finally:
        for f in part_dir.glob("*"):
            f.unlink(missing_ok=True)
        if part_dir.exists():
            part_dir.rmdir()


def chunked_download_and_extract(
    colab_base: list[str],
    session: str,
    remote_rel_dirs: list[str],
    tag: str,
    work_dir: Path,
    local_results_root: Path,
) -> None:
    """Tar remote result subdirs, split into 24 MB chunks, download, verify SHA-256, extract."""
    manifest_remote = f"/content/dl_{tag}_manifest.json"
    pack_code = f"""
import hashlib, json, tarfile
from pathlib import Path

repo = Path("/content/WasteSense")
res_root = repo / "results"
rel_dirs = {remote_rel_dirs!r}
tar_path = Path(f"/content/dl_{tag}.tar")

with tarfile.open(tar_path, "w") as tf:
    for rel in rel_dirs:
        full = res_root / rel
        if full.exists():
            tf.add(full, arcname=rel)

h = hashlib.sha256()
parts = []
chunk_size = {CHUNK_BYTES}
with open(tar_path, "rb") as src:
    idx = 0
    while True:
        chunk = src.read(chunk_size)
        if not chunk:
            break
        h.update(chunk)
        part_path = f"/content/dl_{tag}_{{idx:04d}}.part"
        Path(part_path).write_bytes(chunk)
        parts.append(part_path)
        idx += 1

tar_size = tar_path.stat().st_size
tar_path.unlink()

manifest = {{"sha256": h.hexdigest(), "size": tar_size, "parts": parts}}
Path({manifest_remote!r}).write_text(json.dumps(manifest), encoding="utf-8")
print(f"[remote] Packed {{tar_size / 1e6:.1f}} MB into {{len(parts)}} parts for {tag}.", flush=True)
"""
    exec_remote_python(colab_base, session, pack_code)

    dl_dir = work_dir / f"{session}_dl_{tag}"
    dl_dir.mkdir(parents=True, exist_ok=True)
    local_manifest = dl_dir / "manifest.json"
    local_tar = dl_dir / f"dl_{tag}.tar"

    try:
        run_cmd([*colab_base, "download", "-s", session, manifest_remote, str(local_manifest)], check=True, retries=3)
        manifest = json.loads(local_manifest.read_text(encoding="utf-8"))
        parts: list[str] = manifest["parts"]
        expected_sha: str = manifest["sha256"]
        total_mb = manifest["size"] / 1e6
        print(f"=== [{session}] Downloading {tag}: {total_mb:.1f} MB ({len(parts)} parts) ===", flush=True)

        h = hashlib.sha256()
        with open(local_tar, "wb") as out:
            for idx, remote_part in enumerate(parts):
                local_part = dl_dir / f"part_{idx:04d}.bin"
                run_cmd([*colab_base, "download", "-s", session, remote_part, str(local_part)], check=True, retries=3)
                data = local_part.read_bytes()
                h.update(data)
                out.write(data)
                local_part.unlink(missing_ok=True)

        got_sha = h.hexdigest()
        if got_sha != expected_sha:
            raise RuntimeError(f"Download SHA-256 mismatch for {tag}: {got_sha} != {expected_sha}")

        local_results_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(local_tar, "r") as tf:
            tf.extractall(local_results_root, filter="data")
        print(f"=== [{session}] Verified & extracted {tag} into {local_results_root} ===", flush=True)

        # Clean remote parts and checkpoints to keep VM disk lean
        cleanup_code = f"""
import shutil
from pathlib import Path

for p in {parts!r} + [{manifest_remote!r}]:
    Path(p).unlink(missing_ok=True)
for rel in {remote_rel_dirs!r}:
    full = Path("/content/WasteSense/results") / rel
    if full.exists():
        shutil.rmtree(full, ignore_errors=True)
print("[remote] Cleaned downloaded artifacts for {tag}.", flush=True)
"""
        exec_remote_python(colab_base, session, cleanup_code)
    finally:
        for f in dl_dir.glob("*"):
            f.unlink(missing_ok=True)
        if dl_dir.exists():
            dl_dir.rmdir()


def is_fold_done_locally(
    dataset: str,
    regime: str,
    model: str,
    fold: int,
    seed: int,
    ft_mode: str,
    img_size: int | None,
    run_tag: str | None,
    require_ckpt: bool,
) -> tuple[bool, str]:
    """Mirror run_experiment.py's exact output folder naming to check if a run is already saved locally."""
    spec = MODEL_REGISTRY[model]
    resolved_img = img_size or spec.native_img_size
    run_name = f"{model}_{ft_mode}_r{resolved_img}_s{seed}"
    if run_tag:
        run_name = f"{run_name}_{run_tag}"
    rel_dir = f"{dataset}/{regime}/{run_name}/fold_{fold}"
    local_dir = REPO_ROOT / "results" / rel_dir
    has_metrics = (local_dir / "metrics.json").exists() and (local_dir / "test_predictions.csv").exists()
    has_ckpt = (not require_ckpt) or (local_dir / "best_model.pt").exists()
    return (has_metrics and has_ckpt), rel_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a WasteSense training suite on an ephemeral Colab L4 VM.")
    parser.add_argument("--session", required=True, help="Unique Colab session name (e.g. ws-realwaste).")
    parser.add_argument("--dataset", required=True, choices=["trashnet", "realwaste", "mmorwad"])
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--dataset-source", choices=["uci_realwaste", "zenodo_mmorwad", "hf_trashnet"],
                           help="Download official dataset directly on the Colab VM.")
    src_group.add_argument("--dataset-zip", type=Path,
                           help="Local dataset zip to chunk-upload to the Colab VM.")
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

    regime = args.regime or PRIMARY_SPLIT_REGIME[args.dataset]
    if args.dataset_zip and not args.dataset_zip.exists():
        raise FileNotFoundError(f"Dataset zip not found: {args.dataset_zip}")

    # Collect pending (model, fold, seed, rel_dir) tasks
    pending_jobs: list[tuple[str, int, int, str]] = []
    for model in args.models:
        for seed in args.seeds:
            for fold in args.folds:
                done, rel_dir = is_fold_done_locally(
                    args.dataset, regime, model, fold, seed, args.ft_mode,
                    args.img_size, args.run_tag, require_ckpt=not args.no_save_checkpoint
                )
                if not done:
                    pending_jobs.append((model, fold, seed, rel_dir))

    if not pending_jobs:
        print(f"=== [{args.session}] All requested runs already exist locally. Skipping VM allocation! ===", flush=True)
        return

    args.config_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = args.config_dir / f"{args.session}.json"
    colab_base = [str(COLAB_EXE), "--config", str(cfg_path)]

    t0 = time.perf_counter()
    set_windows_keep_awake(True)
    print(f"=== [{args.session}] Provisioning Colab {args.gpu} VM ({len(pending_jobs)} folds pending) ===", flush=True)
    try:
        run_cmd([*colab_base, "new", "-s", args.session, "--gpu", args.gpu], check=True, retries=30, retry_sleep=60.0)
        # Print browser URL so user can inspect the live VM if desired
        run_cmd([*colab_base, "url", "-s", args.session], check=False)

        # 1. Setup repo + install deps + stage dataset
        if args.dataset_zip:
            remote_zip = f"/content/{args.dataset_zip.name}"
            chunked_upload(colab_base, args.session, args.dataset_zip, remote_zip, args.config_dir)
            stage_code = f"""
import zipfile
print("[remote] Extracting uploaded dataset zip...", flush=True)
with zipfile.ZipFile({remote_zip!r}, "r") as zf:
    zf.extractall(repo)
Path({remote_zip!r}).unlink(missing_ok=True)
"""
        elif args.dataset_source == "uci_realwaste":
            stage_code = """
import shutil, zipfile
uci_zip = Path("/content/realwaste_uci.zip")
print("[remote] Downloading RealWaste directly from UCI ML Repository...", flush=True)
subprocess.run(["curl", "-fSL", "--retry", "5", "--retry-delay", "5", "--retry-all-errors", "https://archive.ics.uci.edu/static/public/908/realwaste.zip", "-o", str(uci_zip)], check=True)
extract_tmp = Path("/content/rw_extract")
extract_tmp.mkdir(exist_ok=True)
with zipfile.ZipFile(uci_zip, "r") as zf:
    zf.extractall(extract_tmp)
uci_zip.unlink(missing_ok=True)
candidates = [p for p in extract_tmp.rglob("Cardboard") if p.is_dir()]
assert candidates, "Could not locate RealWaste class directories inside UCI zip"
rw_src = candidates[0].parent
rw_dst = repo / "RealWaste"
if rw_dst.exists():
    shutil.rmtree(rw_dst)
shutil.move(str(rw_src), str(rw_dst))
shutil.rmtree(extract_tmp, ignore_errors=True)
print(f"[remote] Staged RealWaste at {rw_dst}", flush=True)
"""
        elif args.dataset_source == "zenodo_mmorwad":
            stage_code = """
import zipfile
mm_dir = repo / "MMoRWaD"
mm_dir.mkdir(parents=True, exist_ok=True)
print("[remote] Downloading MMoRWaD color_img.zip + dataset.csv from Zenodo...", flush=True)
z_zip = Path("/content/mmorwad_color_img.zip")
subprocess.run(["curl", "-fSL", "--retry", "5", "--retry-delay", "5", "--retry-all-errors", "https://zenodo.org/records/18364275/files/color_img.zip?download=1", "-o", str(z_zip)], check=True)
subprocess.run(["curl", "-fSL", "--retry", "5", "--retry-delay", "5", "--retry-all-errors", "https://zenodo.org/records/18364275/files/dataset.csv?download=1", "-o", str(mm_dir / "dataset.csv")], check=True)
color_dir = mm_dir / "color_img"
color_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(z_zip, "r") as zf:
    zf.extractall(color_dir)
z_zip.unlink(missing_ok=True)
if not (color_dir / "color_img").exists():
    inner = color_dir / "color_img"
    inner.mkdir(exist_ok=True)
    for png in list(color_dir.glob("*.png")):
        png.rename(inner / png.name)
print(f"[remote] Staged MMoRWaD at {mm_dir}", flush=True)
"""
        elif args.dataset_source == "hf_trashnet":
            stage_code = """
import shutil, zipfile
tn_zip = Path("/content/trashnet_original.zip")
print("[remote] Downloading TrashNet dataset-original.zip directly from Hugging Face...", flush=True)
subprocess.run(["curl", "-fSL", "--retry", "5", "--retry-delay", "5", "--retry-all-errors", "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-original.zip", "-o", str(tn_zip)], check=True)
extract_tmp = Path("/content/tn_extract")
extract_tmp.mkdir(exist_ok=True)
with zipfile.ZipFile(tn_zip, "r") as zf:
    zf.extractall(extract_tmp)
tn_zip.unlink(missing_ok=True)
candidates = [p for p in extract_tmp.rglob("cardboard") if p.is_dir() and "__MACOSX" not in str(p)]
assert candidates, "Could not locate TrashNet class directories inside dataset-original.zip"
tn_src = candidates[0].parent
tn_dst = repo / "trashnet"
if tn_dst.exists():
    shutil.rmtree(tn_dst)
shutil.move(str(tn_src), str(tn_dst))
shutil.rmtree(extract_tmp, ignore_errors=True)
print(f"[remote] Staged TrashNet at {tn_dst}", flush=True)
"""
        else:
            raise ValueError("No dataset source provided.")

        setup_script = f"""
import csv, os, subprocess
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

{stage_code}

split_csv = repo / "splits" / {args.dataset!r} / {regime!r} / "fold_0.csv"
with open(split_csv, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
missing = [r["path"] for r in rows if not (repo / r["path"]).exists()]
assert not missing, f"Missing {{len(missing)}}/{{len(rows)}} images! First 5: {{missing[:5]}}"
print(f"[remote] Verified 100% of {{len(rows)}} images in {{split_csv.relative_to(repo)}}!", flush=True)
gpu_info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
print(f"[remote] GPU: {{gpu_info}}", flush=True)
"""
        print(f"=== [{args.session}] Setting up environment & dataset ===", flush=True)
        exec_remote_python(colab_base, args.session, setup_script)

        # 2. Run one fold at a time, streaming EVERY line live, and immediately sync each fold locally!
        for idx, (model, fold, seed, rel_dir) in enumerate(pending_jobs, start=1):
            suite_args = [
                "python3", "-u", "scripts/train/run_suite.py",
                "--dataset", args.dataset,
                "--regime", regime,
                "--models", model,
                "--folds", str(fold),
                "--ft-mode", args.ft_mode,
                "--epochs", str(args.epochs),
                "--lr-warmup-epochs", str(args.lr_warmup_epochs),
                "--seeds", str(seed),
                "--cache-images-ram",
                "--output-dir", "/content/WasteSense/results",
            ]
            if args.img_size:
                suite_args.extend(["--img-size", str(args.img_size)])
            if args.no_save_checkpoint:
                suite_args.append("--no-save-checkpoint")
            if args.run_tag:
                suite_args.extend(["--run-tag", args.run_tag])

            train_script = f"""
import os, subprocess, sys
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
cmd = {suite_args!r}
print("[remote] Launching:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, cwd="/content/WasteSense", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    sys.exit(rc)
"""
            print(f"=== [{args.session}] ({idx}/{len(pending_jobs)}) Training {model} fold={fold} seed={seed} ===", flush=True)
            exec_remote_python(colab_base, args.session, train_script)

            tag = f"{args.dataset}_{model}_f{fold}_s{seed}"
            chunked_download_and_extract(
                colab_base=colab_base,
                session=args.session,
                remote_rel_dirs=[rel_dir],
                tag=tag,
                work_dir=args.config_dir,
                local_results_root=REPO_ROOT / "results",
            )

        print(f"=== [{args.session}] ALL {len(pending_jobs)} FOLDS COMPLETE & SAVED LOCALLY in {(time.perf_counter() - t0)/60:.1f} min ===", flush=True)

    finally:
        set_windows_keep_awake(False)
        print(f"=== [{args.session}] Stopping Colab VM (zero idle billing) ===", flush=True)
        subprocess.run([*colab_base, "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
