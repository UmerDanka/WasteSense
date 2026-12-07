"""Bulletproof detached Google Colab CLI L4 orchestrator for WasteSense (Option A+).

Key upgrades over naive synchronous execution:
1. Detached ``nohup`` training on the Colab L4 VM:
   - Loads the dataset RAM cache ONCE for the entire multi-model / multi-fold suite.
   - 100% immune to transient ``colab exec`` WebSocket disconnects: training on the VM
     keeps running uninterrupted even if the local CLI reconnects.
2. Overlapped live sync (0% GPU idle time during downloads):
   - Polls ``/content/train.log`` every 45s to stream new epoch output live.
   - Immediately tars & downloads any newly completed fold (24 MB SHA-256-verified
     chunks) into local ``results/`` WHILE the L4 GPU trains the next fold in parallel.
3. Fast direct dataset staging (UCI RealWaste, Zenodo MMoRWaD, HF TrashNet) with
   ``curl --retry 5`` and 100% split-manifest image verification.
4. ``--attach`` mode to reattach to an already-running Colab session if the local
   controller is ever interrupted.
5. Prevents Windows idle sleep while running and ALWAYS terminates the Colab VM
   once training finishes and all folds are verified locally.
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


def run_cmd(
    cmd: list[str],
    check: bool = True,
    retries: int = 1,
    retry_sleep: float = 5.0,
    capture: bool = False,
    quiet: bool = False,
) -> tuple[int, str]:
    last_out = ""
    for attempt in range(1, retries + 1):
        if not quiet:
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
        lines: list[str] = []
        conn_lost = False
        for line in proc.stdout:
            lines.append(line)
            if not capture and not quiet:
                print(line, end="", flush=True)
            if "RuntimeError: Connection was lost." in line:
                conn_lost = True
                proc.kill()
                break
        rc = proc.wait()
        last_out = "".join(lines)
        if rc == 0 and not conn_lost:
            return 0, last_out
        if attempt < retries:
            if not quiet:
                print(
                    f"[warn] Command failed (exit {rc}, conn_lost={conn_lost}), "
                    f"retry {attempt}/{retries - 1} in {retry_sleep:.0f}s...",
                    flush=True,
                )
            time.sleep(retry_sleep)
        elif check:
            if capture and not quiet:
                print(last_out, flush=True)
            raise subprocess.CalledProcessError(rc if rc != 0 else 1, cmd)
    return 1, last_out


def exec_remote_python(
    colab_base: list[str],
    session: str,
    code: str,
    retries: int = 6,
    capture: bool = False,
    quiet: bool = False,
) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        script_path = Path(tmp.name)
    try:
        _, out = run_cmd(
            [*colab_base, "exec", "-s", session, "--timeout", "0", "-f", str(script_path)],
            check=True,
            retries=retries,
            retry_sleep=8.0,
            capture=capture,
            quiet=quiet,
        )
        return out
    finally:
        script_path.unlink(missing_ok=True)


def chunked_download_and_extract(
    colab_base: list[str],
    session: str,
    remote_rel_dir: str,
    tag: str,
    work_dir: Path,
    local_results_root: Path,
) -> None:
    """Tar one completed remote fold dir, split into 24 MB chunks, download, verify SHA-256, extract, clean remote."""
    manifest_remote = f"/content/dl_{tag}_manifest.json"
    pack_code = f"""
import hashlib, json, tarfile
from pathlib import Path

repo = Path("/content/WasteSense")
res_root = repo / "results"
rel = {remote_rel_dir!r}
full = res_root / rel
assert full.exists() and (full / "metrics.json").exists(), f"Missing completed fold: {{full}}"
tar_path = Path(f"/content/dl_{tag}.tar")

with tarfile.open(tar_path, "w") as tf:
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
    exec_remote_python(colab_base, session, pack_code, quiet=True)

    dl_dir = work_dir / f"{session}_dl_{tag}"
    dl_dir.mkdir(parents=True, exist_ok=True)
    local_manifest = dl_dir / "manifest.json"
    local_tar = dl_dir / f"dl_{tag}.tar"

    try:
        run_cmd([*colab_base, "download", "-s", session, manifest_remote, str(local_manifest)], check=True, retries=5, quiet=True)
        manifest = json.loads(local_manifest.read_text(encoding="utf-8"))
        parts: list[str] = manifest["parts"]
        expected_sha: str = manifest["sha256"]
        total_mb = manifest["size"] / 1e6
        print(f"=== [{session}] Syncing {remote_rel_dir} ({total_mb:.1f} MB, {len(parts)} parts) ===", flush=True)

        h = hashlib.sha256()
        with open(local_tar, "wb") as out:
            for idx, remote_part in enumerate(parts):
                local_part = dl_dir / f"part_{idx:04d}.bin"
                run_cmd([*colab_base, "download", "-s", session, remote_part, str(local_part)], check=True, retries=5, quiet=True)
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
        print(f"=== [{session}] Verified & saved {remote_rel_dir} locally ===", flush=True)

        # Clean remote parts and checkpoint file (keep metrics.json so run_suite skip_existing stays accurate)
        cleanup_code = f"""
from pathlib import Path
for p in {parts!r} + [{manifest_remote!r}]:
    Path(p).unlink(missing_ok=True)
ckpt = Path("/content/WasteSense/results") / {remote_rel_dir!r} / "best_model.pt"
ckpt.unlink(missing_ok=True)
"""
        exec_remote_python(colab_base, session, cleanup_code, quiet=True)
    finally:
        for f in dl_dir.glob("*"):
            f.unlink(missing_ok=True)
        if dl_dir.exists():
            dl_dir.rmdir()


def fold_rel_dir(
    dataset: str,
    regime: str,
    model: str,
    fold: int,
    seed: int,
    ft_mode: str,
    img_size: int | None,
    run_tag: str | None,
) -> str:
    spec = MODEL_REGISTRY[model]
    resolved_img = img_size or spec.native_img_size
    run_name = f"{model}_{ft_mode}_r{resolved_img}_s{seed}"
    if run_tag:
        run_name = f"{run_name}_{run_tag}"
    return f"{dataset}/{regime}/{run_name}/fold_{fold}"


def is_fold_done_locally(rel_dir: str, require_ckpt: bool) -> bool:
    local_dir = REPO_ROOT / "results" / rel_dir
    has_metrics = (local_dir / "metrics.json").exists() and (local_dir / "test_predictions.csv").exists()
    has_ckpt = (not require_ckpt) or (local_dir / "best_model.pt").exists()
    return has_metrics and has_ckpt


def build_stage_code(dataset_source: str) -> str:
    if dataset_source == "uci_realwaste":
        return """
import shutil, zipfile
if not (repo / "RealWaste").exists():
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
    shutil.move(str(candidates[0].parent), str(repo / "RealWaste"))
    shutil.rmtree(extract_tmp, ignore_errors=True)
print("[remote] Staged RealWaste.", flush=True)
"""
    if dataset_source == "zenodo_mmorwad":
        return """
import zipfile
mm_dir = repo / "MMoRWaD"
if not (mm_dir / "color_img" / "color_img").exists():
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
print("[remote] Staged MMoRWaD.", flush=True)
"""
    if dataset_source == "hf_trashnet":
        return """
import shutil, zipfile
if not (repo / "trashnet").exists():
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
    shutil.move(str(candidates[0].parent), str(repo / "trashnet"))
    shutil.rmtree(extract_tmp, ignore_errors=True)
print("[remote] Staged TrashNet.", flush=True)
"""
    raise ValueError(f"Unsupported dataset source: {dataset_source}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detached Colab L4 orchestrator for WasteSense.")
    parser.add_argument("--session", required=True)
    parser.add_argument("--dataset", required=True, choices=["trashnet", "realwaste", "mmorwad"])
    parser.add_argument("--dataset-source", required=True, choices=["uci_realwaste", "zenodo_mmorwad", "hf_trashnet"])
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
    parser.add_argument("--poll-seconds", type=int, default=45)
    parser.add_argument("--attach", action="store_true", help="Reattach to an already-running session.")
    args = parser.parse_args()

    regime = args.regime or PRIMARY_SPLIT_REGIME[args.dataset]
    require_ckpt = not args.no_save_checkpoint

    # Determine pending jobs locally
    pending_jobs: list[tuple[str, int, int, str]] = []
    for model in args.models:
        for seed in args.seeds:
            for fold in args.folds:
                rel = fold_rel_dir(args.dataset, regime, model, fold, seed, args.ft_mode, args.img_size, args.run_tag)
                if not is_fold_done_locally(rel, require_ckpt=require_ckpt):
                    pending_jobs.append((model, fold, seed, rel))

    if not pending_jobs:
        print(f"=== [{args.session}] All requested folds already saved locally. Nothing to run! ===", flush=True)
        return

    args.config_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = args.config_dir / f"{args.session}.json"
    colab_base = [str(COLAB_EXE), "--config", str(cfg_path)]

    t0 = time.perf_counter()
    set_windows_keep_awake(True)
    try:
        if not args.attach:
            print(f"=== [{args.session}] Provisioning Colab {args.gpu} VM ({len(pending_jobs)} folds pending) ===", flush=True)
            run_cmd([*colab_base, "new", "-s", args.session, "--gpu", args.gpu], check=True, retries=60, retry_sleep=60.0)
            run_cmd([*colab_base, "url", "-s", args.session], check=False)

            stage_code = build_stage_code(args.dataset_source)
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
print(f"[remote] Verified 100% of {{len(rows)}} images!", flush=True)
gpu_info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
print(f"[remote] GPU: {{gpu_info}}", flush=True)
"""
            print(f"=== [{args.session}] Setting up environment & dataset ===", flush=True)
            exec_remote_python(colab_base, args.session, setup_script)

            # Build ONE detached runner script that loads RAM cache ONCE and runs all pending folds!
            job_specs = [(m, f, s) for m, f, s, _ in pending_jobs]
            launch_script = f"""
import json, os, subprocess
from pathlib import Path

runner_path = Path("/content/ws_detached_runner.py")
runner_code = '''
import os, sys, time, traceback
from pathlib import Path
import pandas as pd

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONUNBUFFERED"] = "1"

repo = Path("/content/WasteSense")
sys.path.insert(0, str(repo / "scripts" / "train"))
from run_experiment import preload_raw_bytes, run_fold

jobs = {job_specs!r}
dataset = {args.dataset!r}
regime = {regime!r}

t0 = time.perf_counter()
sample_df = pd.read_csv(repo / "splits" / dataset / regime / "fold_0.csv")
raw_cache = preload_raw_bytes(sample_df["path"].astype(str).unique().tolist(), repo)
cache_sec = time.perf_counter() - t0
mb = sum(len(b) for b in raw_cache.values()) / (1024 ** 2)
print(f"[DetachedSuite] Loaded {{len(raw_cache)}} raw images ({{mb:.1f}} MB) ONCE in {{cache_sec:.2f}}s", flush=True)

rc = 0
try:
    for idx, (model_key, fold, seed) in enumerate(jobs, start=1):
        print(f"=== [DetachedSuite] ({{idx}}/{{len(jobs)}}) {{model_key}} fold={{fold}} seed={{seed}} ===", flush=True)
        run_fold(
            dataset=dataset,
            model_key=model_key,
            fold=fold,
            regime=regime,
            ft_mode={args.ft_mode!r},
            epochs={args.epochs!r},
            lr_warmup_epochs={args.lr_warmup_epochs!r},
            img_size_override={args.img_size!r},
            seed=seed,
            raw_cache=raw_cache,
            ram_cache_sec=cache_sec,
            data_root=repo,
            output_dir=repo / "results",
            save_checkpoint={require_ckpt!r},
            checkpoint_fp16=True,
            skip_existing=True,
            run_tag={args.run_tag!r},
        )
except Exception:
    traceback.print_exc()
    rc = 1
finally:
    Path("/content/ws_exit_code.txt").write_text(str(rc), encoding="utf-8")
    print(f"[DetachedSuite] Finished with exit_code={{rc}}", flush=True)
'''
runner_path.write_text(runner_code, encoding="utf-8")
Path("/content/ws_exit_code.txt").unlink(missing_ok=True)
log_f = open("/content/ws_train.log", "w", encoding="utf-8")
proc = subprocess.Popen(
    ["python3", "-u", str(runner_path)],
    cwd="/content/WasteSense",
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
Path("/content/ws_pid.txt").write_text(str(proc.pid), encoding="utf-8")
print(f"[remote] Launched detached training PID={{proc.pid}} for {len(pending_jobs)} folds!", flush=True)
"""
            exec_remote_python(colab_base, args.session, launch_script)

        # Poll loop: stream new log lines AND download completed folds IN PARALLEL with GPU training!
        pending_rels = [rel for _, _, _, rel in pending_jobs]
        synced_rels: set[str] = set()
        log_offset = 0
        consecutive_poll_errs = 0

        while True:
            time.sleep(args.poll_seconds)
            poll_code = f"""
import json, os
from pathlib import Path

log_p = Path("/content/ws_train.log")
offset = {log_offset}
new_text = ""
new_offset = offset
if log_p.exists():
    data = log_p.read_bytes()
    new_offset = len(data)
    if new_offset > offset:
        new_text = data[offset:].decode("utf-8", errors="replace")

res_root = Path("/content/WasteSense/results")
ready = []
for rel in {pending_rels!r}:
    if rel not in {list(synced_rels)!r}:
        d = res_root / rel
        if (d / "metrics.json").exists() and (d / "test_predictions.csv").exists():
            ready.append(rel)

exit_p = Path("/content/ws_exit_code.txt")
exit_code = int(exit_p.read_text().strip()) if exit_p.exists() else None
pid_p = Path("/content/ws_pid.txt")
pid = int(pid_p.read_text().strip()) if pid_p.exists() else None
alive = False
if pid is not None:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False

payload = {{"offset": new_offset, "text": new_text, "ready": ready, "exit_code": exit_code, "alive": alive}}
print("__WS_POLL_JSON__" + json.dumps(payload))
"""
            try:
                out = exec_remote_python(colab_base, args.session, poll_code, retries=4, capture=True, quiet=True)
                consecutive_poll_errs = 0
            except Exception as exc:
                consecutive_poll_errs += 1
                print(f"[warn] Transient poll error #{consecutive_poll_errs}: {exc} (training continues on VM!)", flush=True)
                if consecutive_poll_errs >= 12:
                    raise RuntimeError("Lost contact with Colab VM for 12 consecutive polls.") from exc
                continue

            marker = "__WS_POLL_JSON__"
            idx = out.rfind(marker)
            if idx == -1:
                continue
            payload = json.loads(out[idx + len(marker) :].splitlines()[0])
            log_offset = int(payload["offset"])
            if payload["text"]:
                print(payload["text"], end="", flush=True)

            # Immediately download any newly completed folds while GPU trains the next fold!
            for rel in payload["ready"]:
                if rel in synced_rels:
                    continue
                tag = rel.replace("/", "_").replace("-", "_")[-48:]
                chunked_download_and_extract(
                    colab_base=colab_base,
                    session=args.session,
                    remote_rel_dir=rel,
                    tag=tag,
                    work_dir=args.config_dir,
                    local_results_root=REPO_ROOT / "results",
                )
                synced_rels.add(rel)

            if payload["exit_code"] is not None:
                if payload["exit_code"] != 0:
                    raise RuntimeError(f"Remote detached training exited with code {payload['exit_code']}.")
                if len(synced_rels) >= len(pending_rels):
                    print(
                        f"=== [{args.session}] ALL {len(pending_rels)} FOLDS COMPLETE & VERIFIED LOCALLY "
                        f"in {(time.perf_counter() - t0)/60:.1f} min ===",
                        flush=True,
                    )
                    break
            elif not payload["alive"] and len(synced_rels) < len(pending_rels):
                raise RuntimeError("Remote training PID exited unexpectedly without writing exit code.")

    finally:
        set_windows_keep_awake(False)
        print(f"=== [{args.session}] Stopping Colab VM (zero idle billing) ===", flush=True)
        subprocess.run([*colab_base, "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
