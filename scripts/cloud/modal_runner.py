"""Modal cloud GPU runner scaffold for WasteSense.

Keeps datasets cached in a persistent Modal Volume and writes structured
experiment JSONs + per-image predictions to a results Volume so they can be
pulled back into local ``results/`` with ``modal volume get``.

Setup (once):
    .venv\\Scripts\\modal.exe token set
    .venv\\Scripts\\modal.exe volume create wastesense-data
    .venv\\Scripts\\modal.exe volume create wastesense-results
    .venv\\Scripts\\modal.exe volume put wastesense-data trashnet /trashnet
    .venv\\Scripts\\modal.exe volume put wastesense-data RealWaste /RealWaste
    .venv\\Scripts\\modal.exe volume put wastesense-data MMoRWaD /MMoRWaD
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import modal

APP_NAME = "wastesense-train"
DATA_VOLUME_NAME = "wastesense-data"
RESULTS_VOLUME_NAME = "wastesense-results"
REMOTE_DATA_DIR = "/data"
REMOTE_RESULTS_DIR = "/results"

app = modal.App(APP_NAME)

data_vol = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
results_vol = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        index_url="https://download.pytorch.org/whl/cu126",
    )
    .pip_install_from_requirements("requirements.txt")
    .add_local_dir("scripts", remote_path="/workspace/scripts")
)


@app.function(
    image=image,
    gpu="L4",
    timeout=60 * 60 * 2,
    volumes={
        REMOTE_DATA_DIR: data_vol,
        REMOTE_RESULTS_DIR: results_vol,
    },
)
def run_training_job(
    command_args: list[str],
    cache_images_ram: bool = True,
) -> dict[str, object]:
    """Execute a WasteSense training or evaluation script on a Modal L4 GPU."""
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[modal] Running on {gpu_name}, cache_images_ram={cache_images_ram}")

    train_script = Path("/workspace/scripts/train/run_experiment.py")
    if not train_script.exists():
        return {
            "status": "scaffold_only",
            "gpu": gpu_name,
            "data_dir_entries": sorted(p.name for p in Path(REMOTE_DATA_DIR).iterdir()),
            "note": "Training entrypoint scripts/train/run_experiment.py will be added in Phase 2.",
        }

    cmd = ["python", str(train_script), *command_args]
    if cache_images_ram and "--cache-images-ram" not in cmd:
        cmd.append("--cache-images-ram")

    proc = subprocess.run(cmd, cwd="/workspace", check=False)
    results_vol.commit()
    return {"status": "completed" if proc.returncode == 0 else "failed", "returncode": proc.returncode, "gpu": gpu_name}


@app.local_entrypoint()
def main(dry_run: bool = True) -> None:
    """Verify Modal L4 environment or trigger a training run."""
    if dry_run:
        result = run_training_job.remote(command_args=["--help"], cache_images_ram=True)
        print(result)
        return
    print("Pass training arguments via run_training_job once Phase 2 scripts exist.")
