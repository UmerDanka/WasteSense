"""Render visual contact sheets of random image pairs across SSCD score bands.

Helps visually calibrate where near-duplicates / same-object shots transition
into distinct objects across [0.60, 0.65), [0.65, 0.70), and [0.70, 0.75).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = REPO_ROOT / "audit"
EMB_DIR = AUDIT_DIR / "embeddings"
OUT_DIR = AUDIT_DIR / "grouping"

BANDS = [(0.60, 0.65), (0.65, 0.70), (0.70, 0.75)]
PAIRS_PER_BAND = 6
SEED = 42


def render_dataset_bands(ds: str) -> Path:
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(AUDIT_DIR / ds / "images.csv")
    df["path"] = df["path"].astype(str).str.replace("\\", "/", regex=False)
    z_s = np.load(EMB_DIR / f"{ds}_sscd.npz", allow_pickle=True)
    z_d = np.load(EMB_DIR / f"{ds}_dinov2.npz", allow_pickle=True)
    paths = [str(p).replace("\\", "/") for p in z_s["paths"]]
    df = df.set_index("path").loc[paths].reset_index()

    es = z_s["embeddings"].astype(np.float32)
    ed = z_d["embeddings"].astype(np.float32)
    es /= np.clip(np.linalg.norm(es, axis=1, keepdims=True), 1e-12, None)
    ed /= np.clip(np.linalg.norm(ed, axis=1, keepdims=True), 1e-12, None)
    sim_s = es @ es.T
    sim_d = ed @ ed.T

    fig, axes = plt.subplots(
        len(BANDS) * 2,
        PAIRS_PER_BAND,
        figsize=(PAIRS_PER_BAND * 2.6, len(BANDS) * 4.8),
    )
    fig.suptitle(
        f"{ds.upper()} — Random Pair Samples by SSCD Similarity Band (6 pairs/band)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    for b_idx, (lo, hi) in enumerate(BANDS):
        ri, ci = np.where(np.triu((sim_s >= lo) & (sim_s < hi), k=1))
        total_in_band = len(ri)
        chosen = rng.choice(total_in_band, size=min(PAIRS_PER_BAND, total_in_band), replace=False) if total_in_band else []

        row_top = b_idx * 2
        row_bot = b_idx * 2 + 1
        for col in range(PAIRS_PER_BAND):
            ax_a = axes[row_top, col]
            ax_b = axes[row_bot, col]
            ax_a.axis("off")
            ax_b.axis("off")
            if col >= len(chosen):
                continue
            k = chosen[col]
            u, v = int(ri[k]), int(ci[k])
            pa, pb = paths[u], paths[v]
            la, lb = df.loc[u, "label"], df.loc[v, "label"]
            img_a = Image.open(REPO_ROOT / pa).convert("RGB")
            img_b = Image.open(REPO_ROOT / pb).convert("RGB")
            ax_a.imshow(img_a)
            ax_b.imshow(img_b)
            ax_a.set_title(
                f"[{lo:.2f},{hi:.2f}) SSCD={sim_s[u,v]:.3f} D={sim_d[u,v]:.2f}\nA: {la}",
                fontsize=8,
            )
            ax_b.set_title(f"B: {lb}", fontsize=8)
            if col == 0:
                ax_a.set_ylabel(f"Band {lo:.2f}-{hi:.2f}\n(n={total_in_band})", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path = OUT_DIR / f"sscd_band_samples_{ds}.png"
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ds in ["trashnet", "realwaste"]:
        out = render_dataset_bands(ds)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
