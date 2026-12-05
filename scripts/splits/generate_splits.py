"""Generate verified 5-fold Stratified Random and Group-Aware CV split manifests.

Regimes generated under ``splits/`` (all 5-fold CV, 64% train / 16% val / 20% test):
- ``trashnet`` (2,524 unique images, 3 exact-conflict labels corrected):
    - ``random_5fold``: StratifiedKFold(5) + inner StratifiedKFold(5) (val=20% of trainval)
    - ``group_sscd070_5fold``: StratifiedGroupKFold(5) using SSCD >= 0.70 connected components
- ``realwaste`` (4,752 images):
    - ``random_5fold``: StratifiedKFold(5)
    - ``group_sscd070_5fold``: StratifiedGroupKFold(5) using SSCD >= 0.70 connected components
- ``mmorwad`` (3,300 images, 721 physical Item IDs):
    - ``random_5fold``: StratifiedKFold(5)
    - ``group_item_5fold``: StratifiedGroupKFold(5) using ground-truth 721 physical Item IDs
    - ``group_centered_sscd065_5fold``: StratifiedGroupKFold(5) using mean-centered SSCD >= 0.65

Every fold is verified for:
1. Mutual exclusivity of train, val, and test image sets.
2. Exact 100% out-of-fold test coverage (each image appears in test exactly once).
3. Zero group/item overlap across train/val/test in every group-aware fold.
4. Measurement of cross-partition leakage rate in random splits (fraction of test
   images that share a similarity group or physical item with the training set).
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = REPO_ROOT / "audit"
EMB_DIR = AUDIT_DIR / "embeddings"
SPLITS_DIR = REPO_ROOT / "splits"

SEED = 42
N_FOLDS = 5


def load_dataset_manifest(dataset: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Load manifest aligned with embedding order and return (df, sscd_embeddings)."""
    z = np.load(EMB_DIR / f"{dataset}_sscd.npz", allow_pickle=True)
    paths = [str(p).replace("\\", "/") for p in z["paths"]]
    emb = z["embeddings"].astype(np.float32)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)

    df = pd.read_csv(AUDIT_DIR / dataset / "images.csv")
    df["path"] = df["path"].astype(str).str.replace("\\", "/", regex=False)

    if dataset == "trashnet":
        dec = pd.read_csv(AUDIT_DIR / "exact_conflict_decisions.csv")
        dec["path"] = dec["path"].astype(str).str.replace("\\", "/", regex=False)
        label_map = dict(zip(dec["path"], dec["effective_label"]))
        df["effective_label"] = df["path"].map(lambda p: label_map.get(p, None)).fillna(df["label"])
        # Explicitly verify that the 3 dropped TrashNet paths match the 3 exact-conflict duplicate groups 1-to-1
        dropped = set(df["path"]) - set(paths)
        assert len(dropped) == 3, f"Expected 3 dropped TrashNet exact duplicates, got {len(dropped)}"
        dropped_hashes = set(df.loc[df["path"].isin(dropped), "pixel_sha256"])
        conflict_hashes = set(dec["pixel_sha256"])
        assert dropped_hashes == conflict_hashes, "Dropped TrashNet paths do not match exact_conflict_decisions.csv"
    else:
        df["effective_label"] = df["label"]

    df = df.set_index("path").loc[paths].reset_index()
    df["sample_idx"] = np.arange(len(df), dtype=np.int32)
    return df, emb


def sscd_groups(emb: np.ndarray, threshold: float, mean_center: bool = False) -> np.ndarray:
    """Compute connected-component group IDs from SSCD cosine similarity."""
    e = emb.copy()
    if mean_center:
        e = e - e.mean(axis=0, keepdims=True)
        e = e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None)
    sim = e @ e.T
    ri, ci = np.where(np.triu(sim >= threshold, k=1))
    g = nx.Graph()
    g.add_nodes_from(range(len(e)))
    g.add_edges_from(zip(ri.tolist(), ci.tolist()))
    comp = np.empty(len(e), dtype=np.int32)
    for cid, nodes in enumerate(nx.connected_components(g)):
        for u in nodes:
            comp[u] = cid
    return comp


def make_random_5fold(df: pd.DataFrame) -> list[dict[str, np.ndarray]]:
    """5-fold StratifiedKFold (20% test), with 20% of trainval as val (64/16/20)."""
    y = df["effective_label"].to_numpy()
    idx_all = np.arange(len(df))
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = []
    for fold_id, (trainval_idx, test_idx) in enumerate(skf.split(idx_all, y)):
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 100 + fold_id)
        tr_rel, va_rel = next(inner_skf.split(trainval_idx, y[trainval_idx]))
        train_idx = np.sort(trainval_idx[tr_rel])
        val_idx = np.sort(trainval_idx[va_rel])
        test_idx = np.sort(test_idx)
        folds.append({"fold": fold_id, "train": train_idx, "val": val_idx, "test": test_idx})
    return folds


def make_group_5fold(df: pd.DataFrame, groups: np.ndarray) -> list[dict[str, np.ndarray]]:
    """5-fold StratifiedGroupKFold (20% test), with 20% of trainval as val (64/16/20)."""
    y = df["effective_label"].to_numpy()
    idx_all = np.arange(len(df))
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = []
    for fold_id, (trainval_idx, test_idx) in enumerate(sgkf.split(idx_all, y, groups)):
        inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 100 + fold_id)
        tr_rel, va_rel = next(inner_sgkf.split(trainval_idx, y[trainval_idx], groups[trainval_idx]))
        train_idx = np.sort(trainval_idx[tr_rel])
        val_idx = np.sort(trainval_idx[va_rel])
        test_idx = np.sort(test_idx)
        folds.append({"fold": fold_id, "train": train_idx, "val": val_idx, "test": test_idx})
    return folds


def verify_and_save_regime(
    dataset: str,
    regime: str,
    df: pd.DataFrame,
    folds: list[dict[str, np.ndarray]],
    reference_groups: np.ndarray,
    enforce_zero_group_overlap: bool,
) -> dict[str, object]:
    """Verify integrity, compute leakage stats, and write split CSVs."""
    out_dir = SPLITS_DIR / dataset / regime
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(df)
    all_test_seen: list[int] = []
    fold_summaries = []
    leaked_test_counts = []
    leaked_test_pcts = []
    cls_test_counts: dict[str, list[int]] = {c: [] for c in sorted(df["effective_label"].unique())}

    for f in folds:
        fid = f["fold"]
        tr, va, te = f["train"], f["val"], f["test"]
        s_tr, s_va, s_te = set(tr.tolist()), set(va.tolist()), set(te.tolist())

        # 1. Exact index disjointness and completeness
        assert len(s_tr & s_va) == 0, f"{dataset}/{regime} fold {fid}: train/val overlap"
        assert len(s_tr & s_te) == 0, f"{dataset}/{regime} fold {fid}: train/test overlap"
        assert len(s_va & s_te) == 0, f"{dataset}/{regime} fold {fid}: val/test overlap"
        assert len(s_tr) + len(s_va) + len(s_te) == n, f"{dataset}/{regime} fold {fid}: missing samples"
        all_test_seen.extend(te.tolist())

        # 2. Group/item overlap check against reference_groups
        g_tr = set(reference_groups[tr].tolist())
        g_va = set(reference_groups[va].tolist())
        g_te = set(reference_groups[te].tolist())
        ov_tr_te = len(g_tr & g_te)
        ov_tr_va = len(g_tr & g_va)
        ov_va_te = len(g_va & g_te)

        if enforce_zero_group_overlap:
            assert ov_tr_te == 0 and ov_tr_va == 0 and ov_va_te == 0, (
                f"{dataset}/{regime} fold {fid}: group leakage detected "
                f"(tr-te={ov_tr_te}, tr-va={ov_tr_va}, va-te={ov_va_te})"
            )

        # Fraction of test images whose reference group appears in train
        leaked_test_imgs = int(sum(1 for i in te if reference_groups[i] in g_tr))
        leaked_pct = 100.0 * leaked_test_imgs / len(te)
        leaked_test_counts.append(leaked_test_imgs)
        leaked_test_pcts.append(leaked_pct)

        # Per-class test support
        vc = df.iloc[te]["effective_label"].value_counts()
        for c in cls_test_counts:
            cls_test_counts[c].append(int(vc.get(c, 0)))

        # Write fold CSV
        split_col = np.empty(n, dtype=object)
        split_col[tr] = "train"
        split_col[va] = "val"
        split_col[te] = "test"

        out_df = pd.DataFrame({
            "sample_idx": df["sample_idx"],
            "path": df["path"],
            "label": df["effective_label"],
            "original_label": df["label"],
            "group_id": reference_groups,
            "split": split_col,
        })
        if "item_name" in df.columns:
            out_df["item_name"] = df["item_name"]
        out_df.to_csv(out_dir / f"fold_{fid}.csv", index=False)

        fold_summaries.append({
            "fold": fid,
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "n_test": int(len(te)),
            "group_overlap_tr_te": ov_tr_te,
            "group_overlap_tr_va": ov_tr_va,
            "group_overlap_va_te": ov_va_te,
            "leaked_test_images": leaked_test_imgs,
            "leaked_test_pct": round(leaked_pct, 2),
        })

    # 3. Exact 100% out-of-fold test coverage
    assert len(all_test_seen) == n and len(set(all_test_seen)) == n, (
        f"{dataset}/{regime}: test folds do not partition dataset exactly once!"
    )

    max_cls_dev = max(max(v) - min(v) for v in cls_test_counts.values())
    return {
        "dataset": dataset,
        "regime": regime,
        "n_images": n,
        "n_folds": N_FOLDS,
        "seed": SEED,
        "enforce_zero_group_overlap": enforce_zero_group_overlap,
        "mean_leaked_test_images": round(float(np.mean(leaked_test_counts)), 2),
        "mean_leaked_test_pct": round(float(np.mean(leaked_test_pcts)), 2),
        "max_class_test_count_dev": int(max_cls_dev),
        "class_test_counts_range": {c: [min(v), max(v)] for c, v in cls_test_counts.items()},
        "folds": fold_summaries,
    }


def main() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    all_summaries = {}

    # 1. TrashNet
    tn_df, tn_emb = load_dataset_manifest("trashnet")
    tn_groups = sscd_groups(tn_emb, threshold=0.70, mean_center=False)
    all_summaries["trashnet_random_5fold"] = verify_and_save_regime(
        "trashnet", "random_5fold", tn_df, make_random_5fold(tn_df), tn_groups, enforce_zero_group_overlap=False
    )
    all_summaries["trashnet_group_sscd070_5fold"] = verify_and_save_regime(
        "trashnet", "group_sscd070_5fold", tn_df, make_group_5fold(tn_df, tn_groups), tn_groups, enforce_zero_group_overlap=True
    )

    # 2. RealWaste
    rw_df, rw_emb = load_dataset_manifest("realwaste")
    rw_groups = sscd_groups(rw_emb, threshold=0.70, mean_center=False)
    all_summaries["realwaste_random_5fold"] = verify_and_save_regime(
        "realwaste", "random_5fold", rw_df, make_random_5fold(rw_df), rw_groups, enforce_zero_group_overlap=False
    )
    all_summaries["realwaste_group_sscd070_5fold"] = verify_and_save_regime(
        "realwaste", "group_sscd070_5fold", rw_df, make_group_5fold(rw_df, rw_groups), rw_groups, enforce_zero_group_overlap=True
    )

    # 3. MMoRWaD
    mm_df, mm_emb = load_dataset_manifest("mmorwad")
    mm_item_groups = pd.factorize(mm_df["item_name"])[0].astype(np.int32)
    mm_centered_groups = sscd_groups(mm_emb, threshold=0.65, mean_center=True)

    all_summaries["mmorwad_random_5fold"] = verify_and_save_regime(
        "mmorwad", "random_5fold", mm_df, make_random_5fold(mm_df), mm_item_groups, enforce_zero_group_overlap=False
    )
    all_summaries["mmorwad_group_item_5fold"] = verify_and_save_regime(
        "mmorwad", "group_item_5fold", mm_df, make_group_5fold(mm_df, mm_item_groups), mm_item_groups, enforce_zero_group_overlap=True
    )
    all_summaries["mmorwad_group_centered_sscd065_5fold"] = verify_and_save_regime(
        "mmorwad", "group_centered_sscd065_5fold", mm_df, make_group_5fold(mm_df, mm_centered_groups), mm_centered_groups, enforce_zero_group_overlap=True
    )
    # Also compute residual physical-item leakage for centered-SSCD MMoRWaD splits against ground-truth 721 Item IDs
    residual_pcts = []
    for fid in range(N_FOLDS):
        fdf = pd.read_csv(SPLITS_DIR / "mmorwad" / "group_centered_sscd065_5fold" / f"fold_{fid}.csv")
        tr_items = set(fdf.loc[fdf["split"] == "train", "item_name"])
        te_df = fdf.loc[fdf["split"] == "test"]
        leaked = int(te_df["item_name"].isin(tr_items).sum())
        residual_pcts.append(100.0 * leaked / len(te_df))
    all_summaries["mmorwad_group_centered_sscd065_5fold"]["mean_residual_physical_item_leaked_test_pct"] = round(
        float(np.mean(residual_pcts)), 2
    )

    (SPLITS_DIR / "summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")

    print("=== Split Generation & Leakage Audit Summary ===")
    for key, s in all_summaries.items():
        print(
            f"{key:36s} | n={s['n_images']:4d} | max_cls_dev={s['max_class_test_count_dev']} "
            f"| mean_leaked_test={s['mean_leaked_test_images']:5.1f} ({s['mean_leaked_test_pct']:5.2f}%)"
        )


if __name__ == "__main__":
    main()
