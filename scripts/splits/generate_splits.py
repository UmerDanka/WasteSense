"""Generate verified cyclic 60/20/20 5-fold Stratified Random and Group-Aware CV split manifests.

Cyclic 5-fold CV design (exact 60% train / 20% val / 20% test):
- Partition the dataset into 5 disjoint stratified (or stratified-group) folds F0..F4.
- For fold k in 0..4: Test = F_k (20%), Val = F_{(k+1)%5} (20%), Train = remaining 3 folds (60%).
- Every image appears in test exactly once AND in val exactly once across the 5 folds.

Regimes generated under ``splits/``:
- ``trashnet`` (2,524 unique images, 3 exact-conflict labels corrected):
    - ``random_5fold``: StratifiedKFold(5)
    - ``group_sscd070_5fold``: StratifiedGroupKFold(5) using SSCD >= 0.70 connected components
    - ``group_sscd060_dino084_5fold``: Sensitivity check (SSCD >= 0.60 AND DINOv2 >= 0.84)
- ``realwaste`` (4,752 images):
    - ``random_5fold``: StratifiedKFold(5)
    - ``group_sscd070_5fold``: StratifiedGroupKFold(5) using SSCD >= 0.70 connected components
    - ``group_sscd060_dino084_5fold``: Sensitivity check (SSCD >= 0.60 AND DINOv2 >= 0.84)
- ``mmorwad`` (3,300 images, 721 physical Item IDs):
    - ``random_5fold``: StratifiedKFold(5)
    - ``group_item_5fold``: StratifiedGroupKFold(5) using ground-truth 721 physical Item IDs
    - ``group_centered_sscd065_5fold``: StratifiedGroupKFold(5) using mean-centered SSCD >= 0.65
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


def load_dataset_manifest(dataset: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load manifest aligned with embedding order and return (df, sscd_emb, dino_emb)."""
    z_s = np.load(EMB_DIR / f"{dataset}_sscd.npz", allow_pickle=True)
    z_d = np.load(EMB_DIR / f"{dataset}_dinov2.npz", allow_pickle=True)
    paths = [str(p).replace("\\", "/") for p in z_s["paths"]]
    emb_s = z_s["embeddings"].astype(np.float32)
    emb_d = z_d["embeddings"].astype(np.float32)
    emb_s = emb_s / np.clip(np.linalg.norm(emb_s, axis=1, keepdims=True), 1e-12, None)
    emb_d = emb_d / np.clip(np.linalg.norm(emb_d, axis=1, keepdims=True), 1e-12, None)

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
    return df, emb_s, emb_d


def sscd_dino_groups(
    emb_s: np.ndarray,
    emb_d: np.ndarray,
    t_sscd: float,
    t_dino: float,
    extra_edges: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Compute connected-component group IDs from SSCD >= t_sscd AND DINOv2 >= t_dino (+ optional manual edges)."""
    sim_s = emb_s @ emb_s.T
    sim_d = emb_d @ emb_d.T
    ri, ci = np.where(np.triu((sim_s >= t_sscd) & (sim_d >= t_dino), k=1))
    g = nx.Graph()
    g.add_nodes_from(range(len(emb_s)))
    g.add_edges_from(zip(ri.tolist(), ci.tolist()))
    if extra_edges:
        g.add_edges_from(extra_edges)
    comp = np.empty(len(emb_s), dtype=np.int32)
    for cid, nodes in enumerate(nx.connected_components(g)):
        for u in nodes:
            comp[u] = cid
    return comp


def sscd_groups(
    emb: np.ndarray,
    threshold: float,
    mean_center: bool = False,
    extra_edges: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Compute connected-component group IDs from SSCD cosine similarity (+ optional manual edges)."""
    e = emb.copy()
    if mean_center:
        e = e - e.mean(axis=0, keepdims=True)
        e = e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None)
    sim = e @ e.T
    ri, ci = np.where(np.triu(sim >= threshold, k=1))
    g = nx.Graph()
    g.add_nodes_from(range(len(e)))
    g.add_edges_from(zip(ri.tolist(), ci.tolist()))
    if extra_edges:
        g.add_edges_from(extra_edges)
    comp = np.empty(len(e), dtype=np.int32)
    for cid, nodes in enumerate(nx.connected_components(g)):
        for u in nodes:
            comp[u] = cid
    return comp


def load_manual_grouping_edges(dataset: str, df: pd.DataFrame) -> list[tuple[int, int]]:
    """Return index pairs for all human-reviewed duplicate or uncertain pairs in manual_review.csv."""
    mr_path = AUDIT_DIR / "manual_review.csv"
    if not mr_path.exists():
        return []
    mr = pd.read_csv(mr_path)
    mr = mr[mr["dataset"].astype(str).str.lower() == dataset]
    p2i = {p: i for i, p in enumerate(df["path"].tolist())}
    edges: list[tuple[int, int]] = []
    for _, r in mr.iterrows():
        dec = str(r["decision"]).strip().lower()
        if dec in {"duplicate", "uncertain"}:
            pa = str(r["path_a"]).replace("\\", "/")
            pb = str(r["path_b"]).replace("\\", "/")
            if pa in p2i and pb in p2i:
                edges.append((p2i[pa], p2i[pb]))
    return edges


def _cyclic_folds_from_partitions(partitions: list[np.ndarray]) -> list[dict[str, np.ndarray]]:
    """Build cyclic 60/20/20 splits: test=F_k, val=F_{(k+1)%5}, train=other 3 folds."""
    folds = []
    for k in range(N_FOLDS):
        test_idx = np.sort(partitions[k])
        val_idx = np.sort(partitions[(k + 1) % N_FOLDS])
        train_idx = np.sort(np.concatenate([partitions[j] for j in range(N_FOLDS) if j not in (k, (k + 1) % N_FOLDS)]))
        folds.append({"fold": k, "train": train_idx, "val": val_idx, "test": test_idx})
    return folds


def make_random_5fold(df: pd.DataFrame) -> list[dict[str, np.ndarray]]:
    """Cyclic 5-fold StratifiedKFold (60% train / 20% val / 20% test)."""
    y = df["effective_label"].to_numpy()
    idx_all = np.arange(len(df))
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    partitions = [test_idx for _, test_idx in skf.split(idx_all, y)]
    return _cyclic_folds_from_partitions(partitions)


def make_group_5fold(df: pd.DataFrame, groups: np.ndarray) -> list[dict[str, np.ndarray]]:
    """Cyclic 5-fold StratifiedGroupKFold (60% train / 20% val / 20% test)."""
    y = df["effective_label"].to_numpy()
    idx_all = np.arange(len(df))
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    partitions = [test_idx for _, test_idx in sgkf.split(idx_all, y, groups)]
    return _cyclic_folds_from_partitions(partitions)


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

    # 1. TrashNet: Primary = SSCD >= 0.60 AND DINOv2 >= 0.84 (+ manual duplicate/uncertain union, 100% recall)
    tn_df, tn_emb, tn_dino = load_dataset_manifest("trashnet")
    tn_manual_edges = load_manual_grouping_edges("trashnet", tn_df)
    tn_groups_primary = sscd_dino_groups(tn_emb, tn_dino, t_sscd=0.60, t_dino=0.84, extra_edges=tn_manual_edges)
    tn_groups_s70 = sscd_groups(tn_emb, threshold=0.70, mean_center=False, extra_edges=tn_manual_edges)
    all_summaries["trashnet_random_5fold"] = verify_and_save_regime(
        "trashnet", "random_5fold", tn_df, make_random_5fold(tn_df), tn_groups_primary, enforce_zero_group_overlap=False
    )
    all_summaries["trashnet_group_sscd060_dino084_5fold"] = verify_and_save_regime(
        "trashnet", "group_sscd060_dino084_5fold", tn_df, make_group_5fold(tn_df, tn_groups_primary), tn_groups_primary, enforce_zero_group_overlap=True
    )
    all_summaries["trashnet_group_sscd070_5fold"] = verify_and_save_regime(
        "trashnet", "group_sscd070_5fold", tn_df, make_group_5fold(tn_df, tn_groups_s70), tn_groups_s70, enforce_zero_group_overlap=True
    )

    # 2. RealWaste: Primary = SSCD >= 0.60 AND DINOv2 >= 0.84 (+ manual duplicate/uncertain union, 100% recall)
    rw_df, rw_emb, rw_dino = load_dataset_manifest("realwaste")
    rw_manual_edges = load_manual_grouping_edges("realwaste", rw_df)
    rw_groups_primary = sscd_dino_groups(rw_emb, rw_dino, t_sscd=0.60, t_dino=0.84, extra_edges=rw_manual_edges)
    rw_groups_s70 = sscd_groups(rw_emb, threshold=0.70, mean_center=False, extra_edges=rw_manual_edges)
    all_summaries["realwaste_random_5fold"] = verify_and_save_regime(
        "realwaste", "random_5fold", rw_df, make_random_5fold(rw_df), rw_groups_primary, enforce_zero_group_overlap=False
    )
    all_summaries["realwaste_group_sscd060_dino084_5fold"] = verify_and_save_regime(
        "realwaste", "group_sscd060_dino084_5fold", rw_df, make_group_5fold(rw_df, rw_groups_primary), rw_groups_primary, enforce_zero_group_overlap=True
    )
    all_summaries["realwaste_group_sscd070_5fold"] = verify_and_save_regime(
        "realwaste", "group_sscd070_5fold", rw_df, make_group_5fold(rw_df, rw_groups_s70), rw_groups_s70, enforce_zero_group_overlap=True
    )

    # 3. MMoRWaD
    mm_df, mm_emb, _ = load_dataset_manifest("mmorwad")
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
