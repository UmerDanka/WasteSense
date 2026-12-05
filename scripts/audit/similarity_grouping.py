"""Automated connected-component similarity grouping and MMoRWaD validation.

Uses precomputed SSCD and DINOv2-Small embeddings in ``audit/embeddings/``
without recomputing any embeddings or modifying source datasets.

Outputs under ``audit/grouping/``:
- ``mmorwad_threshold_sweep.csv``: Edge-level and connected-component validation
  against MMoRWaD's 721 physical item IDs (precision, recall, F1, ARI, V-measure).
- ``dataset_grouping_sweep.csv``: Group-size distributions, singleton counts,
  and cross-label group counts across TrashNet, RealWaste, and MMoRWaD.
- ``manual_review_alignment.csv``: Agreement with the 110 preserved manual
  review pairs in ``audit/manual_review.csv``.
- ``summary.json``: Structured summary of baseline pHash vs. embedding rules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, v_measure_score

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = REPO_ROOT / "audit"
EMB_DIR = AUDIT_DIR / "embeddings"
OUT_DIR = AUDIT_DIR / "grouping"

DATASETS = ["trashnet", "realwaste", "mmorwad"]


def load_embeddings_and_manifest(dataset: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load aligned manifest rows and L2-normalized SSCD + DINOv2 embeddings."""
    sscd_npz = np.load(EMB_DIR / f"{dataset}_sscd.npz", allow_pickle=True)
    dino_npz = np.load(EMB_DIR / f"{dataset}_dinov2.npz", allow_pickle=True)

    paths_sscd = [str(p).replace("\\", "/") for p in sscd_npz["paths"]]
    paths_dino = [str(p).replace("\\", "/") for p in dino_npz["paths"]]
    if paths_sscd != paths_dino:
        raise ValueError(f"Path ordering mismatch between SSCD and DINOv2 for {dataset}")

    emb_sscd = sscd_npz["embeddings"].astype(np.float32)
    emb_dino = dino_npz["embeddings"].astype(np.float32)
    # Ensure exact unit L2 norm for cosine similarity
    emb_sscd = emb_sscd / np.clip(np.linalg.norm(emb_sscd, axis=1, keepdims=True), 1e-12, None)
    emb_dino = emb_dino / np.clip(np.linalg.norm(emb_dino, axis=1, keepdims=True), 1e-12, None)

    manifest = pd.read_csv(AUDIT_DIR / dataset / "images.csv")
    manifest["path"] = manifest["path"].astype(str).str.replace("\\", "/", regex=False)

    # Apply the 3 preserved TrashNet exact-conflict label corrections
    if dataset == "trashnet":
        decisions = pd.read_csv(AUDIT_DIR / "exact_conflict_decisions.csv")
        decisions["path"] = decisions["path"].astype(str).str.replace("\\", "/", regex=False)
        label_map = dict(zip(decisions["path"], decisions["effective_label"]))
        manifest["effective_label"] = manifest["path"].map(lambda p: label_map.get(p, None))
        manifest["effective_label"] = manifest["effective_label"].fillna(manifest["label"])
    else:
        manifest["effective_label"] = manifest["label"]

    manifest_idx = manifest.set_index("path")
    aligned = manifest_idx.loc[paths_sscd].reset_index()
    return aligned, emb_sscd, emb_dino


def connected_components_from_edges(n: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Return integer component IDs (0..K-1) for nodes 0..n-1."""
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(zip(rows.tolist(), cols.tolist()))
    comp_ids = np.empty(n, dtype=np.int32)
    for cid, comp in enumerate(nx.connected_components(g)):
        for node in comp:
            comp_ids[node] = cid
    return comp_ids


def pairwise_metrics_from_clusters(true_labels: np.ndarray, pred_clusters: np.ndarray) -> dict[str, float]:
    """Compute exact pairwise precision, recall, F1, ARI, and V-measure for clusters."""
    # Count pairs via contingency table (fast, exact O(n))
    df = pd.DataFrame({"t": true_labels, "p": pred_clusters})
    true_sizes = df.groupby("t").size().to_numpy()
    pred_sizes = df.groupby("p").size().to_numpy()
    cell_sizes = df.groupby(["t", "p"]).size().to_numpy()

    tp = int(np.sum(cell_sizes * (cell_sizes - 1) // 2))
    pos_true = int(np.sum(true_sizes * (true_sizes - 1) // 2))
    pos_pred = int(np.sum(pred_sizes * (pred_sizes - 1) // 2))

    prec = tp / pos_pred if pos_pred > 0 else 1.0
    rec = tp / pos_true if pos_true > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    ari = float(adjusted_rand_score(true_labels, pred_clusters))
    v_meas = float(v_measure_score(true_labels, pred_clusters))
    return {
        "cc_tp_pairs": tp,
        "cc_pred_pairs": pos_pred,
        "cc_true_pairs": pos_true,
        "cc_precision": prec,
        "cc_recall": rec,
        "cc_f1": f1,
        "ari": ari,
        "v_measure": v_meas,
    }


def edge_metrics(true_labels: np.ndarray, rows: np.ndarray, cols: np.ndarray, total_true_pairs: int) -> dict[str, float]:
    """Compute edge-level pairwise precision, recall, and F1."""
    pred_edges = int(len(rows))
    tp_edges = int(np.sum(true_labels[rows] == true_labels[cols])) if pred_edges > 0 else 0
    prec = tp_edges / pred_edges if pred_edges > 0 else 1.0
    rec = tp_edges / total_true_pairs if total_true_pairs > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "edge_tp": tp_edges,
        "edge_pred": pred_edges,
        "edge_precision": prec,
        "edge_recall": rec,
        "edge_f1": f1,
    }


def group_stats(df: pd.DataFrame, comp_ids: np.ndarray) -> dict[str, object]:
    """Summarize connected-component sizes and cross-label groups."""
    tmp = pd.DataFrame({"comp": comp_ids, "label": df["effective_label"].to_numpy()})
    sizes = tmp.groupby("comp").size()
    n_labels = tmp.groupby("comp")["label"].nunique()

    n_total = len(df)
    n_groups = int(len(sizes))
    n_singletons = int((sizes == 1).sum())
    n_multi_groups = int((sizes > 1).sum())
    imgs_in_multi = int(sizes[sizes > 1].sum())
    max_group = int(sizes.max())
    p95_group = float(np.percentile(sizes[sizes > 1], 95)) if n_multi_groups > 0 else 1.0
    cross_label_groups = int((n_labels > 1).sum())
    cross_label_images = int(sizes[n_labels > 1].sum())

    return {
        "n_images": n_total,
        "n_groups": n_groups,
        "n_singletons": n_singletons,
        "n_multi_groups": n_multi_groups,
        "images_in_multi_groups": imgs_in_multi,
        "pct_images_in_multi_groups": round(100.0 * imgs_in_multi / n_total, 2),
        "max_group_size": max_group,
        "p95_multi_group_size": round(p95_group, 2),
        "cross_label_groups": cross_label_groups,
        "cross_label_images": cross_label_images,
    }


def build_rules() -> list[dict[str, object]]:
    """Define threshold rules to sweep."""
    rules: list[dict[str, object]] = []
    for ts in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        rules.append({"rule_name": f"sscd>={ts:.2f}", "mode": "sscd", "t_sscd": ts, "t_dino": None})
    for td in [0.80, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96]:
        rules.append({"rule_name": f"dino>={td:.2f}", "mode": "dino", "t_sscd": None, "t_dino": td})
    for ts in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        for td in [0.75, 0.80, 0.84, 0.86, 0.88, 0.90]:
            rules.append({
                "rule_name": f"sscd>={ts:.2f}_AND_dino>={td:.2f}",
                "mode": "and",
                "t_sscd": ts,
                "t_dino": td,
            })
    for ts, td in [(0.60, 0.90), (0.65, 0.90), (0.65, 0.92), (0.70, 0.90), (0.70, 0.92), (0.75, 0.94)]:
        rules.append({
            "rule_name": f"sscd>={ts:.2f}_OR_dino>={td:.2f}",
            "mode": "or",
            "t_sscd": ts,
            "t_dino": td,
        })
    return rules


def extract_edges(
    sim_sscd: np.ndarray,
    sim_dino: np.ndarray,
    rule: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    """Return upper-triangular edge indices (i < j) matching the rule."""
    mode = rule["mode"]
    ts = rule["t_sscd"]
    td = rule["t_dino"]
    if mode == "sscd":
        mask = sim_sscd >= ts
    elif mode == "dino":
        mask = sim_dino >= td
    elif mode == "and":
        mask = (sim_sscd >= ts) & (sim_dino >= td)
    elif mode == "or":
        mask = (sim_sscd >= ts) | (sim_dino >= td)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    # Keep strictly upper triangle
    rows, cols = np.where(np.triu(mask, k=1))
    return rows, cols


def evaluate_manual_review(
    manual_df: pd.DataFrame,
    sim_lookup: dict[str, tuple[dict[str, int], np.ndarray, np.ndarray]],
    rules: Iterable[dict[str, object]],
) -> pd.DataFrame:
    """Check how candidate rules classify the 110 preserved human-reviewed pairs."""
    records = []
    # Map manual decisions to binary positive (same_object / duplicate) vs negative (different)
    # Inspect unique decisions in manual_review.csv
    pos_decisions = {"exact_duplicate", "near_duplicate", "same_object", "duplicate", "same_item"}

    eval_rows = []
    for _, r in manual_df.iterrows():
        ds = str(r["dataset"]).lower()
        if ds not in sim_lookup:
            continue
        p2i, s_mat, d_mat = sim_lookup[ds]
        pa = str(r["path_a"]).replace("\\", "/")
        pb = str(r["path_b"]).replace("\\", "/")
        if pa not in p2i or pb not in p2i:
            continue
        ia, ib = p2i[pa], p2i[pb]
        dec = str(r["decision"]).strip().lower()
        eval_rows.append({
            "dataset": ds,
            "decision": dec,
            "is_pos": dec in pos_decisions,
            "sscd": float(s_mat[ia, ib]),
            "dino": float(d_mat[ia, ib]),
        })
    edf = pd.DataFrame(eval_rows)
    if edf.empty:
        return pd.DataFrame()

    for rule in rules:
        mode, ts, td = rule["mode"], rule["t_sscd"], rule["t_dino"]
        if mode == "sscd":
            pred = edf["sscd"] >= ts
        elif mode == "dino":
            pred = edf["dino"] >= td
        elif mode == "and":
            pred = (edf["sscd"] >= ts) & (edf["dino"] >= td)
        else:
            pred = (edf["sscd"] >= ts) | (edf["dino"] >= td)

        tp = int((pred & edf["is_pos"]).sum())
        fp = int((pred & ~edf["is_pos"]).sum())
        fn = int((~pred & edf["is_pos"]).sum())
        tn = int((~pred & ~edf["is_pos"]).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        records.append({
            "rule_name": rule["rule_name"],
            "n_pairs": len(edf),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        })
    return pd.DataFrame(records)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rules = build_rules()

    data_cache: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    sim_lookup: dict[str, tuple[dict[str, int], np.ndarray, np.ndarray]] = {}

    for ds in DATASETS:
        df, emb_s, emb_d = load_embeddings_and_manifest(ds)
        sim_s = emb_s @ emb_s.T
        sim_d = emb_d @ emb_d.T
        data_cache[ds] = (df, sim_s, sim_d)
        sim_lookup[ds] = ({p: i for i, p in enumerate(df["path"].tolist())}, sim_s, sim_d)
        print(f"Loaded {ds}: {len(df)} images")

    # 1. Full MMoRWaD validation sweep against 721 physical item IDs
    mm_df, mm_s, mm_d = data_cache["mmorwad"]
    true_items = mm_df["item_name"].astype(str).to_numpy()
    item_sizes = pd.Series(true_items).value_counts().to_numpy()
    total_true_pairs = int(np.sum(item_sizes * (item_sizes - 1) // 2))
    print(f"MMoRWaD ground truth: {len(item_sizes)} unique items, {total_true_pairs} same-item pairs")

    mm_records = []
    for rule in rules:
        rows, cols = extract_edges(mm_s, mm_d, rule)
        e_met = edge_metrics(true_items, rows, cols, total_true_pairs)
        comp_ids = connected_components_from_edges(len(mm_df), rows, cols)
        c_met = pairwise_metrics_from_clusters(true_items, comp_ids)
        g_stat = group_stats(mm_df, comp_ids)
        mm_records.append({
            "rule_name": rule["rule_name"],
            "mode": rule["mode"],
            "t_sscd": rule["t_sscd"],
            "t_dino": rule["t_dino"],
            **e_met,
            **c_met,
            **g_stat,
        })

    mm_sweep = pd.DataFrame(mm_records).sort_values("cc_f1", ascending=False)
    mm_sweep.to_csv(OUT_DIR / "mmorwad_threshold_sweep.csv", index=False)

    # Select top operating points + clean interpretable baselines for cross-dataset comparison
    top_names = list(dict.fromkeys(
        mm_sweep.head(10)["rule_name"].tolist()
        + [
            "sscd>=0.50", "sscd>=0.55", "sscd>=0.60", "sscd>=0.65", "sscd>=0.70",
            "dino>=0.86", "dino>=0.88", "dino>=0.90", "dino>=0.92",
            "sscd>=0.50_AND_dino>=0.80", "sscd>=0.50_AND_dino>=0.84",
            "sscd>=0.55_AND_dino>=0.80", "sscd>=0.55_AND_dino>=0.84",
            "sscd>=0.60_AND_dino>=0.80", "sscd>=0.60_AND_dino>=0.84",
            "sscd>=0.65_AND_dino>=0.84", "sscd>=0.65_AND_dino>=0.86",
            "sscd>=0.65_OR_dino>=0.90", "sscd>=0.70_OR_dino>=0.92",
        ]
    ))
    selected_rules = [r for r in rules if r["rule_name"] in set(top_names)]

    ds_records = []
    for ds in DATASETS:
        df, sim_s, sim_d = data_cache[ds]
        for rule in selected_rules:
            rows, cols = extract_edges(sim_s, sim_d, rule)
            comp_ids = connected_components_from_edges(len(df), rows, cols)
            g_stat = group_stats(df, comp_ids)
            ds_records.append({
                "dataset": ds,
                "rule_name": rule["rule_name"],
                "n_edges": int(len(rows)),
                **g_stat,
            })
    ds_sweep = pd.DataFrame(ds_records)
    ds_sweep.to_csv(OUT_DIR / "dataset_grouping_sweep.csv", index=False)

    # 3. Manual review alignment (110 preserved pairs)
    manual_df = pd.read_csv(AUDIT_DIR / "manual_review.csv")
    manual_align = evaluate_manual_review(manual_df, sim_lookup, selected_rules)
    manual_align.to_csv(OUT_DIR / "manual_review_alignment.csv", index=False)

    # 4. Summary JSON
    mm_audit = json.loads((AUDIT_DIR / "mmorwad" / "summary.json").read_text(encoding="utf-8"))
    phash_prec = mm_audit["near_same_item_pairs"] / mm_audit["near_candidate_pairs"]
    phash_rec = mm_audit["near_same_item_pairs"] / total_true_pairs
    phash_f1 = 2 * phash_prec * phash_rec / (phash_prec + phash_rec)

    best_cc = mm_sweep.iloc[0].to_dict()
    best_high_prec = mm_sweep[mm_sweep["cc_precision"] >= 0.90].iloc[0].to_dict() if (mm_sweep["cc_precision"] >= 0.90).any() else None
    best_95_prec = mm_sweep[mm_sweep["cc_precision"] >= 0.95].iloc[0].to_dict() if (mm_sweep["cc_precision"] >= 0.95).any() else None

    summary = {
        "mmorwad_ground_truth": {
            "n_images": int(len(mm_df)),
            "unique_items": int(len(item_sizes)),
            "same_item_pairs": total_true_pairs,
            "total_pairs": int(len(mm_df) * (len(mm_df) - 1) // 2),
        },
        "phash_baseline_mmorwad": {
            "phash_threshold": mm_audit["phash_threshold"],
            "candidate_pairs": mm_audit["near_candidate_pairs"],
            "same_item_pairs": mm_audit["near_same_item_pairs"],
            "precision": round(phash_prec, 6),
            "recall": round(phash_rec, 6),
            "f1": round(phash_f1, 6),
        },
        "best_cc_f1_rule": best_cc,
        "best_cc_prec90_rule": best_high_prec,
        "best_cc_prec95_rule": best_95_prec,
        "manual_review_decision_counts": manual_df["decision"].value_counts().to_dict(),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 5. Mean-centered MMoRWaD validation (removes static RVM chamber background vector)
    mm_s_emb = np.load(EMB_DIR / "mmorwad_sscd.npz")["embeddings"].astype(np.float32)
    mm_d_emb = np.load(EMB_DIR / "mmorwad_dinov2.npz")["embeddings"].astype(np.float32)
    mm_s_emb /= np.clip(np.linalg.norm(mm_s_emb, axis=1, keepdims=True), 1e-12, None)
    mm_d_emb /= np.clip(np.linalg.norm(mm_d_emb, axis=1, keepdims=True), 1e-12, None)
    mm_sc = mm_s_emb - mm_s_emb.mean(axis=0, keepdims=True)
    mm_sc /= np.clip(np.linalg.norm(mm_sc, axis=1, keepdims=True), 1e-12, None)
    mm_dc = mm_d_emb - mm_d_emb.mean(axis=0, keepdims=True)
    mm_dc /= np.clip(np.linalg.norm(mm_dc, axis=1, keepdims=True), 1e-12, None)
    sim_sc, sim_dc = mm_sc @ mm_sc.T, mm_dc @ mm_dc.T

    centered_specs = [
        ("centered_sscd>=0.50", sim_sc >= 0.50),
        ("centered_sscd>=0.55", sim_sc >= 0.55),
        ("centered_sscd>=0.60", sim_sc >= 0.60),
        ("centered_sscd>=0.65", sim_sc >= 0.65),
        ("centered_sscd>=0.70", sim_sc >= 0.70),
        ("centered_sscd>=0.50_AND_dino>=0.65", (sim_sc >= 0.50) & (sim_dc >= 0.65)),
        ("centered_sscd>=0.55_AND_dino>=0.65", (sim_sc >= 0.55) & (sim_dc >= 0.65)),
        ("centered_sscd>=0.55_AND_dino>=0.70", (sim_sc >= 0.55) & (sim_dc >= 0.70)),
        ("centered_sscd>=0.60_AND_dino>=0.70", (sim_sc >= 0.60) & (sim_dc >= 0.70)),
    ]
    centered_rows = []
    for cname, mask in centered_specs:
        rows, cols = np.where(np.triu(mask, k=1))
        e_met = edge_metrics(true_items, rows, cols, total_true_pairs)
        comp_ids = connected_components_from_edges(len(mm_df), rows, cols)
        c_met = pairwise_metrics_from_clusters(true_items, comp_ids)
        g_stat = group_stats(mm_df, comp_ids)
        centered_rows.append({"rule_name": cname, **e_met, **c_met, **g_stat})
    centered_df = pd.DataFrame(centered_rows).sort_values("cc_f1", ascending=False)
    centered_df.to_csv(OUT_DIR / "mmorwad_centered_sweep.csv", index=False)

    # 6. Targeted cross-label conflict extraction on TrashNet & RealWaste
    conflict_rows = []
    for ds in ["trashnet", "realwaste"]:
        df, sim_s, sim_d = data_cache[ds]
        for rname, mask in [
            ("sscd>=0.70", sim_s >= 0.70),
            ("sscd>=0.65", sim_s >= 0.65),
            ("sscd>=0.60_AND_dino>=0.84", (sim_s >= 0.60) & (sim_d >= 0.84)),
        ]:
            rows, cols = np.where(np.triu(mask, k=1))
            comp_ids = connected_components_from_edges(len(df), rows, cols)
            for cid in np.unique(comp_ids):
                nodes = np.where(comp_ids == cid)[0]
                labels = sorted(set(df.loc[nodes, "effective_label"]))
                if len(labels) > 1:
                    for i_idx in range(len(nodes)):
                        for j_idx in range(i_idx + 1, len(nodes)):
                            u, v = int(nodes[i_idx]), int(nodes[j_idx])
                            la = df.loc[u, "effective_label"]
                            lb = df.loc[v, "effective_label"]
                            if la != lb:
                                conflict_rows.append({
                                    "dataset": ds,
                                    "rule_name": rname,
                                    "group_size": int(len(nodes)),
                                    "path_a": df.loc[u, "path"],
                                    "label_a": la,
                                    "path_b": df.loc[v, "path"],
                                    "label_b": lb,
                                    "sscd_sim": round(float(sim_s[u, v]), 4),
                                    "dino_sim": round(float(sim_d[u, v]), 4),
                                })
    conflicts_df = pd.DataFrame(conflict_rows)
    conflicts_df.to_csv(OUT_DIR / "targeted_label_conflicts.csv", index=False)

    print("\n=== MMoRWaD Mean-Centered Connected-Component Validation ===")
    cols_show = [
        "rule_name", "edge_precision", "edge_recall", "cc_precision", "cc_recall",
        "cc_f1", "ari", "n_groups", "max_group_size", "cross_label_groups",
    ]
    print(centered_df[cols_show].to_string(index=False))

    print("\n=== Targeted Cross-Label Conflicts (TrashNet & RealWaste) ===")
    if conflicts_df.empty:
        print("None")
    else:
        print(conflicts_df.to_string(index=False))


if __name__ == "__main__":
    main()
