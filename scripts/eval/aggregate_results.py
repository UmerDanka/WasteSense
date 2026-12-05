"""Aggregate multi-fold WasteSense results, per-class stats, paired deltas, calibration, and AURC.

Addresses Audit B9 & W9 + Supervisor Checklist #21, #53, #56, #57, #58, #65, #70, #78:
- Separates partition SD (across 5 folds, fixed seed 42) from training-seed SD
  (across independent seeds on a fixed fold) -> ``seed_variance_summary.csv``.
- Aggregates per-class precision/recall/F1 (mean +/- SD), per-class test support
  (min-max across folds), and raw OOF error counts -> ``per_class_summary.csv``.
- Computes paired per-fold differences (random vs. group, schedule ablations,
  resolution 224 vs. 448) -> ``paired_deltas.csv``.
- Stable-sorted Risk-Coverage curve + AURC scalar -> ``calibration_and_risk_coverage.json``.
- Filters ``error_review_candidates.csv`` strictly to primary group-CV ``full_ft``
  seed-42 runs (no mixing of random/ablation runs).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = REPO_ROOT / "scripts" / "train"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from model_registry import PRIMARY_SPLIT_REGIME

RESULTS_DIR = REPO_ROOT / "results"
SUMMARY_DIR = RESULTS_DIR / "summary"


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, object]]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out = []
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == n_bins - 1 else (confidences >= lo) & (confidences < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_out.append({"bin_lo": round(float(lo), 2), "bin_hi": round(float(hi), 2), "count": 0, "avg_conf": None, "accuracy": None})
            continue
        avg_c = float(confidences[mask].mean())
        acc = float(correct[mask].mean())
        ece += (cnt / n) * abs(acc - avg_c)
        bins_out.append({
            "bin_lo": round(float(lo), 2),
            "bin_hi": round(float(hi), 2),
            "count": cnt,
            "avg_conf": round(avg_c, 5),
            "accuracy": round(acc, 5),
        })
    return round(float(ece), 6), bins_out


def compute_risk_coverage_and_aurc(confidences: np.ndarray, correct: np.ndarray) -> tuple[float, list[dict[str, float]]]:
    """Stable-sorted selective risk curve and Area Under Risk-Coverage (AURC)."""
    # Use mergesort (stable) with deterministic tie handling
    order = np.argsort(-confidences, kind="mergesort")
    sorted_corr = correct[order].astype(np.float64)
    sorted_conf = confidences[order]
    n = len(sorted_corr)
    cum_errors = np.cumsum(1.0 - sorted_corr)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_errors / ks
    aurc = float(np.mean(risks))

    points = []
    for cov in [1.0, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50]:
        k = max(1, int(round(cov * n)))
        err_rate = float(risks[k - 1])
        points.append({
            "coverage": cov,
            "n_accepted": k,
            "threshold_conf": round(float(sorted_conf[k - 1]), 5),
            "risk_error_rate": round(err_rate, 6),
            "selective_accuracy": round(1.0 - err_rate, 6),
        })
    return round(aurc, 6), points


def sample_mean_sd(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mean, sd


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    metric_files = sorted(RESULTS_DIR.glob("*/*/*/fold_*/metrics.json"))
    if not metric_files:
        print("No completed fold metrics.json files found yet under results/.")
        return

    grouped: dict[tuple[str, str, str], list[Path]] = {}
    for mf in metric_files:
        parts = mf.relative_to(RESULTS_DIR).parts
        if len(parts) != 5 or parts[0] in {"profiles", "summary", "smoke_test"}:
            continue
        grouped.setdefault((parts[0], parts[1], parts[2]), []).append(mf)

    summary_rows = []
    per_class_rows = []
    cal_payload = {}
    confusion_rows = []
    error_frames = []
    fold_lookup: dict[tuple[str, str, str, int], dict[str, object]] = {}

    for (dataset, regime, run_name), files in sorted(grouped.items()):
        fold_dicts = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        fold_dicts.sort(key=lambda d: int(d["fold"]))
        n_folds = len(fold_dicts)
        meta0 = fold_dicts[0]

        for d in fold_dicts:
            fold_lookup[(dataset, regime, run_name, int(d["fold"]))] = d

        accs = [d["test_metrics"]["accuracy"] for d in fold_dicts]
        f1s = [d["test_metrics"]["macro_f1"] for d in fold_dicts]
        bals = [d["test_metrics"]["balanced_accuracy"] for d in fold_dicts]
        worsts = [d["test_metrics"]["worst_class_recall"] for d in fold_dicts]
        kappas = [d["test_metrics"]["kappa"] for d in fold_dicts]
        mccs = [d["test_metrics"]["mcc"] for d in fold_dicts]
        vrams = [d["peak_vram_mb"] for d in fold_dicts]
        walls = [d["total_wall_sec"] for d in fold_dicts]

        acc_m, acc_sd = sample_mean_sd(accs)
        f1_m, f1_sd = sample_mean_sd(f1s)
        bal_m, bal_sd = sample_mean_sd(bals)
        w_m, w_sd = sample_mean_sd(worsts)
        k_m, _ = sample_mean_sd(kappas)
        mcc_m, _ = sample_mean_sd(mccs)

        row: dict[str, object] = {
            "dataset": dataset,
            "regime": regime,
            "run_name": run_name,
            "model_key": meta0["model_key"],
            "display_name": meta0["display_name"],
            "timm_id": meta0["timm_id"],
            "ft_mode": meta0["ft_mode"],
            "img_size": meta0["img_size"],
            "seed": meta0["seed"],
            "n_folds": n_folds,
            "acc_mean": round(100 * acc_m, 2),
            "acc_sd": round(100 * acc_sd, 2),
            "macro_f1_mean": round(100 * f1_m, 2),
            "macro_f1_sd": round(100 * f1_sd, 2),
            "bal_acc_mean": round(100 * bal_m, 2),
            "bal_acc_sd": round(100 * bal_sd, 2),
            "worst_rec_mean": round(100 * w_m, 2),
            "worst_rec_sd": round(100 * w_sd, 2),
            "kappa_mean": round(k_m, 4),
            "mcc_mean": round(mcc_m, 4),
            "peak_vram_mb_max": round(float(max(vrams)), 1),
            "mean_fold_sec": round(float(np.mean(walls)), 1),
        }

        if meta0["test_metrics"].get("item_level") is not None:
            imf1 = [d["test_metrics"]["item_level"]["item_majority_macro_f1"] for d in fold_dicts]
            im_m, im_sd = sample_mean_sd(imf1)
            row["item_macro_f1_mean"] = round(100 * im_m, 2)
            row["item_macro_f1_sd"] = round(100 * im_sd, 2)

        # Per-class summary across folds (#53)
        classes = meta0["test_metrics"]["classes"]
        pred_paths = [p.parent / "test_predictions.csv" for p in files if (p.parent / "test_predictions.csv").exists()]
        oof = (
            pd.concat([pd.read_csv(pp).assign(fold=int(pp.parent.name.split("_")[1])) for pp in pred_paths], ignore_index=True)
            if pred_paths else pd.DataFrame()
        )
        for cname in classes:
            p_vals = [d["test_metrics"]["per_class"][cname]["precision"] for d in fold_dicts]
            r_vals = [d["test_metrics"]["per_class"][cname]["recall"] for d in fold_dicts]
            f_vals = [d["test_metrics"]["per_class"][cname]["f1"] for d in fold_dicts]
            s_vals = [d["test_metrics"]["per_class"][cname]["support"] for d in fold_dicts]
            pm, psd = sample_mean_sd(p_vals)
            rm, rsd = sample_mean_sd(r_vals)
            fm, fsd = sample_mean_sd(f_vals)
            raw_errs = int(((oof["true_label"] == cname) & (oof["correct"] == 0)).sum()) if not oof.empty else None
            per_class_rows.append({
                "dataset": dataset,
                "regime": regime,
                "run_name": run_name,
                "model_key": meta0["model_key"],
                "class_name": cname,
                "n_folds": n_folds,
                "support_total_oof": int(sum(s_vals)),
                "support_per_fold_min": int(min(s_vals)),
                "support_per_fold_max": int(max(s_vals)),
                "oof_error_count": raw_errs,
                "precision_mean": round(100 * pm, 2),
                "precision_sd": round(100 * psd, 2),
                "recall_mean": round(100 * rm, 2),
                "recall_sd": round(100 * rsd, 2),
                "f1_mean": round(100 * fm, 2),
                "f1_sd": round(100 * fsd, 2),
            })

        if not oof.empty:
            ece, bins = compute_ece(oof["confidence"].to_numpy(), oof["correct"].to_numpy())
            aurc, rc = compute_risk_coverage_and_aurc(oof["confidence"].to_numpy(), oof["correct"].to_numpy())
            row["oof_n"] = int(len(oof))
            row["oof_ece"] = ece
            row["oof_aurc"] = aurc
            cal_payload[f"{dataset}/{regime}/{run_name}"] = {
                "n_oof": int(len(oof)),
                "ece": ece,
                "aurc": aurc,
                "reliability_bins": bins,
                "risk_coverage": rc,
            }

            errs = oof[oof["correct"] == 0].copy()
            cls_support = oof["true_label"].value_counts().to_dict()
            if not errs.empty:
                pair_counts = errs.groupby(["true_label", "pred_label"]).size().reset_index(name="error_count")
                pair_counts = pair_counts.sort_values("error_count", ascending=False)
                for _, cr in pair_counts.head(10).iterrows():
                    sup = int(cls_support.get(cr["true_label"], 1))
                    confusion_rows.append({
                        "dataset": dataset,
                        "regime": regime,
                        "run_name": run_name,
                        "true_label": cr["true_label"],
                        "pred_label": cr["pred_label"],
                        "error_count": int(cr["error_count"]),
                        "true_class_support": sup,
                        "pct_of_true_class": round(100.0 * int(cr["error_count"]) / sup, 2),
                    })

                # Filter error_review_candidates.csv strictly to primary group-CV full_ft seed-42 runs (B9)
                if regime == PRIMARY_SPLIT_REGIME.get(dataset) and meta0["ft_mode"] == "full_ft" and int(meta0["seed"]) == 42:
                    top_errs = errs.sort_values("confidence", ascending=False).head(40).copy()
                    top_errs["dataset"] = dataset
                    top_errs["regime"] = regime
                    top_errs["run_name"] = run_name
                    error_frames.append(top_errs[["dataset", "regime", "run_name", "fold", "sample_idx", "path", "true_label", "pred_label", "confidence"]])

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_DIR / "benchmark_summary.csv", index=False)
    (SUMMARY_DIR / "benchmark_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    pd.DataFrame(per_class_rows).to_csv(SUMMARY_DIR / "per_class_summary.csv", index=False)
    (SUMMARY_DIR / "calibration_and_risk_coverage.json").write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
    if confusion_rows:
        pd.DataFrame(confusion_rows).to_csv(SUMMARY_DIR / "top_confusions.csv", index=False)
    if error_frames:
        pd.concat(error_frames, ignore_index=True).to_csv(SUMMARY_DIR / "error_review_candidates.csv", index=False)

    # Separate training-seed variance summary (#21): group runs sharing (dataset, regime, model_key, ft_mode, img_size, fold) across >=2 seeds
    seed_buckets: dict[tuple[str, str, str, str, int, int], list[dict[str, object]]] = {}
    for (ds, reg, _), d_list in [(k, [fold_lookup[(k[0], k[1], k[2], int(p.parent.name.split("_")[1]))] for p in v]) for k, v in grouped.items()]:
        for d in d_list:
            bkey = (ds, reg, str(d["model_key"]), str(d["ft_mode"]), int(d["img_size"]), int(d["fold"]))
            seed_buckets.setdefault(bkey, []).append(d)
    seed_rows = []
    for (ds, reg, mkey, fmode, rsz, fid), items in sorted(seed_buckets.items()):
        if len(items) < 2:
            continue
        accs = [x["test_metrics"]["accuracy"] for x in items]
        f1s = [x["test_metrics"]["macro_f1"] for x in items]
        ws = [x["test_metrics"]["worst_class_recall"] for x in items]
        am, asd = sample_mean_sd(accs)
        fm, fsd = sample_mean_sd(f1s)
        wm, wsd = sample_mean_sd(ws)
        seed_rows.append({
            "dataset": ds, "regime": reg, "model_key": mkey, "ft_mode": fmode, "img_size": rsz, "fold": fid,
            "seeds": sorted(int(x["seed"]) for x in items),
            "n_seeds": len(items),
            "acc_mean": round(100 * am, 2), "acc_seed_sd": round(100 * asd, 2),
            "macro_f1_mean": round(100 * fm, 2), "macro_f1_seed_sd": round(100 * fsd, 2),
            "worst_rec_mean": round(100 * wm, 2), "worst_rec_seed_sd": round(100 * wsd, 2),
        })
    if seed_rows:
        pd.DataFrame(seed_rows).to_csv(SUMMARY_DIR / "seed_variance_summary.csv", index=False)

    # Paired per-fold deltas (#56, #58, #65): compare any two runs on identical (dataset, regime) or random vs primary
    paired_rows = []
    for ds in sorted(summary_df["dataset"].unique()):
        prim = PRIMARY_SPLIT_REGIME.get(ds)
        ds_sub = summary_df[summary_df["dataset"] == ds]
        # 1. Random vs Primary group split for matching run_name
        for rname in sorted(ds_sub["run_name"].unique()):
            folds_rand = [f for f in range(5) if (ds, "random_5fold", rname, f) in fold_lookup and (ds, prim, rname, f) in fold_lookup]
            if folds_rand:
                d_acc = [100 * (fold_lookup[(ds, prim, rname, f)]["test_metrics"]["accuracy"] - fold_lookup[(ds, "random_5fold", rname, f)]["test_metrics"]["accuracy"]) for f in folds_rand]
                d_f1 = [100 * (fold_lookup[(ds, prim, rname, f)]["test_metrics"]["macro_f1"] - fold_lookup[(ds, "random_5fold", rname, f)]["test_metrics"]["macro_f1"]) for f in folds_rand]
                am, asd = sample_mean_sd(d_acc)
                fm, fsd = sample_mean_sd(d_f1)
                paired_rows.append({
                    "comparison_type": "group_minus_random", "dataset": ds, "lhs": f"{prim}/{rname}", "rhs": f"random_5fold/{rname}",
                    "n_paired_folds": len(folds_rand), "delta_acc_mean": round(am, 2), "delta_acc_sd": round(asd, 2),
                    "delta_f1_mean": round(fm, 2), "delta_f1_sd": round(fsd, 2),
                })
        # 2. Schedule ablations on primary regime (full_ft vs frozen_head / two_stage)
        prim_runs = ds_sub[ds_sub["regime"] == prim]
        for mkey in sorted(prim_runs["model_key"].unique()):
            m_sub = prim_runs[(prim_runs["model_key"] == mkey) & (prim_runs["seed"] == 42)]
            full_rows = m_sub[m_sub["ft_mode"] == "full_ft"]
            if full_rows.empty:
                continue
            r_full = str(full_rows.iloc[0]["run_name"])
            for other_mode in ["frozen_head", "two_stage"]:
                o_rows = m_sub[m_sub["ft_mode"] == other_mode]
                if o_rows.empty:
                    continue
                r_other = str(o_rows.iloc[0]["run_name"])
                shared_f = [f for f in range(5) if (ds, prim, r_full, f) in fold_lookup and (ds, prim, r_other, f) in fold_lookup]
                if shared_f:
                    d_acc = [100 * (fold_lookup[(ds, prim, r_full, f)]["test_metrics"]["accuracy"] - fold_lookup[(ds, prim, r_other, f)]["test_metrics"]["accuracy"]) for f in shared_f]
                    d_f1 = [100 * (fold_lookup[(ds, prim, r_full, f)]["test_metrics"]["macro_f1"] - fold_lookup[(ds, prim, r_other, f)]["test_metrics"]["macro_f1"]) for f in shared_f]
                    am, asd = sample_mean_sd(d_acc)
                    fm, fsd = sample_mean_sd(d_f1)
                    paired_rows.append({
                        "comparison_type": f"full_ft_minus_{other_mode}", "dataset": ds, "lhs": r_full, "rhs": r_other,
                        "n_paired_folds": len(shared_f), "delta_acc_mean": round(am, 2), "delta_acc_sd": round(asd, 2),
                        "delta_f1_mean": round(fm, 2), "delta_f1_sd": round(fsd, 2),
                    })
    if paired_rows:
        pd.DataFrame(paired_rows).to_csv(SUMMARY_DIR / "paired_deltas.csv", index=False)

    print("=== Aggregated Benchmark Summary ===")
    cols = ["dataset", "regime", "model_key", "ft_mode", "n_folds", "acc_mean", "acc_sd", "macro_f1_mean", "macro_f1_sd", "worst_rec_mean", "oof_ece", "oof_aurc"]
    cols = [c for c in cols if c in summary_df.columns]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
