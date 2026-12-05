"""Aggregate multi-fold WasteSense results, calibration, risk-coverage, and top errors.

Scans ``results/<dataset>/<regime>/<run_name>/fold_*/metrics.json`` and
``test_predictions.csv``, and outputs under ``results/summary/``:
- ``benchmark_summary.csv`` & ``benchmark_summary.json`` (mean +/- sample SD, ddof=1)
- ``calibration_and_risk_coverage.json`` (ECE, reliability bins, risk-coverage points)
- ``top_confusions.csv`` (ranked off-diagonal confusion routes with class support)
- ``error_review_candidates.csv`` (highest-confidence & top-confusion errors for #78)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
SUMMARY_DIR = RESULTS_DIR / "summary"


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out = []
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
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


def compute_risk_coverage(confidences: np.ndarray, correct: np.ndarray) -> list[dict[str, float]]:
    """Compute selective risk (error rate) across confidence-sorted coverage levels."""
    order = np.argsort(-confidences)
    sorted_corr = correct[order]
    sorted_conf = confidences[order]
    n = len(sorted_corr)
    points = []
    for cov in [1.0, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50]:
        k = max(1, int(round(cov * n)))
        err_rate = 1.0 - float(sorted_corr[:k].mean())
        points.append({
            "coverage": cov,
            "n_accepted": k,
            "threshold_conf": round(float(sorted_conf[k - 1]), 5),
            "risk_error_rate": round(err_rate, 6),
            "selective_accuracy": round(1.0 - err_rate, 6),
        })
    return points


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
        # results / dataset / regime / run_name / fold_k / metrics.json
        parts = mf.relative_to(RESULTS_DIR).parts
        if len(parts) != 5 or parts[0] in {"profiles", "summary", "smoke_test"}:
            continue
        key = (parts[0], parts[1], parts[2])
        grouped.setdefault(key, []).append(mf)

    summary_rows = []
    cal_payload = {}
    confusion_rows = []
    error_frames = []

    for (dataset, regime, run_name), files in sorted(grouped.items()):
        fold_dicts = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        fold_dicts.sort(key=lambda d: int(d["fold"]))
        n_folds = len(fold_dicts)
        meta0 = fold_dicts[0]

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

        row = {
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

        # Concatenate out-of-fold predictions for calibration, risk-coverage, and errors
        pred_paths = [p.parent / "test_predictions.csv" for p in files if (p.parent / "test_predictions.csv").exists()]
        if pred_paths:
            oof = pd.concat([pd.read_csv(pp).assign(fold=int(pp.parent.name.split("_")[1])) for pp in pred_paths], ignore_index=True)
            ece, bins = compute_ece(oof["confidence"].to_numpy(), oof["correct"].to_numpy())
            rc = compute_risk_coverage(oof["confidence"].to_numpy(), oof["correct"].to_numpy())
            row["oof_n"] = int(len(oof))
            row["oof_ece"] = ece
            cal_payload[f"{dataset}/{regime}/{run_name}"] = {
                "n_oof": int(len(oof)),
                "ece": ece,
                "reliability_bins": bins,
                "risk_coverage": rc,
            }

            # Ranked off-diagonal confusions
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

                # Collect top high-confidence errors for 2-annotator review (#78)
                top_errs = errs.sort_values("confidence", ascending=False).head(30).copy()
                top_errs["dataset"] = dataset
                top_errs["regime"] = regime
                top_errs["run_name"] = run_name
                error_frames.append(top_errs[["dataset", "regime", "run_name", "fold", "sample_idx", "path", "true_label", "pred_label", "confidence"]])

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_DIR / "benchmark_summary.csv", index=False)
    (SUMMARY_DIR / "benchmark_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    (SUMMARY_DIR / "calibration_and_risk_coverage.json").write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
    if confusion_rows:
        pd.DataFrame(confusion_rows).to_csv(SUMMARY_DIR / "top_confusions.csv", index=False)
    if error_frames:
        pd.concat(error_frames, ignore_index=True).to_csv(SUMMARY_DIR / "error_review_candidates.csv", index=False)

    print("=== Aggregated Benchmark Summary ===")
    cols = ["dataset", "regime", "model_key", "n_folds", "acc_mean", "acc_sd", "macro_f1_mean", "macro_f1_sd", "worst_rec_mean", "oof_ece"]
    cols = [c for c in cols if c in summary_df.columns]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
