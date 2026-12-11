"""Generate publication-grade LaTeX tables and vector/compressed figures for WasteSense.

Reads structured outputs from ``audit/``, ``splits/``, and ``results/`` and writes:
- ``Paper/generated/tab_*.tex`` for inclusion via ``\\input{generated/...}``
- ``Paper/Figure/fig_*.pdf``, ``fig_architecture.svg``, and ``dataset_rep.jpg``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = REPO_ROOT / "audit"
SPLITS_DIR = REPO_ROOT / "splits"
RESULTS_DIR = REPO_ROOT / "results"
GENERATED_DIR = REPO_ROOT / "Paper" / "generated"
FIGURE_DIR = REPO_ROOT / "Paper" / "Figure"

DATASET_ORDER = ["trashnet", "realwaste", "mmorwad"]
DATASET_DISPLAY = {
    "trashnet": "TrashNet",
    "realwaste": "RealWaste",
    "mmorwad": "MMoRWaD",
}
PRIMARY_REGIME = {
    "trashnet": "group_sscd060_dino084_5fold",
    "realwaste": "group_sscd060_dino084_5fold",
    "mmorwad": "group_item_5fold",
}
PRIMARY_RUN = "eva02_base_448_full_ft_r448_s42"

MODEL_ORDER = [
    "eva02_base_448_full_ft_r448_s42",
    "siglip2_base_512_full_ft_r512_s42",
    "siglip2_base_384_full_ft_r384_s42",
    "dinov3_base_full_ft_r256_s42",
    "convnextv2_base_384_full_ft_r384_s42",
    "eva02_base_full_ft_r224_s42",
    "siglip2_base_full_ft_r256_s42",
    "convnextv2_base_full_ft_r224_s42",
    "vit_b16_full_ft_r224_s42",
    "mobilenetv4_full_ft_r256_s42",
]

RUN_DISPLAY = {
    "eva02_base_448_full_ft_r448_s42": "EVA-02 Base (448px)",
    "eva02_base_full_ft_r224_s42": "EVA-02 Base (224px)",
    "siglip2_base_512_full_ft_r512_s42": "SigLIP 2-Base (512px)",
    "siglip2_base_384_full_ft_r384_s42": "SigLIP 2-Base (384px)",
    "siglip2_base_full_ft_r256_s42": "SigLIP 2-Base (256px)",
    "dinov3_base_full_ft_r256_s42": "DINOv3-Base (256px)",
    "convnextv2_base_384_full_ft_r384_s42": "ConvNeXt V2-Base (384px)",
    "convnextv2_base_full_ft_r224_s42": "ConvNeXt V2-Base (224px)",
    "vit_b16_full_ft_r224_s42": "ViT-B/16 (224px)",
    "mobilenetv4_full_ft_r256_s42": "MobileNetV4-Conv-M (256px)",
}

RUN_SHORT = {
    "eva02_base_448_full_ft_r448_s42": "EVA-02@448",
    "eva02_base_full_ft_r224_s42": "EVA-02@224",
    "siglip2_base_512_full_ft_r512_s42": "SigLIP2@512",
    "siglip2_base_384_full_ft_r384_s42": "SigLIP2@384",
    "siglip2_base_full_ft_r256_s42": "SigLIP2@256",
    "dinov3_base_full_ft_r256_s42": "DINOv3@256",
    "convnextv2_base_384_full_ft_r384_s42": "ConvNeXtV2@384",
    "convnextv2_base_full_ft_r224_s42": "ConvNeXtV2@224",
    "vit_b16_full_ft_r224_s42": "ViT-B/16@224",
    "mobilenetv4_full_ft_r256_s42": "MobileNetV4@256",
}

FAMILY_STYLE = {
    "EVA-02": ("#C0392B", "o"),
    "SigLIP 2": ("#0072B2", "s"),
    "DINOv3": ("#009E73", "D"),
    "ConvNeXt V2": ("#E69F00", "^"),
    "ViT-B/16": ("#7E57C2", "P"),
    "MobileNetV4": ("#546E7A", "X"),
}

CLASS_DISPLAY = {
    "cardboard": "Cardboard",
    "glass": "Glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
    "trash": "Trash",
    "paper_cardboard": "Paper/Cardboard",
    "composite": "Composite",
    "Cardboard": "Cardboard",
    "Food Organics": "Food Organics",
    "Glass": "Glass",
    "Metal": "Metal",
    "Miscellaneous Trash": "Misc. Trash",
    "Paper": "Paper",
    "Plastic": "Plastic",
    "Textile Trash": "Textile Trash",
    "Vegetation": "Vegetation",
}

CROSS_PAIR_ORDER = [
    ("realwaste", "trashnet"),
    ("mmorwad", "trashnet"),
    ("trashnet", "realwaste"),
    ("mmorwad", "realwaste"),
    ("trashnet", "mmorwad"),
    ("realwaste", "mmorwad"),
]

CROSS_MODELS = [
    "eva02_base_448",
    "siglip2_base_512",
    "siglip2_base_384",
    "dinov3_base",
    "convnextv2_base_384",
    "mobilenetv4",
]

MODEL_KEY_TO_RUN = {
    "eva02_base_448": "eva02_base_448_full_ft_r448_s42",
    "eva02_base": "eva02_base_full_ft_r224_s42",
    "siglip2_base_512": "siglip2_base_512_full_ft_r512_s42",
    "siglip2_base_384": "siglip2_base_384_full_ft_r384_s42",
    "siglip2_base": "siglip2_base_full_ft_r256_s42",
    "dinov3_base": "dinov3_base_full_ft_r256_s42",
    "convnextv2_base_384": "convnextv2_base_384_full_ft_r384_s42",
    "convnextv2_base": "convnextv2_base_full_ft_r224_s42",
    "vit_b16": "vit_b16_full_ft_r224_s42",
    "mobilenetv4": "mobilenetv4_full_ft_r256_s42",
}

CAT_DISPLAY = {
    "clear_prediction_error": "Clear Prediction\nError",
    "visual_ambiguity": "Visual\nAmbiguity",
    "possible_label_issue": "Possible Label\nIssue",
    "mixed_materials": "Mixed\nMaterials",
}


def apply_pub_style() -> None:
    """Configure consistent publication matplotlib typography and layout defaults."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.titlesize": 11.5,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def ensure_dirs() -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def _cls(name: str) -> str:
    return CLASS_DISPLAY.get(name, name.replace("_", " ").title())


def _ds(name: str) -> str:
    return DATASET_DISPLAY.get(name, name.title())


def _family_of(run_name: str) -> str:
    if run_name.startswith("eva02"):
        return "EVA-02"
    if run_name.startswith("siglip2"):
        return "SigLIP 2"
    if run_name.startswith("dinov3"):
        return "DINOv3"
    if run_name.startswith("convnextv2"):
        return "ConvNeXt V2"
    if run_name.startswith("vit_b16"):
        return "ViT-B/16"
    return "MobileNetV4"


def _ms(row: dict | pd.Series, mean_col: str, sd_col: str, digits: int = 2) -> str:
    return f"{float(row[mean_col]):.{digits}f} $\\pm$ {float(row[sd_col]):.{digits}f}"


def _summary_df() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "summary" / "benchmark_summary.csv")


def _profile_data() -> dict:
    return json.loads((RESULTS_DIR / "profiles" / "local_rtx3060_profile.json").read_text(encoding="utf-8"))


def _profile_lookup() -> dict[tuple[str, int], dict]:
    return {(p["model_key"], int(p["img_size"])): p for p in _profile_data()["profiles"]}


def _fold_json(dataset: str, regime: str, run_name: str, fold: int) -> dict:
    p = RESULTS_DIR / dataset / regime / run_name / f"fold_{fold}" / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _fold_metrics(dataset: str, regime: str, run_name: str) -> list[dict]:
    out = []
    for fold in range(5):
        p = RESULTS_DIR / dataset / regime / run_name / f"fold_{fold}" / "metrics.json"
        if not p.exists():
            return []
        out.append(json.loads(p.read_text(encoding="utf-8"))["test_metrics"])
    return out


def _paired_delta(a_vals: Iterable[float], b_vals: Iterable[float]) -> tuple[float, float]:
    d = [float(y) - float(x) for x, y in zip(a_vals, b_vals)]
    return float(np.mean(d)), float(np.std(d, ddof=1)) if len(d) > 1 else 0.0


def _compute_in_domain_canonical_oof() -> dict[tuple[str, str, int], float]:
    """Compute in-domain canonical OOF masked macro-F1 (%) on exact same class mappings as cross_dataset_eval."""
    maps = {
        ("trashnet", 5): {"cardboard": "cardboard", "glass": "glass", "metal": "metal", "paper": "paper", "plastic": "plastic"},
        ("realwaste", 5): {"Cardboard": "cardboard", "Glass": "glass", "Metal": "metal", "Paper": "paper", "Plastic": "plastic"},
        ("trashnet", 4): {"cardboard": "paper_cardboard", "paper": "paper_cardboard", "glass": "glass", "metal": "metal", "plastic": "plastic"},
        ("realwaste", 4): {"Cardboard": "paper_cardboard", "Paper": "paper_cardboard", "Glass": "glass", "Metal": "metal", "Plastic": "plastic"},
        ("mmorwad", 4): {"paper_cardboard": "paper_cardboard", "glass": "glass", "metal": "metal", "plastic": "plastic"},
    }
    from sklearn.metrics import f1_score

    out: dict[tuple[str, str, int], float] = {}
    for mkey in CROSS_MODELS:
        run_name = MODEL_KEY_TO_RUN[mkey]
        for (ds, nc), cmap in maps.items():
            dfs = [
                pd.read_csv(RESULTS_DIR / ds / PRIMARY_REGIME[ds] / run_name / f"fold_{f}" / "test_predictions.csv")
                for f in range(5)
            ]
            df = pd.concat(dfs, ignore_index=True)
            df = df[df["true_label"].isin(cmap)].copy()
            y_true = df["true_label"].map(cmap).tolist()
            classes = sorted(set(cmap.values()))
            cprobs = np.zeros((len(df), len(classes)), dtype=np.float64)
            for ci, cname in enumerate(classes):
                for raw_l, mapped_l in cmap.items():
                    if mapped_l == cname and f"prob_{raw_l}" in df.columns:
                        cprobs[:, ci] += df[f"prob_{raw_l}"].values
            y_pred = [classes[i] for i in cprobs.argmax(axis=1)]
            out[(mkey, ds, nc)] = 100.0 * float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    return out


def inspect_inputs() -> dict[str, object]:
    audit_summaries = sorted(str(p.relative_to(REPO_ROOT)) for p in AUDIT_DIR.rglob("*.json")) if AUDIT_DIR.exists() else []
    result_files = sorted(str(p.relative_to(REPO_ROOT)) for p in RESULTS_DIR.rglob("*.json")) if RESULTS_DIR.exists() else []
    existing_tabs = sorted(str(p.relative_to(REPO_ROOT)) for p in GENERATED_DIR.glob("tab_*.tex")) if GENERATED_DIR.exists() else []
    return {
        "repo_root": str(REPO_ROOT),
        "paper_tex_exists": (REPO_ROOT / "Paper" / "WasteSense.tex").exists(),
        "audit_json_count": len(audit_summaries),
        "split_summary_exists": (SPLITS_DIR / "summary.json").exists(),
        "result_json_count": len(result_files),
        "generated_tables": existing_tabs,
    }


# ---------------------------------------------------------------------------
# TABLE BUILDERS
# ---------------------------------------------------------------------------

def _build_tab_datasets() -> Path | None:
    audit = json.loads((AUDIT_DIR / "summary.json").read_text(encoding="utf-8"))
    splits = json.loads((SPLITS_DIR / "summary.json").read_text(encoding="utf-8"))

    def avg_counts(sp: dict) -> tuple[int, int, int]:
        n = len(sp["folds"])
        return (
            round(sum(f["n_train"] for f in sp["folds"]) / n),
            round(sum(f["n_val"] for f in sp["folds"]) / n),
            round(sum(f["n_test"] for f in sp["folds"]) / n),
        )

    tn_sp = splits["trashnet_group_sscd060_dino084_5fold"]
    rw_sp = splits["realwaste_group_sscd060_dino084_5fold"]
    mm_sp = splits["mmorwad_group_item_5fold"]
    tn_c = avg_counts(tn_sp)
    rw_c = avg_counts(rw_sp)
    mm_c = avg_counts(mm_sp)

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Audited waste-image datasets, provenance, smallest-class support, source grouping, and mean per-fold counts under cyclic 5-fold group cross-validation (60\% train / 20\% validation / 20\% test).}",
        r"\label{tab:datasets}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llllcccc@{}}",
        r"\toprule",
        r"\textbf{Dataset (Source)} & \textbf{Licence} & \textbf{Capture Provenance} & \textbf{Grouping Basis} & \textbf{Images (Raw / Audited)} & \textbf{Classes} & \textbf{Smallest Class (Total; / Fold)} & \textbf{Mean Fold (Train / Val / Test)} \\",
        r"\midrule",
        f"TrashNet (GitHub) \\cite{{thung2016trashnet}} & MIT & Studio white surface & SSCD/DINOv2 + 36 pHash & {audit['trashnet']['readable_images']:,} / {tn_sp['n_images']:,} & 6 & Trash ({audit['trashnet']['class_counts']['trash']}; {tn_sp['class_test_counts_range']['trash'][0]}--{tn_sp['class_test_counts_range']['trash'][1]}) & {tn_c[0]:,} / {tn_c[1]:,} / {tn_c[2]:,} \\\\",
        f"RealWaste (UCI) \\cite{{single2023realwaste}} & CC BY 4.0 & Real-world landfill & SSCD/DINOv2 + 74 pHash & {audit['realwaste']['readable_images']:,} / {rw_sp['n_images']:,} & 9 & Textile Trash ({audit['realwaste']['class_counts']['Textile Trash']}; {rw_sp['class_test_counts_range']['Textile Trash'][0]}--{rw_sp['class_test_counts_range']['Textile Trash'][1]}) & {rw_c[0]:,} / {rw_c[1]:,} / {rw_c[2]:,} \\\\",
        f"MMoRWaD (Zenodo 18364275) \\cite{{kalaitzis2026mmorwad}} & CC BY 4.0 & Static RVM chamber & 721 physical item IDs & {audit['mmorwad']['readable_images']:,} / {mm_sp['n_images']:,} & 5 (18 EU) & Glass ({audit['mmorwad']['class_counts']['glass']}; {mm_sp['class_test_counts_range']['glass'][0]}--{mm_sp['class_test_counts_range']['glass'][1]}) & {mm_c[0]:,} / {mm_c[1]:,} / {mm_c[2]:,} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    out = GENERATED_DIR / "tab_datasets.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_audit_grouping() -> Path | None:
    audit = json.loads((AUDIT_DIR / "summary.json").read_text(encoding="utf-8"))
    splits = json.loads((SPLITS_DIR / "summary.json").read_text(encoding="utf-8"))

    def fold0_stats(ds: str, regime: str) -> tuple[int, int, float]:
        fdf = pd.read_csv(SPLITS_DIR / ds / regime / "fold_0.csv")
        sizes = fdf.groupby("group_id").size()
        n_multi = int((sizes > 1).sum())
        imgs_multi = int(sizes[sizes > 1].sum())
        return n_multi, imgs_multi, 100.0 * imgs_multi / len(fdf)

    tn_nm, tn_im, tn_pm = fold0_stats("trashnet", PRIMARY_REGIME["trashnet"])
    rw_nm, rw_im, rw_pm = fold0_stats("realwaste", PRIMARY_REGIME["realwaste"])
    mm_nm, mm_im, mm_pm = fold0_stats("mmorwad", PRIMARY_REGIME["mmorwad"])

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Image-level duplicate audit, grouping counts, cross-dataset overlap check, and mean test-set leakage under random versus group-aware 5-fold cross-validation.}",
        r"\label{tab:audit_grouping}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Exact Copies} & \textbf{pHash Reviewed} & \textbf{Grouping Basis} & \textbf{Grouped Images} & \textbf{Random Leakage} & \textbf{Group Leakage} \\",
        r"\midrule",
        f"TrashNet & {audit['trashnet']['exact_pixel_extra_copies']} (removed) & {audit['trashnet']['near_candidate_pairs']:,} & SSCD $\\ge 0.60 \\land$ DINOv2 $\\ge 0.84$ + manual & {tn_im} ({tn_pm:.2f}\\%, {tn_nm} groups) & {splits['trashnet_random_5fold']['mean_leaked_test_pct']:.2f}\\% & {splits['trashnet_group_sscd060_dino084_5fold']['mean_leaked_test_pct']:.2f}\\% \\\\",
        f"RealWaste & {audit['realwaste']['exact_pixel_extra_copies']} & {audit['realwaste']['near_candidate_pairs']:,} & SSCD $\\ge 0.60 \\land$ DINOv2 $\\ge 0.84$ + manual & {rw_im} ({rw_pm:.2f}\\%, {rw_nm} groups) & {splits['realwaste_random_5fold']['mean_leaked_test_pct']:.2f}\\% & {splits['realwaste_group_sscd060_dino084_5fold']['mean_leaked_test_pct']:.2f}\\% \\\\",
        f"MMoRWaD & {audit['mmorwad']['exact_pixel_extra_copies']} & -- & 721 physical item IDs & {mm_im:,} ({mm_pm:.2f}\\%, {mm_nm} items) & {splits['mmorwad_random_5fold']['mean_leaked_test_pct']:.2f}\\% & {splits['mmorwad_group_item_5fold']['mean_leaked_test_pct']:.2f}\\% \\\\",
        r"\midrule",
        r"Cross-dataset (all 3) & 0 & 14 (0 matches) & All 35.9M pairs checked & 0 matches ($\max\text{SSCD}=0.468$) & 0.00\% & 0.00\% \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    out = GENERATED_DIR / "tab_audit_grouping.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_grouping_validation() -> Path | None:
    mr = pd.read_csv(AUDIT_DIR / "grouping" / "manual_review_alignment.csv").set_index("rule_name")
    ds_sw = pd.read_csv(AUDIT_DIR / "grouping" / "dataset_grouping_sweep.csv")
    mm_raw = pd.read_csv(AUDIT_DIR / "grouping" / "mmorwad_threshold_sweep.csv").set_index("rule_name")
    mm_cen = pd.read_csv(AUDIT_DIR / "grouping" / "mmorwad_centered_sweep.csv").set_index("rule_name")
    audit = json.loads((AUDIT_DIR / "summary.json").read_text(encoding="utf-8"))
    splits = json.loads((SPLITS_DIR / "summary.json").read_text(encoding="utf-8"))

    def ds_grp(ds: str, rule: str) -> str:
        r = ds_sw[(ds_sw["dataset"] == ds) & (ds_sw["rule_name"] == rule)].iloc[0]
        return f"{r['pct_images_in_multi_groups']:.2f}\\% ({int(r['max_group_size'])})"

    panel_a = []
    for key, label in [
        ("sscd>=0.60", r"SSCD $\ge 0.60$"),
        ("sscd>=0.65", r"SSCD $\ge 0.65$"),
        ("sscd>=0.70", r"SSCD $\ge 0.70$ (High-Prec.)"),
        ("dino>=0.88", r"DINOv2 $\ge 0.88$"),
        ("sscd>=0.60_AND_dino>=0.84", r"\textbf{SSCD $\ge 0.60 \land$ DINOv2 $\ge 0.84$ (Selected)}"),
    ]:
        r = mr.loc[key]
        acc = 100.0 * (int(r["tp"]) + int(r["tn"])) / int(r["n_pairs"])
        prec, rec, f1 = 100.0 * float(r["precision"]), 100.0 * float(r["recall"]), 100.0 * float(r["f1"])
        tn_s, rw_s = ds_grp("trashnet", key), ds_grp("realwaste", key)
        if key == "sscd>=0.60_AND_dino>=0.84":
            panel_a.append(f"{label} & \\textbf{{{acc:.1f}\\%}} & \\textbf{{{prec:.1f}\\%}} & \\textbf{{{rec:.1f}\\%}} & \\textbf{{{f1:.1f}\\%}} & \\textbf{{{tn_s}}} & \\textbf{{{rw_s}}} \\\\")
        else:
            panel_a.append(f"{label} & {acc:.1f}\\% & {prec:.1f}\\% & {rec:.1f}\\% & {f1:.1f}\\% & {tn_s} & {rw_s} \\\\")

    mm_phash_pairs = audit["mmorwad"]["near_candidate_pairs"]
    mm_phash_prec = 100.0 * audit["mmorwad"]["near_same_item_pairs"] / mm_phash_pairs
    mm_phash_rec = 100.0 * audit["mmorwad"]["near_same_item_pairs"] / 10934
    mm_res_cen65 = splits["mmorwad_group_centered_sscd065_5fold"]["mean_residual_physical_item_leaked_test_pct"]
    mm_rand_leak = splits["mmorwad_random_5fold"]["mean_leaked_test_pct"]
    r_s85, r_d96 = mm_raw.loc["sscd>=0.85"], mm_raw.loc["dino>=0.96"]
    c_65 = mm_cen.loc["centered_sscd>=0.65"]

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Validation of similarity-grouping rules: (a) alignment with the 110 manually reviewed pairs from TrashNet and RealWaste; (b) validation against MMoRWaD's 721 ground-truth physical item IDs (10,934 same-item pairs across 5.44M total pairs).}",
        r"\label{tab:grouping_validation}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l@{}}{\textbf{(a) TrashNet and RealWaste Threshold Calibration (110 Manually Reviewed Pairs)}} \\",
        r"\midrule",
        r"\textbf{Rule} & \textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{TrashNet Grouped (Max)} & \textbf{RealWaste Grouped (Max)} \\",
        r"\midrule",
        *panel_a,
        r"\midrule",
        r"\multicolumn{7}{@{}l@{}}{\textbf{(b) MMoRWaD Validation Against Ground-Truth Physical Item IDs (721 Items)}} \\",
        r"\midrule",
        r"\textbf{Method} & \textbf{Flagged Pairs} & \textbf{Pair Precision} & \textbf{Pair Recall} & \textbf{Groups} & \textbf{Max Group Size} & \textbf{Residual Item Leakage} \\",
        r"\midrule",
        f"pHash ($d \\le 6$) & {mm_phash_pairs:,} & {mm_phash_prec:.2f}\\% & {mm_phash_rec:.2f}\\% & -- & -- & {mm_rand_leak:.2f}\\% (random) \\\\",
        f"Raw SSCD $\\ge 0.85$ & {int(r_s85['edge_pred']):,} & {100*r_s85['edge_precision']:.2f}\\% & {100*r_s85['edge_recall']:.2f}\\% & {int(r_s85['n_groups']):,} & {int(r_s85['max_group_size']):,} & Collapsed by background \\\\",
        f"Raw DINOv2 $\\ge 0.96$ & {int(r_d96['edge_pred']):,} & {100*r_d96['edge_precision']:.2f}\\% & {100*r_d96['edge_recall']:.2f}\\% & {int(r_d96['n_groups']):,} & {int(r_d96['max_group_size']):,} & Collapsed by background \\\\",
        f"Mean-Centered SSCD $\\ge 0.65$ & {int(c_65['edge_pred']):,} & {100*c_65['edge_precision']:.2f}\\% & {100*c_65['edge_recall']:.2f}\\% & {int(c_65['n_groups']):,} & {int(c_65['max_group_size']):,} & {mm_res_cen65:.2f}\\% \\\\",
        r"\textbf{721 Physical Item IDs (Selected)} & \textbf{10,934} & \textbf{100.0\%} & \textbf{100.0\%} & \textbf{721} & \textbf{19} & \textbf{0.00\%} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    out = GENERATED_DIR / "tab_grouping_validation.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_models() -> Path:
    """Table V: Controlled benchmark model configurations read dynamically from metrics.json."""
    rows = []
    for run in MODEL_ORDER:
        d = _fold_json("trashnet", PRIMARY_REGIME["trashnet"], run, 0)
        pp = d["preprocessing"]
        norm_txt = " ".join(pp.get("train_transforms", []))
        if "0.48145" in norm_txt:
            norm_name = "CLIP"
        elif "0.485" in norm_txt:
            norm_name = "ImageNet"
        else:
            norm_name = "Sym. (0.5)"
        sha = d["environment"].get("hf_commit_sha", "")[:10]
        b_lr = f"{d['backbone_lr']:.0e}".replace("e-0", "\\times 10^{-") + "}"
        h_lr = f"{d['head_lr']:.0e}".replace("e-0", "\\times 10^{-") + "}"
        bs_str = f"{d['batch_size']}\\times{d['grad_accum']}"
        bold_open, bold_close = (r"\textbf{", "}") if run == PRIMARY_RUN else ("", "")
        rows.append(
            f"{bold_open}{RUN_DISPLAY[run]}{bold_close} & {d['family']} & "
            f"\\texttt{{{_tex_escape(d['timm_id'])}}} & \\texttt{{{sha}}} & "
            f"{d['img_size']} / {pp['eval_resize_shorter_side']} & {norm_name} & "
            f"${b_lr}$ / ${h_lr}$ & ${bs_str}$ \\\\"
        )

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Controlled benchmark configurations evaluated across all datasets under identical immediate full fine-tuning (20 epochs, AdamW, cosine schedule with 2-epoch linear warm-up, unsmoothed cross-entropy). Evaluation resize gives the shorter-side target before center cropping to the model input size ($\text{crop ratio} = 0.875$).}",
        r"\label{tab:models}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llllclcc@{}}",
        r"\toprule",
        r"\textbf{Configuration} & \textbf{Family} & \textbf{\texttt{timm} Identifier} & \textbf{HF SHA} & \textbf{Input / Eval Resize} & \textbf{Norm.} & \textbf{LR (Backbone / Head)} & \textbf{Batch} \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    out = GENERATED_DIR / "tab_models.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_benchmark() -> Path | None:
    df = _summary_df()
    df = df[(df["regime"] != "random_5fold") & (df["n_folds"] == 5) & (df["seed"] == 42)]
    prof = _profile_lookup()
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Controlled benchmark across identical audited group-aware splits (mean $\pm$ sample SD across 5 folds, fixed training seed 42, immediate full fine-tuning). Classification metrics and local GPU latency/memory profiles describe the exact same evaluated implementations (RTX 3060 Laptop GPU, BF16, batch-32 throughput).}",
        r"\label{tab:benchmark}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Dataset / Configuration} & \textbf{Input} & \textbf{Params (M)} & \textbf{Accuracy (\%)} & \textbf{Macro-F1 (\%)} & \textbf{Worst-Class Rec. (\%)} & \textbf{Throughput b32 (img/s)} & \textbf{Peak VRAM b1 (MB)} \\",
        r"\midrule",
    ]
    for di, ds in enumerate(DATASET_ORDER):
        sub = df[df["dataset"] == ds].sort_values("macro_f1_mean", ascending=False)
        best_f1 = sub["macro_f1_mean"].max()
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textbf{{{_ds(ds)}}}}} \\\\")
        for _, r in sub.iterrows():
            run = r["run_name"]
            p = prof.get((r["model_key"], int(r["img_size"])), {})
            params = f"{p['params_m']:.1f}" if p else "--"
            thr = f"{p['throughput_batch_img_s']:.1f}" if p else "--"
            vram = f"{p['peak_vram_b1_mb']:.0f}" if p else "--"
            is_ref = run == PRIMARY_RUN
            is_best = abs(float(r["macro_f1_mean"]) - float(best_f1)) < 1e-6
            name_str = f"\\textbf{{{RUN_DISPLAY[run]}}}" if is_ref else RUN_DISPLAY[run]
            f1_str = f"\\textbf{{{_ms(r, 'macro_f1_mean', 'macro_f1_sd')}}}" if is_best else _ms(r, "macro_f1_mean", "macro_f1_sd")
            lines.append(
                f"{name_str} & {int(r['img_size'])} & {params} & {_ms(r, 'acc_mean', 'acc_sd')} & "
                f"{f1_str} & {_ms(r, 'worst_rec_mean', 'worst_rec_sd')} & {thr} & {vram} \\\\"
            )
        if di < len(DATASET_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_benchmark.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_eva_summary() -> Path | None:
    """Table VIII: Five-fold summary of the reference model EVA-02 Base (448px)."""
    df = _summary_df()
    pc = pd.read_csv(RESULTS_DIR / "summary" / "per_class_summary.csv")
    splits = json.loads((SPLITS_DIR / "summary.json").read_text(encoding="utf-8"))

    rows = []
    for ds in DATASET_ORDER:
        reg = PRIMARY_REGIME[ds]
        r = df[(df["dataset"] == ds) & (df["run_name"] == PRIMARY_RUN)].iloc[0]
        # Weighted F1 mean +/- SD directly from fold metrics
        wf1s = []
        for f in range(5):
            tm = _fold_json(ds, reg, PRIMARY_RUN, f)["test_metrics"]
            p_c = tm["per_class"]
            tot_s = sum(v["support"] for v in p_c.values())
            wf1s.append(100.0 * sum(v["f1"] * v["support"] for v in p_c.values()) / tot_s)
        wf1_str = f"{np.mean(wf1s):.2f} $\\pm$ {np.std(wf1s, ddof=1):.2f}"
        # Weakest class by OOF mean recall
        wrow = pc[(pc["dataset"] == ds) & (pc["run_name"] == PRIMARY_RUN)].sort_values("recall_mean").iloc[0]
        w_cls = _cls(str(wrow["class_name"]))
        smin, smax = int(wrow["support_per_fold_min"]), int(wrow["support_per_fold_max"])
        w_sup = f"{smin}" if smin == smax else f"{smin}--{smax}"
        rows.append(
            f"{_ds(ds)} & {_ms(r, 'acc_mean', 'acc_sd')} & {_ms(r, 'macro_f1_mean', 'macro_f1_sd')} & "
            f"{wf1_str} & {_ms(r, 'bal_acc_mean', 'bal_acc_sd')} & "
            f"{_ms(r, 'worst_rec_mean', 'worst_rec_sd')} & {w_cls} ({_ms(wrow, 'recall_mean', 'recall_sd')}\\%, {w_sup}/fold) \\\\"
        )

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Five-fold cross-validation summary for the reference EVA-02 Base (448px) model under group-aware splitting (mean $\pm$ sample SD across 5 folds). Worst-class recall averages the fold-wise minimum class recall $\min_k R_k$; the last column reports the lowest-recall category across all out-of-fold predictions alongside its per-fold test support. Item-level Macro-F1 on MMoRWaD (721 physical objects) is $87.98 \pm 4.04\%$.}",
        r"\label{tab:eva_summary}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Accuracy (\%)} & \textbf{Macro-F1 (\%)} & \textbf{Weighted-F1 (\%)} & \textbf{Balanced Acc. (\%)} & \textbf{Fold Worst-Class Rec. (\%)} & \textbf{Weakest Category (Mean Rec., Support)} \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    out = GENERATED_DIR / "tab_eva_summary.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_checkpoint_selection() -> Path:
    """Table IX: Validation-based checkpoint selection across representative models."""
    rep_runs = [
        "eva02_base_448_full_ft_r448_s42",
        "siglip2_base_512_full_ft_r512_s42",
        "siglip2_base_384_full_ft_r384_s42",
        "dinov3_base_full_ft_r256_s42",
        "convnextv2_base_384_full_ft_r384_s42",
        "vit_b16_full_ft_r224_s42",
        "mobilenetv4_full_ft_r256_s42",
    ]
    rows = []
    for run in rep_runs:
        cells = []
        for ds in DATASET_ORDER:
            reg = PRIMARY_REGIME[ds]
            vf1s, eps = [], []
            for f in range(5):
                d = _fold_json(ds, reg, run, f)
                be = int(d["best_epoch"])
                eps.append(be)
                vf1s.append(100.0 * float(d["history"][be - 1]["val_macro_f1"]))
            cells.append(f"{np.mean(vf1s):.2f} $\\pm$ {np.std(vf1s, ddof=1):.2f} & {min(eps)}--{max(eps)}")
        label = f"\\textbf{{{RUN_DISPLAY[run]}}}" if run == PRIMARY_RUN else RUN_DISPLAY[run]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Validation macro-F1 (mean $\pm$ sample SD across 5 folds) and selected global epoch range (out of 20 epochs of immediate full fine-tuning) under the fixed deterministic checkpoint-selection rule.}",
        r"\label{tab:checkpoint_selection}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{TrashNet}} & \multicolumn{2}{c}{\textbf{RealWaste}} & \multicolumn{2}{c}{\textbf{MMoRWaD}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"\textbf{Model} & \textbf{Best Val. F1 (\%)} & \textbf{Epochs} & \textbf{Best Val. F1 (\%)} & \textbf{Epochs} & \textbf{Best Val. F1 (\%)} & \textbf{Epochs} \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    out = GENERATED_DIR / "tab_checkpoint_selection.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_perclass() -> Path | None:
    df = pd.read_csv(RESULTS_DIR / "summary" / "per_class_summary.csv")
    df = df[df["run_name"] == PRIMARY_RUN]
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Out-of-fold class-wise performance for EVA-02 Base (448px) across all 20 dataset categories (5-fold mean $\pm$ sample SD). Support indicates the per-fold test image range; OOF Errors gives total misclassifications of that ground-truth class across all five held-out folds. Weakest category per dataset is highlighted in bold.}",
        r"\label{tab:perclass}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{Dataset / Category} & \textbf{Support / Fold} & \textbf{Precision (\%)} & \textbf{Recall (\%)} & \textbf{F1-Score (\%)} & \textbf{OOF Errors (of Total)} \\",
        r"\midrule",
    ]
    for di, ds in enumerate(DATASET_ORDER):
        sub = df[df["dataset"] == ds].copy()
        sub["disp"] = sub["class_name"].map(_cls)
        sub = sub.sort_values("disp")
        min_rec = sub["recall_mean"].min()
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{{_ds(ds)}}}}} \\\\")
        for _, r in sub.iterrows():
            is_worst = abs(float(r["recall_mean"]) - float(min_rec)) < 1e-6
            b0, b1 = (r"\textbf{", "}") if is_worst else ("", "")
            sup_str = f"{int(r['support_per_fold_min'])}--{int(r['support_per_fold_max'])}" if int(r['support_per_fold_min']) != int(r['support_per_fold_max']) else f"{int(r['support_per_fold_min'])}"
            err_str = f"{int(r['oof_error_count'])} / {int(r['support_total_oof'])}"
            lines.append(
                f"{b0}{r['disp']}{b1} & {sup_str} & {_ms(r, 'precision_mean', 'precision_sd')} & "
                f"{b0}{_ms(r, 'recall_mean', 'recall_sd')}{b1} & {_ms(r, 'f1_mean', 'f1_sd')} & {err_str} \\\\"
            )
        if di < len(DATASET_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_perclass.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_topconfusions() -> Path | None:
    df = pd.read_csv(RESULTS_DIR / "summary" / "top_confusions.csv")
    df = df[df["run_name"] == PRIMARY_RUN].sort_values(["dataset", "error_count"], ascending=[True, False])
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Largest out-of-fold confusion routes for EVA-02 Base (448px): top five directed off-diagonal error pairs per dataset with true-class support and percentage share of that class.}",
        r"\label{tab:topconfusions}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{True $\rightarrow$ Predicted} & \textbf{OOF Errors} & \textbf{True Support} & \textbf{\% of True Class} \\",
        r"\midrule",
    ]
    for di, ds in enumerate(DATASET_ORDER):
        for _, r in df[df["dataset"] == ds].head(5).iterrows():
            t_disp = _cls(str(r["true_label"]))
            p_disp = _cls(str(r["pred_label"]))
            lines.append(
                f"{_ds(ds)} & {t_disp} $\\rightarrow$ {p_disp} & {int(r['error_count'])} & "
                f"{int(r['true_class_support']):,} & {float(r['pct_of_true_class']):.2f}\\% \\\\"
            )
        if di < len(DATASET_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_topconfusions.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_profile_stages() -> Path | None:
    prof = _profile_data()
    # Sort in canonical model order
    by_id = {(p["model_key"], int(p["img_size"])): p for p in prof["profiles"]}
    ordered = []
    for run in MODEL_ORDER:
        mkey = next(k for k, v in MODEL_KEY_TO_RUN.items() if v == run)
        rsize = int(run.split("_r")[-1].split("_")[0])
        if (mkey, rsize) in by_id:
            ordered.append((run, by_id[(mkey, rsize)]))

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Per-stage computational profile on a local NVIDIA RTX 3060 Laptop GPU (BF16, in-memory $3264\times 2448$ PIL input, disk decode excluded, 20 warm-up iterations, 100 timed iterations, explicit CUDA synchronization). Stage timings are median (p95) ms/image at batch size 1; total includes p95/p99 tail latency. Parameter counts cover the active vision encoder plus classifier head (detached SigLIP 2 text towers excluded).}",
        r"\label{tab:profile}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.14}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Configuration} & \textbf{Params (M)} & \textbf{Preprocess} & \textbf{H2D} & \textbf{Forward} & \textbf{Readback} & \textbf{Total med (p95 / p99)} & \textbf{Batch 32 (img/s) / VRAM b1--b32 (MB)} \\",
        r"\midrule",
    ]
    for run, p in ordered:
        def mp(stage: str) -> str:
            s = p[stage]
            return f"{s['median_ms']:.2f} ({s['p95_ms']:.1f})"

        tot = p["total_end_to_end"]
        tot_s = f"{tot['median_ms']:.2f} ({tot['p95_ms']:.1f} / {tot['p99_ms']:.1f})"
        b0, b1 = (r"\textbf{", "}") if run == PRIMARY_RUN else ("", "")
        lines.append(
            f"{b0}{RUN_DISPLAY[run]}{b1} & {p['params_m']:.2f} & {mp('preprocess')} & {mp('h2d_transfer')} & "
            f"{mp('forward_inference')} & {mp('prediction_readback')} & {tot_s} & "
            f"{p['throughput_batch_img_s']:.1f} / {p['peak_vram_b1_mb']:.0f}--{p['peak_vram_batch_mb']:.0f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_profile.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_ablations() -> Path | None:
    paired = pd.read_csv(RESULTS_DIR / "summary" / "paired_deltas.csv")
    seeds = pd.read_csv(RESULTS_DIR / "summary" / "seed_variance_summary.csv")
    bm = _summary_df()
    prof = _profile_lookup()

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Paired sensitivity and ablation analyses across identical folds (mean $\pm$ sample SD in percentage points). Top: duplicate-leakage sensitivity (group-aware minus random splits). Middle: training-seed variability on fixed Fold~0 (DINOv3-Base, seeds 42/43/44) contrasted with 5-fold partition SD. Bottom: input-resolution increases across 5 paired folds with measured throughput ratio.}",
        r"\label{tab:ablations}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"\textbf{Comparison} & \textbf{Dataset} & \textbf{$\Delta$ Accuracy (pp)} & \textbf{$\Delta$ Macro-F1 (pp)} & \textbf{$\Delta$ Worst-Class Rec. (pp)} & \textbf{Note / Speed Ratio} \\",
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textit{(a) Duplicate-Leakage Sensitivity: Group-Aware Minus Stratified Random (5 paired folds)}} \\",
    ]
    for _, r in paired.iterrows():
        ds = str(r["dataset"])
        lreg, lrun = str(r["lhs"]).split("/")
        rreg, rrun = str(r["rhs"]).split("/")
        lm = _fold_metrics(ds, lreg, lrun)
        rm = _fold_metrics(ds, rreg, rrun)
        dw, dws = _paired_delta([100 * m["worst_class_recall"] for m in rm], [100 * m["worst_class_recall"] for m in lm])
        lines.append(
            f"{RUN_DISPLAY[lrun]} & {_ds(ds)} & {float(r['delta_acc_mean']):+.2f} $\\pm$ {float(r['delta_acc_sd']):.2f} & "
            f"{float(r['delta_f1_mean']):+.2f} $\\pm$ {float(r['delta_f1_sd']):.2f} & {dw:+.2f} $\\pm$ {dws:.2f} & 5 paired folds \\\\"
        )

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{6}{@{}l}{\textit{(b) Training-Seed Variability on Fixed Fold~0 (DINOv3-Base, Seeds 42/43/44) vs. 5-Fold Partition SD}} \\")
    for _, r in seeds.iterrows():
        ds = str(r["dataset"])
        part = bm[(bm["dataset"] == ds) & (bm["run_name"] == "dinov3_base_full_ft_r256_s42") & (bm["regime"] != "random_5fold")].iloc[0]
        lines.append(
            f"DINOv3-Base (256px) & {_ds(ds)} & {float(r['acc_mean']):.2f} $\\pm$ {float(r['acc_seed_sd']):.2f} (seed) & "
            f"{float(r['macro_f1_mean']):.2f} $\\pm$ {float(r['macro_f1_seed_sd']):.2f} (seed) & "
            f"{float(r['worst_rec_mean']):.2f} $\\pm$ {float(r['worst_rec_seed_sd']):.2f} (seed) & Part. F1 SD: {float(part['macro_f1_sd']):.2f} \\\\"
        )

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{6}{@{}l}{\textit{(c) Input-Resolution Increases Across 5 Paired Folds (High Resolution Minus Low Resolution)}} \\")
    res_pairs = [
        ("eva02_base_full_ft_r224_s42", "eva02_base_448_full_ft_r448_s42", "EVA-02 Base: 224 $\\rightarrow$ 448px", ("eva02_base", 224), ("eva02_base_448", 448)),
        ("convnextv2_base_full_ft_r224_s42", "convnextv2_base_384_full_ft_r384_s42", "ConvNeXt V2-Base: 224 $\\rightarrow$ 384px", ("convnextv2_base", 224), ("convnextv2_base_384", 384)),
        ("siglip2_base_full_ft_r256_s42", "siglip2_base_384_full_ft_r384_s42", "SigLIP 2-Base: 256 $\\rightarrow$ 384px", ("siglip2_base", 256), ("siglip2_base_384", 384)),
        ("siglip2_base_384_full_ft_r384_s42", "siglip2_base_512_full_ft_r512_s42", "SigLIP 2-Base: 384 $\\rightarrow$ 512px", ("siglip2_base_384", 384), ("siglip2_base_512", 512)),
    ]
    for ds in DATASET_ORDER:
        reg = PRIMARY_REGIME[ds]
        for lo_r, hi_r, label, plo, phi in res_pairs:
            lo, hi = _fold_metrics(ds, reg, lo_r), _fold_metrics(ds, reg, hi_r)
            da, das = _paired_delta([100 * m["accuracy"] for m in lo], [100 * m["accuracy"] for m in hi])
            df1, df1s = _paired_delta([100 * m["macro_f1"] for m in lo], [100 * m["macro_f1"] for m in hi])
            dw, dws = _paired_delta([100 * m["worst_class_recall"] for m in lo], [100 * m["worst_class_recall"] for m in hi])
            spd_ratio = prof[phi]["throughput_batch_img_s"] / prof[plo]["throughput_batch_img_s"]
            lines.append(
                f"{label} & {_ds(ds)} & {da:+.2f} $\\pm$ {das:.2f} & {df1:+.2f} $\\pm$ {df1s:.2f} & "
                f"{dw:+.2f} $\\pm$ {dws:.2f} & {spd_ratio:.2f}$\\times$ b32 speed \\\\"
            )

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_ablations.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_crossdataset() -> Path | None:
    df = pd.read_csv(RESULTS_DIR / "cross_dataset" / "summary.csv")
    indom = _compute_in_domain_canonical_oof()

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Cross-dataset transfer matrix using Fold-0 group-CV checkpoints with zero target tuning. Values report masked macro-F1 (\%; $\Delta$ relative to the same architecture's in-domain out-of-fold canonical baseline on the target dataset, pp). TrashNet $\leftrightarrow$ RealWaste evaluates 5 shared classes; pairs involving MMoRWaD evaluate 4 shared macro-classes. Unmasked results and per-class recalls appear in Supplementary Tables~S3--S5.}",
        r"\label{tab:crossdataset}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}l" + "c" * len(CROSS_MODELS) + "@{}}",
        r"\toprule",
        r"\textbf{Source $\rightarrow$ Target (Classes)} & " + " & ".join(f"\\textbf{{{RUN_SHORT[MODEL_KEY_TO_RUN[m]]}}}" for m in CROSS_MODELS) + r" \\",
        r"\midrule",
    ]
    for src, tgt in CROSS_PAIR_ORDER:
        nc = 5 if "mmorwad" not in (src, tgt) else 4
        cells = []
        row_vals = []
        for m in CROSS_MODELS:
            sel = df[(df["source_dataset"] == src) & (df["target_dataset"] == tgt) & (df["model_key"] == m)]
            row_vals.append(100.0 * float(sel.iloc[0]["masked_macro_f1"]))
        best_v = max(row_vals)
        for m, v in zip(CROSS_MODELS, row_vals):
            delta = v - indom[(m, tgt, nc)]
            txt = f"{v:.1f} ({delta:+.1f})"
            if abs(v - best_v) < 1e-6:
                txt = f"\\textbf{{{txt}}}"
            cells.append(txt)
        lines.append(f"{_ds(src)} $\\rightarrow$ {_ds(tgt)} ({nc}) & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_crossdataset.tex"
    out.write_text("\n".join(lines), encoding="utf-8")

    # Supplementary full cross-dataset tables split by source dataset
    for si, src in enumerate(DATASET_ORDER):
        s_num = si + 3
        lab = "tab:crossfull" if si == 0 else f"tab:crossfull_{src}"
        full = [
            "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
            r"\begin{table}[!htbp]",
            r"\centering",
            f"\\caption{{Full cross-dataset transfer from {_ds(src)} (Fold-0 group-CV checkpoints, zero target tuning). Reports in-domain target canonical macro-F1, masked macro-F1 (and $\\Delta$ drop), unmasked macro-F1, share of target images predicted outside the shared classes, and worst shared-class recall (masked).}}",
            f"\\label{{{lab}}}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\renewcommand{\arraystretch}{1.12}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{@{}llrrrrrr@{}}",
            r"\toprule",
            r"\textbf{Model} & \textbf{Source $\rightarrow$ Target (Classes)} & \textbf{In-Dom. F1 (\%)} & \textbf{Masked F1 (\%)} & \textbf{$\Delta$ (pp)} & \textbf{Unmasked F1 (\%)} & \textbf{Outside (\%)} & \textbf{Worst Rec. (\%)} \\",
            r"\midrule",
        ]
        sub = df[df["source_dataset"] == src].copy()
        sub["m_ord"] = sub["model_key"].apply(lambda k: CROSS_MODELS.index(k))
        sub = sub.sort_values(["target_dataset", "m_ord"])
        for _, r in sub.iterrows():
            tgt = str(r["target_dataset"])
            mkey = str(r["model_key"])
            nc = int(r["num_canonical_classes"])
            ind = indom[(mkey, tgt, nc)]
            mf1 = 100.0 * float(r["masked_macro_f1"])
            uf1 = 100.0 * float(r["unmasked_macro_f1"])
            full.append(
                f"{RUN_DISPLAY[MODEL_KEY_TO_RUN[mkey]]} & {_ds(src)} $\\rightarrow$ {_ds(tgt)} ({nc}) & "
                f"{ind:.1f} & {mf1:.1f} & {mf1 - ind:+.1f} & {uf1:.1f} & "
                f"{float(r['pct_predicted_outside_shared']):.2f} & {100.0 * float(r['masked_worst_class_recall']):.1f} \\\\"
            )
        full += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
        (GENERATED_DIR / f"tab_crossdataset_full_{src}.tex").write_text("\n".join(full), encoding="utf-8")
    return out


def _build_tab_supp_folds() -> Path:
    """Supplementary Table S1: Per-fold Accuracy and Macro-F1 for EVA-02@448 and key baselines."""
    rep_runs = [
        "eva02_base_448_full_ft_r448_s42",
        "siglip2_base_512_full_ft_r512_s42",
        "siglip2_base_384_full_ft_r384_s42",
        "dinov3_base_full_ft_r256_s42",
        "convnextv2_base_384_full_ft_r384_s42",
    ]
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Individual held-out fold Accuracy / Macro-F1 (\%) across the five disjoint group-CV folds (training seed 42).}",
        r"\label{tab:supp_folds}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Model} & \textbf{Fold 0} & \textbf{Fold 1} & \textbf{Fold 2} & \textbf{Fold 3} & \textbf{Fold 4} & \textbf{Mean $\pm$ SD (Macro-F1)} \\",
        r"\midrule",
    ]
    for di, ds in enumerate(DATASET_ORDER):
        reg = PRIMARY_REGIME[ds]
        for run in rep_runs:
            ms = _fold_metrics(ds, reg, run)
            fcells = [f"{100*m['accuracy']:.2f} / {100*m['macro_f1']:.2f}" for m in ms]
            f1s = [100 * m["macro_f1"] for m in ms]
            accs = [100 * m["accuracy"] for m in ms]
            mstr = f"{np.mean(accs):.2f} / {np.mean(f1s):.2f} $\\pm$ {np.std(f1s, ddof=1):.2f}"
            b0, b1 = (r"\textbf{", "}") if run == PRIMARY_RUN else ("", "")
            lines.append(f"{_ds(ds)} & {b0}{RUN_SHORT[run]}{b1} & " + " & ".join(fcells) + f" & {mstr} \\\\")
        if di < len(DATASET_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_supp_folds.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_supp_agreement() -> Path:
    """Supplementary Table S2: Kappa, MCC, unsmoothed Test CE loss, OOF ECE, and OOF AURC across all 10 configs."""
    df = _summary_df()
    df = df[(df["regime"] != "random_5fold") & (df["n_folds"] == 5) & (df["seed"] == 42)]
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Classification agreement (Cohen's $\kappa$, multiclass MCC), unsmoothed test cross-entropy loss (5-fold mean $\pm$ sample SD), and pooled out-of-fold calibration (ECE) and selective prediction risk (AURC).}",
        r"\label{tab:supp_agreement}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Model} & \textbf{Cohen's $\kappa$} & \textbf{MCC} & \textbf{Test CE Loss} & \textbf{OOF ECE} & \textbf{OOF AURC} \\",
        r"\midrule",
    ]
    for di, ds in enumerate(DATASET_ORDER):
        reg = PRIMARY_REGIME[ds]
        sub = df[df["dataset"] == ds].sort_values("macro_f1_mean", ascending=False)
        for _, r in sub.iterrows():
            run = str(r["run_name"])
            ms = _fold_metrics(ds, reg, run)
            kappas = [m["kappa"] for m in ms]
            mccs = [m["mcc"] for m in ms]
            losses = [m["loss"] for m in ms]
            b0, b1 = (r"\textbf{", "}") if run == PRIMARY_RUN else ("", "")
            lines.append(
                f"{_ds(ds)} & {b0}{RUN_DISPLAY[run]}{b1} & "
                f"{np.mean(kappas):.4f} $\\pm$ {np.std(kappas, ddof=1):.4f} & "
                f"{np.mean(mccs):.4f} $\\pm$ {np.std(mccs, ddof=1):.4f} & "
                f"{np.mean(losses):.3f} $\\pm$ {np.std(losses, ddof=1):.3f} & "
                f"{float(r['oof_ece']):.4f} & {float(r['oof_aurc']):.5f} \\\\"
            )
        if di < len(DATASET_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_supp_agreement.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def build_tables() -> list[Path]:
    ensure_dirs()
    written: list[Path] = []
    for builder in (
        _build_tab_datasets,
        _build_tab_audit_grouping,
        _build_tab_grouping_validation,
        _build_tab_models,
        _build_tab_benchmark,
        _build_tab_eva_summary,
        _build_tab_checkpoint_selection,
        _build_tab_perclass,
        _build_tab_topconfusions,
        _build_tab_profile_stages,
        _build_tab_ablations,
        _build_tab_crossdataset,
        _build_tab_supp_folds,
        _build_tab_supp_agreement,
    ):
        path = builder()
        if path is not None:
            written.append(path)
    return written


# ---------------------------------------------------------------------------
# FIGURE BUILDERS
# ---------------------------------------------------------------------------

def _save(fig: plt.Figure, name: str, **kwargs) -> Path:
    out = FIGURE_DIR / name
    fig.savefig(out, bbox_inches="tight", dpi=200, **kwargs)
    plt.close(fig)
    return out


def _build_fig_dataset_rep() -> Path | None:
    """Fig. 1: Curated 3-row photo montage (6, 6, and centered 5 panels), enlarged labels, compressed JPEG."""
    specs = [
        ("TrashNet (Studio White Background, 6 Classes)", "audit/trashnet/images.csv", ["cardboard", "glass", "metal", "paper", "plastic", "trash"]),
        ("RealWaste (Real-World Landfill Setting, 9 Classes)", "audit/realwaste/images.csv", ["Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash", "Plastic"]),
        ("MMoRWaD (Static RVM Chamber, 5 Macro-Classes)", "audit/mmorwad/images.csv", ["plastic", "paper_cardboard", "metal", "composite", "glass"]),
    ]
    rng = np.random.default_rng(42)
    fig = plt.figure(figsize=(13.6, 8.2), dpi=130)
    # 30 sub-columns: 6 panels x 5 units for rows 0-1; 5 centered panels x 5 units (cols 2..27) for row 2
    gs = gridspec.GridSpec(3, 30, figure=fig, left=0.02, right=0.98, top=0.92, bottom=0.02, wspace=0.45, hspace=0.42)

    for row_idx, (row_title, csv_rel, classes) in enumerate(specs):
        df = pd.read_csv(REPO_ROOT / csv_rel)
        df["path"] = df["path"].astype(str).str.replace("\\", "/", regex=False)
        offset = 2 if len(classes) == 5 else 0
        row_axes = []
        for col_idx, cls_name in enumerate(classes):
            c0 = offset + col_idx * 5
            ax = fig.add_subplot(gs[row_idx, c0 : c0 + 5])
            sub = df[df["label"] == cls_name]
            chosen_path = sub.iloc[int(rng.integers(0, len(sub)))]["path"]
            img = Image.open(REPO_ROOT / chosen_path).convert("RGB")
            w, h = img.size
            side = min(w, h)
            img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize((256, 256), Image.Resampling.LANCZOS)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.9)
            ax.set_title(_cls(cls_name), fontsize=10.5, fontweight="bold", pad=5, color="#0F172A")
            row_axes.append(ax)

        top_y = row_axes[0].get_position().y1 + 0.040
        fig.text(0.50, top_y, row_title, ha="center", va="bottom", fontsize=12.0, fontweight="bold", color="#0F172A")

    out_path = FIGURE_DIR / "dataset_rep.jpg"
    fig.savefig(out_path, dpi=130, pil_kwargs={"quality": 88, "optimize": True})
    plt.close(fig)
    return out_path


def _fig_study_overview() -> Path:
    """Fig. 2: Clean landscape overview of the WasteSense leakage-conscious evaluation methodology (#3)."""
    fig, ax = plt.subplots(figsize=(14.0, 4.2))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    ax.text(7.5, 4.30, "WasteSense: Leakage-Conscious Multi-Model Waste Classification Evaluation Framework",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A")

    stages = [
        (0.20, 0.85, 2.55, 2.90, "#FFF7ED", "#EA580C", "1. Three Datasets",
         "10,579 Raw Images\n• TrashNet (2,524 audited)\n• RealWaste (4,752)\n• MMoRWaD (3,300;\n  721 physical items)"),
        (3.15, 0.85, 2.65, 2.90, "#EFF6FF", "#2563EB", "2. 3-Stage Integrity Audit",
         "• File & Pixel SHA-256\n  (3 TrashNet fixes)\n• pHash (124 manual pairs)\n• SSCD + DINOv2 (50.4M\n  pairs) & Item IDs"),
        (6.20, 0.85, 2.55, 2.90, "#ECFDF5", "#059669", "3. Group-Aware Splits",
         "Cyclic 5-Fold Group CV\n• 60% Train / 20% Val /\n  20% Test (Seed 42)\n• 0.00% Test Leakage\n• Matched Random Probe"),
        (9.15, 0.85, 2.65, 2.90, "#F5F3FF", "#7C3AED", "4. Matched Benchmark",
         "6 Families (10 Configs)\n• Immediate Full FT\n  (20 epochs, BF16)\n• Unsmoothed CE Loss\n• Deterministic Val F1 Sel."),
        (12.20, 0.85, 2.60, 2.90, "#FEF2F2", "#DC2626", "5. Multi-Axis Validation",
         "• Macro-F1 & Worst Class\n• Calibration & 2-Annotator\n• Leakage / Seed / Res.\n• 36-Pair Cross-Dataset\n• RTX 3060 Stage Profile"),
    ]

    for x, y, w, h, fc, ec, head, body in stages:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", fc=fc, ec=ec, lw=1.4))
        ax.add_patch(FancyBboxPatch((x + 0.08, y + h - 0.56), w - 0.16, 0.48, boxstyle="round,pad=0.02,rounding_size=0.08", fc=ec, ec=ec, lw=0.5))
        ax.text(x + w / 2, y + h - 0.32, head, ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
        ax.text(x + 0.14, y + h - 0.72, body, ha="left", va="top", fontsize=8.1, color="#1E293B", linespacing=1.35)

    for x0, x1 in [(2.81, 3.09), (5.86, 6.14), (8.81, 9.09), (11.86, 12.14)]:
        ax.annotate("", xy=(x1, 2.30), xytext=(x0, 2.30),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.6, color="#475569"))

    ax.text(7.5, 0.30, "All accuracy, calibration, cross-dataset, and computational comparisons use exact evaluated implementations under matched preprocessing and checkpoints.",
            ha="center", va="center", fontsize=8.4, color="#475569", style="italic")
    return _save(fig, "fig_study_overview.pdf")


def _fig_class_distribution() -> Path | None:
    """Fig. 3: Annotated per-class support highlighting small/residual classes + before/after audit counts (#24)."""
    audit = json.loads((AUDIT_DIR / "summary.json").read_text(encoding="utf-8"))
    splits = json.loads((SPLITS_DIR / "summary.json").read_text(encoding="utf-8"))

    # Use audited class counts from fold_0 (all images in dataset)
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8))
    specs = [
        ("trashnet", {"trash"}, "Raw 2,527 → Audited 2,524 (−3 exact conflicts)", "Random leakage: 7.37% → Group: 0.00%"),
        ("realwaste", {"Miscellaneous Trash", "Textile Trash"}, "4,752 Audited Images (0 exact copies)", "Random leakage: 11.43% → Group: 0.00%"),
        ("mmorwad", {"composite", "glass"}, "3,300 Images / 721 Physical Items (5 macro from 18 EU)", "Random leakage: 89.91% → Group: 0.00%"),
    ]

    for ax, (ds, focus_set, note_top, note_bot) in zip(axes, specs):
        fdf = pd.read_csv(SPLITS_DIR / ds / PRIMARY_REGIME[ds] / "fold_0.csv")
        counts = fdf["label"].value_counts()
        tot = int(counts.sum())
        ordered_labels = counts.sort_values(ascending=True).index.tolist()
        vals = [int(counts[k]) for k in ordered_labels]
        colors = ["#DC2626" if k in focus_set else "#2563EB" for k in ordered_labels]
        y_pos = np.arange(len(ordered_labels))

        ax.barh(y_pos, vals, color=colors, height=0.66, alpha=0.88, edgecolor="none")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([_cls(k) for k in ordered_labels], fontsize=8.8)
        xmax = max(vals) * 1.32
        ax.set_xlim(0, xmax)
        ax.set_ylim(-1.35, len(ordered_labels) - 0.35)
        for yi, v in zip(y_pos, vals):
            ax.text(v + xmax * 0.018, yi, f"{v:,} ({100*v/tot:.1f}%)", va="center", ha="left", fontsize=8.0, color="#1E293B")
        ax.set_xlabel("Images in Audited Dataset")
        ax.set_title(f"{_ds(ds)} (N = {tot:,})", pad=18)
        ax.grid(axis="x", alpha=0.30)
        ax.text(0.5, 1.015, note_top, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.6, color="#475569")
        ax.text(0.50 * xmax, -0.82, note_bot, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=0.8))

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, fc="#DC2626", alpha=0.88, label="Small / residual / composite focus classes"),
        plt.Rectangle((0, 0), 1, 1, fc="#2563EB", alpha=0.88, label="Standard material classes"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=9.0)
    plt.subplots_adjust(wspace=0.45, top=0.84, bottom=0.14)
    return _save(fig, "fig_class_distribution.pdf")


def _fig_architecture() -> Path | None:
    """Fig. 4: Rich two-tier vector EVA-02 Base (448px) architecture diagram saved as both PDF and SVG (#29)."""
    fig, ax = plt.subplots(figsize=(17.0, 6.2))
    ax.set_xlim(0, 17.0)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def card(x, y, w, h, title="", sub="", fc="#EEF6FC", ec="#5B9BD5", lw=1.2, title_y_off=0.20):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
        if title:
            ax.text(x + w / 2, y + h - title_y_off, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color="#0F172A")
        if sub:
            ax.text(x + w / 2, y + h - title_y_off - 0.24, sub, ha="center", va="top", fontsize=7.6, color="#334155")

    def arrow(x0, y0, x1, y1, color="#334155", lw=1.3):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.22", lw=lw, color=color))

    # --- TOP TIER (y=3.25..5.95) ---
    # 1. Input Image
    card(0.15, 3.25, 1.45, 2.70, "Input Image", "RGB\n($H \\times W \\times 3$)")
    ax.add_patch(FancyBboxPatch((0.35, 3.65), 1.05, 1.30, boxstyle="round,pad=0.02,rounding_size=0.10", fc="#E69138", ec="#B45309", lw=1.1))
    ax.text(0.875, 4.30, "Waste\nImage", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")

    arrow(1.64, 4.60, 1.84, 4.60)

    # 2. Resize & Center Crop
    card(1.88, 3.25, 1.85, 2.70, "Resize + CenterCrop", "Resize(512) $\\rightarrow$ Crop 448")
    # 4x4 grid + resized box
    gx, gy, gs = 2.02, 4.18, 0.165
    shades = ["#F6B26B", "#E69138", "#F9CB9C", "#B45F06"]
    for r in range(4):
        for c in range(4):
            ax.add_patch(plt.Rectangle((gx + c * gs, gy + r * gs), gs - 0.01, gs - 0.01, fc=shades[(r + c) % 4], ec="#92400E", lw=0.4))
    ax.add_patch(Circle((gx + 2.0 * gs, gy + 2.0 * gs), 0.045, fc="#DC2626", ec="white", lw=0.5, zorder=5))
    arrow(2.74, 4.50, 2.98, 4.50, lw=1.0)
    ax.add_patch(FancyBboxPatch((3.04, 4.24), 0.54, 0.54, boxstyle="round,pad=0.01,rounding_size=0.04", fc="#F6B26B", ec="#B45309", lw=0.9))
    ax.text(2.80, 3.72, "bicubic antialias\n0.875 crop ratio", ha="center", va="center", fontsize=7.0, color="#334155")

    arrow(3.77, 4.60, 3.97, 4.60)

    # 3. Normalization
    card(4.01, 3.25, 1.45, 2.70, "Normalization", "CLIP $(\\mu, \\sigma)$")
    for idx, (col, dx) in enumerate([("#EF4444", 0), ("#22C55E", 0.10), ("#3B82F6", 0.20)]):
        ax.add_patch(plt.Rectangle((4.16 + dx, 4.05 + idx * 0.08), 0.32, 0.56, fc=col, ec="#1E293B", lw=0.6, alpha=0.85))
    ax.text(4.95, 4.42, "$(x - \\mu)$", ha="center", va="center", fontsize=8.0, color="#0F172A")
    ax.plot([4.72, 5.20], [4.30, 4.30], color="#0F172A", lw=0.9)
    ax.text(4.95, 4.15, "$\\sigma$", ha="center", va="center", fontsize=8.0, color="#0F172A")

    arrow(5.50, 4.60, 5.70, 4.60)

    # 4. Patchification & Linear Projection
    card(5.74, 3.25, 3.05, 2.70, "Patchification & Linear Projection", "$14 \\times 14 \\times 3 = 588$  ($32 \\times 32 = 1,024$ patches)")
    px, py, ps = 5.88, 4.00, 0.125
    for r in range(6):
        for c in range(6):
            fc_p = "#FCA5A5" if (r in (3, 4) and c in (3, 4)) else shades[(r * 2 + c) % 4]
            ax.add_patch(plt.Rectangle((px + c * ps, py + r * ps), ps - 0.01, ps - 0.01, fc=fc_p, ec="#78350F", lw=0.35))
    ax.add_patch(plt.Rectangle((px + 3 * ps, py + 3 * ps), 2 * ps, 2 * ps, fill=False, ec="#DC2626", lw=1.3))
    ax.text(6.25, 3.66, "$448 \\times 448$\n$14 \\times 14$ patch", ha="center", va="center", fontsize=6.9, color="#334155")
    ax.add_patch(plt.Rectangle((6.82, 4.18), 0.34, 0.34, fc="#FCA5A5", ec="#DC2626", lw=1.1))
    ax.text(6.99, 3.85, "patch\n588-d", ha="center", va="center", fontsize=6.9, color="#334155")
    arrow(6.65, 4.44, 6.80, 4.36, lw=0.9)
    ax.add_patch(FancyBboxPatch((7.34, 3.82), 0.18, 1.05, boxstyle="round,pad=0.01,rounding_size=0.03", fc="#93C5FD", ec="#2563EB", lw=0.8))
    ax.text(7.43, 3.60, "flatten\n588-d", ha="center", va="center", fontsize=6.7, color="#334155")
    arrow(7.19, 4.35, 7.31, 4.35, lw=0.9)
    ax.add_patch(FancyBboxPatch((7.70, 4.06), 0.56, 0.56, boxstyle="round,pad=0.02,rounding_size=0.06", fc="#DBEAFE", ec="#2563EB", lw=0.9))
    ax.text(7.98, 4.34, "Linear\nProj.\n$588\\rightarrow 768$", ha="center", va="center", fontsize=6.6, color="#0F172A")
    arrow(7.55, 4.35, 7.67, 4.35, lw=0.9)
    ax.add_patch(FancyBboxPatch((8.42, 3.92), 0.22, 0.85, boxstyle="round,pad=0.01,rounding_size=0.03", fc="#93C5FD", ec="#2563EB", lw=0.8))
    ax.text(8.53, 3.64, "768-d\ntoken", ha="center", va="center", fontsize=6.7, color="#334155")
    arrow(8.29, 4.35, 8.39, 4.35, lw=0.9)

    arrow(8.83, 4.60, 9.03, 4.60)

    # 5. Token Embeddings + CLS
    card(9.07, 3.25, 1.85, 2.70, "Tokens + [CLS]", "1,024 + [CLS] = 1,025")
    tok_specs = [("[CLS]", "#DDD6FE", "#7C3AED", 4.92), ("$t_1$", "#DBEAFE", "#2563EB", 4.56), ("$t_2$", "#DBEAFE", "#2563EB", 4.20), ("$t_3$", "#DBEAFE", "#2563EB", 3.84)]
    for tlab, tfc, tec, ty in tok_specs:
        ax.add_patch(FancyBboxPatch((9.18, ty), 0.40, 0.24, boxstyle="round,pad=0.01,rounding_size=0.03", fc=tfc, ec=tec, lw=0.7))
        ax.text(9.38, ty + 0.12, tlab, ha="center", va="center", fontsize=6.9, color="#0F172A")
        ax.add_patch(FancyBboxPatch((9.64, ty), 0.96, 0.24, boxstyle="round,pad=0.01,rounding_size=0.03", fc="#93C5FD", ec="#2563EB", lw=0.7))
        ax.text(10.12, ty + 0.12, "768-d", ha="center", va="center", fontsize=6.8, color="#0F172A")
    ax.text(9.99, 3.66, "...  $t_{1024}$ + Abs. Pos.", ha="center", va="center", fontsize=7.0, color="#334155")

    arrow(10.96, 4.60, 11.16, 4.60)

    # 6. Transformer Encoder (12 Blocks)
    card(11.20, 3.25, 1.85, 2.70, "Transformer Encoder", "(12 Blocks)")
    for bi, (blab, bx) in enumerate([("Block\n1", 11.27), ("Block\n2", 11.63), ("Block\n3", 11.99), ("Block\n12", 12.60)]):
        ax.add_patch(FancyBboxPatch((bx, 3.80), 0.32, 1.15, boxstyle="round,pad=0.01,rounding_size=0.05", fc="#93C5FD", ec="#2563EB", lw=0.8))
        ax.text(bx + 0.16, 4.38, blab, ha="center", va="center", fontsize=6.9, color="#0F172A")
    ax.text(12.455, 4.38, "...", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1E293B")

    arrow(13.09, 4.60, 13.29, 4.60)

    # 7. Global Mean Pool
    card(13.33, 3.25, 1.55, 2.70, "Global Mean Pool", "(Patch Tokens)")
    ax.add_patch(FancyBboxPatch((13.45, 4.46), 1.31, 0.56, boxstyle="round,pad=0.01,rounding_size=0.06", fc="#93C5FD", ec="#2563EB", lw=0.8))
    ax.text(14.105, 4.74, "Mean Pool\n(1,024 patches,\nexcl. [CLS])", ha="center", va="center", fontsize=6.8, color="#0F172A")
    arrow(14.105, 4.44, 14.105, 4.24, lw=0.9)
    ax.add_patch(FancyBboxPatch((13.45, 3.92), 1.31, 0.28, boxstyle="round,pad=0.01,rounding_size=0.04", fc="#BAE6FD", ec="#0284C7", lw=0.8))
    ax.text(14.105, 4.06, "LayerNorm", ha="center", va="center", fontsize=7.2, color="#0F172A")
    ax.text(14.105, 3.55, "768-d feature", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1E293B")

    arrow(14.92, 4.60, 15.10, 4.60)

    # 8. Classification Head
    card(15.14, 3.25, 1.72, 2.70, "Classification Head", "Linear 768 $\\rightarrow K$")
    in_y = [4.90, 4.58, 4.26, 3.94]
    out_y = [4.95, 4.74, 4.53, 4.32, 4.11, 3.90]
    for iy in in_y:
        for oy in out_y:
            ax.plot([15.36, 15.72], [iy, oy], color="#94A3B8", lw=0.45)
        ax.add_patch(Circle((15.36, iy), 0.06, fc="#60A5FA", ec="#1D4ED8", lw=0.6, zorder=4))
    for oy in out_y:
        ax.add_patch(Circle((15.72, oy), 0.05, fc="#818CF8", ec="#4338CA", lw=0.6, zorder=4))
    ax.add_patch(FancyBboxPatch((15.84, 4.22), 0.36, 0.44, boxstyle="round,pad=0.01,rounding_size=0.04", fc="#DDD6FE", ec="#7C3AED", lw=0.8))
    ax.text(16.02, 4.44, "Soft-\nmax", ha="center", va="center", fontsize=6.4, color="#0F172A")
    cls_names = ["Cardboard", "Glass", "Metal", "Paper", "Plastic", "Trash"]
    for idx_c, cn in enumerate(cls_names):
        cy = 5.02 - idx_c * 0.22
        ax.add_patch(FancyBboxPatch((16.28, cy - 0.08), 0.50, 0.17, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#D1FAE5", ec="#059669", lw=0.6))
        ax.text(16.53, cy, cn, ha="center", va="center", fontsize=5.8, color="#065F46")
    ax.add_patch(FancyBboxPatch((15.22, 3.36), 1.56, 0.28, boxstyle="round,pad=0.01,rounding_size=0.04", fc="#F8FAFC", ec="#94A3B8", lw=0.7))
    ax.text(16.00, 3.50, "RealWaste $K{=}9$; MMoRWaD $K{=}5$", ha="center", va="center", fontsize=6.2, color="#334155")

    # Connector down to Transformer Block detail
    ax.plot([12.12, 12.12, 8.50, 8.50], [3.22, 2.86, 2.86, 2.66], color="#2563EB", lw=1.3)
    arrow(8.50, 2.74, 8.50, 2.58, color="#2563EB", lw=1.3)

    # --- BOTTOM TIER: TRANSFORMER BLOCK DETAIL (y=0.18..2.54) ---
    ax.add_patch(FancyBboxPatch((0.85, 0.18), 15.30, 2.34, boxstyle="round,pad=0.04,rounding_size=0.14", fc="#F8FAFC", ec="#3B82F6", lw=1.1, ls="--"))
    ax.add_patch(FancyBboxPatch((6.85, 2.10), 3.30, 0.34, boxstyle="round,pad=0.02,rounding_size=0.07", fc="#93C5FD", ec="#2563EB", lw=0.9))
    ax.text(8.50, 2.27, "Transformer Block ($\\times 12$)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A")

    # Input tokens left
    ax.text(1.75, 1.88, "$T \\in \\mathbb{R}^{1,025 \\times 768}$", ha="center", va="center", fontsize=8.4, color="#0F172A")
    for idx_t, (tl, tfc, tec, ty) in enumerate([("[CLS]", "#DDD6FE", "#7C3AED", 1.48), ("$t_1$", "#DBEAFE", "#2563EB", 1.24), ("$t_2$", "#DBEAFE", "#2563EB", 1.00), ("$t_{1024}$", "#DBEAFE", "#2563EB", 0.68)]):
        ax.add_patch(FancyBboxPatch((1.12, ty), 0.36, 0.17, boxstyle="round,pad=0.01,rounding_size=0.02", fc=tfc, ec=tec, lw=0.6))
        ax.text(1.30, ty + 0.085, tl, ha="center", va="center", fontsize=6.4)
        ax.add_patch(FancyBboxPatch((1.53, ty), 0.78, 0.17, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#93C5FD", ec="#2563EB", lw=0.6))
    ax.text(1.75, 0.42, "Input Tokens\n(1,025 $\\times$ 768)", ha="center", va="center", fontsize=7.6, fontweight="bold")

    # Attention Sub-block
    ax.add_patch(FancyBboxPatch((3.00, 0.46), 5.10, 1.38, boxstyle="round,pad=0.03,rounding_size=0.10", fc="white", ec="#64748B", lw=0.9))
    ax.add_patch(FancyBboxPatch((3.22, 0.96), 1.00, 0.62, boxstyle="round,pad=0.02,rounding_size=0.06", fc="#FEF08A", ec="#CA8A04", lw=0.9))
    ax.text(3.72, 1.27, "LayerNorm\n(Pre-LN)", ha="center", va="center", fontsize=7.8, color="#0F172A")
    ax.add_patch(FancyBboxPatch((4.52, 0.90), 2.50, 0.74, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#DDD6FE", ec="#7C3AED", lw=0.9))
    ax.text(5.77, 1.27, "Multi-Head Self-Attention\n(12 heads, head dim = 64)\nwith 2D RoPE", ha="center", va="center", fontsize=7.8, color="#0F172A")
    ax.add_patch(Circle((7.62, 1.27), 0.18, fc="white", ec="#0F172A", lw=1.1))
    ax.text(7.62, 1.27, "+", ha="center", va="center", fontsize=11.0, fontweight="bold")
    arrow(2.38, 1.27, 3.18, 1.27)
    arrow(4.26, 1.27, 4.48, 1.27)
    arrow(7.06, 1.27, 7.40, 1.27)
    # Residual arc
    ax.plot([2.72, 2.72, 7.62, 7.62], [1.27, 0.64, 0.64, 1.04], color="#334155", lw=1.0)
    arrow(7.62, 0.96, 7.62, 1.07, lw=1.0)

    # SwiGLU Sub-block
    ax.add_patch(FancyBboxPatch((8.60, 0.46), 4.95, 1.38, boxstyle="round,pad=0.03,rounding_size=0.10", fc="white", ec="#64748B", lw=0.9))
    ax.add_patch(FancyBboxPatch((8.82, 0.96), 1.00, 0.62, boxstyle="round,pad=0.02,rounding_size=0.06", fc="#FEF08A", ec="#CA8A04", lw=0.9))
    ax.text(9.32, 1.27, "LayerNorm\n(Pre-LN)", ha="center", va="center", fontsize=7.8, color="#0F172A")
    ax.add_patch(FancyBboxPatch((10.12, 0.90), 2.35, 0.74, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#BBF7D0", ec="#16A34A", lw=0.9))
    ax.text(11.295, 1.27, "SwiGLU MLP\n(with extra LN)", ha="center", va="center", fontsize=8.0, color="#0F172A")
    ax.add_patch(Circle((13.06, 1.27), 0.18, fc="white", ec="#0F172A", lw=1.1))
    ax.text(13.06, 1.27, "+", ha="center", va="center", fontsize=11.0, fontweight="bold")
    arrow(7.84, 1.27, 8.78, 1.27)
    arrow(9.86, 1.27, 10.08, 1.27)
    arrow(12.51, 1.27, 12.84, 1.27)
    ax.plot([8.35, 8.35, 13.06, 13.06], [1.27, 0.64, 0.64, 1.04], color="#334155", lw=1.0)
    arrow(13.06, 0.96, 13.06, 1.07, lw=1.0)

    # Output tokens right
    arrow(13.28, 1.27, 14.52, 1.27)
    ax.text(15.25, 1.88, "$T \\in \\mathbb{R}^{1,025 \\times 768}$", ha="center", va="center", fontsize=8.4, color="#0F172A")
    for idx_t, (tl, tfc, tec, ty) in enumerate([("[CLS]", "#DDD6FE", "#7C3AED", 1.48), ("$t_1$", "#DBEAFE", "#2563EB", 1.24), ("$t_2$", "#DBEAFE", "#2563EB", 1.00), ("$t_{1024}$", "#DBEAFE", "#2563EB", 0.68)]):
        ax.add_patch(FancyBboxPatch((14.62, ty), 0.36, 0.17, boxstyle="round,pad=0.01,rounding_size=0.02", fc=tfc, ec=tec, lw=0.6))
        ax.text(14.80, ty + 0.085, tl, ha="center", va="center", fontsize=6.4)
        ax.add_patch(FancyBboxPatch((15.03, ty), 0.78, 0.17, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#93C5FD", ec="#2563EB", lw=0.6))
    ax.text(15.25, 0.42, "Output Tokens\n(1,025 $\\times$ 768)", ha="center", va="center", fontsize=7.6, fontweight="bold")

    fig.savefig(FIGURE_DIR / "fig_architecture.svg", bbox_inches="tight", format="svg")
    return _save(fig, "fig_architecture.pdf")


def _pareto_frontier(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    """Return non-dominated points maximizing both x (throughput) and y (Macro-F1)."""
    pts = sorted(zip(xs, ys), key=lambda p: (-p[0], -p[1]))
    front = []
    best_y = -1e9
    for x, y in pts:
        if y >= best_y - 1e-9:
            front.append((x, y))
            best_y = y
    front.sort(key=lambda p: p[0])
    return [p[0] for p in front], [p[1] for p in front]


def _fig_pareto() -> Path | None:
    """Fig. 5: Macro-F1 vs measured RTX 3060 throughput with independent y-axes, Pareto frontier, and zero label overlap."""
    df = _summary_df()
    df = df[(df["regime"] != "random_5fold") & (df["n_folds"] == 5) & (df["seed"] == 42)]
    prof = _profile_lookup()
    if df.empty:
        return None

    # Carefully tuned per-dataset (dx_pt, dy_pt, ha) label offsets to guarantee zero text overlap
    offsets = {
        "trashnet": {
            "eva02_base_448_full_ft_r448_s42": (4, -22, "left"),
            "siglip2_base_512_full_ft_r512_s42": (-6, 17, "left"),
            "convnextv2_base_384_full_ft_r384_s42": (12, -14, "left"),
            "siglip2_base_384_full_ft_r384_s42": (10, 14, "left"),
            "convnextv2_base_full_ft_r224_s42": (-10, -20, "right"),
            "eva02_base_full_ft_r224_s42": (4, -24, "left"),
            "dinov3_base_full_ft_r256_s42": (6, 18, "left"),
            "siglip2_base_full_ft_r256_s42": (8, -8, "left"),
            "vit_b16_full_ft_r224_s42": (6, -24, "left"),
            "mobilenetv4_full_ft_r256_s42": (-10, 8, "right"),
        },
        "realwaste": {
            "eva02_base_448_full_ft_r448_s42": (6, 11, "left"),
            "siglip2_base_512_full_ft_r512_s42": (10, -14, "left"),
            "convnextv2_base_384_full_ft_r384_s42": (-2, -26, "left"),
            "siglip2_base_384_full_ft_r384_s42": (8, 10, "left"),
            "convnextv2_base_full_ft_r224_s42": (-6, -26, "right"),
            "eva02_base_full_ft_r224_s42": (-6, 15, "right"),
            "dinov3_base_full_ft_r256_s42": (8, 14, "left"),
            "siglip2_base_full_ft_r256_s42": (10, -8, "left"),
            "vit_b16_full_ft_r224_s42": (6, -22, "left"),
            "mobilenetv4_full_ft_r256_s42": (-10, 8, "right"),
        },
        "mmorwad": {
            "eva02_base_448_full_ft_r448_s42": (-2, 26, "left"),
            "siglip2_base_512_full_ft_r512_s42": (12, 10, "left"),
            "convnextv2_base_384_full_ft_r384_s42": (12, 12, "left"),
            "siglip2_base_384_full_ft_r384_s42": (-8, -14, "right"),
            "convnextv2_base_full_ft_r224_s42": (-10, 10, "right"),
            "eva02_base_full_ft_r224_s42": (-8, -14, "right"),
            "dinov3_base_full_ft_r256_s42": (9, 13, "left"),
            "siglip2_base_full_ft_r256_s42": (8, -6, "left"),
            "vit_b16_full_ft_r224_s42": (-10, -6, "right"),
            "mobilenetv4_full_ft_r256_s42": (-10, 8, "right"),
        },
    }
    ylims = {"trashnet": (80.5, 98.5), "realwaste": (87.5, 98.4), "mmorwad": (58.0, 95.8)}

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9))
    for ax, ds in zip(axes, DATASET_ORDER):
        sub = df[df["dataset"] == ds]
        xs_all, ys_all = [], []
        for _, r in sub.iterrows():
            run = r["run_name"]
            p = prof.get((r["model_key"], int(r["img_size"])))
            if not p:
                continue
            x = p["throughput_batch_img_s"]
            y = float(r["macro_f1_mean"])
            sd = float(r["macro_f1_sd"])
            xs_all.append(x)
            ys_all.append(y)
            fam = _family_of(run)
            col, mk = FAMILY_STYLE[fam]
            msize = 6.0 + 0.008 * p["peak_vram_b1_mb"]
            ax.errorbar(x, y, yerr=sd, fmt=mk, ms=msize, color=col, ecolor="#94A3B8",
                        capsize=2.5, lw=1.0, mec="white", mew=0.6, zorder=4)
            dx, dy, ha = offsets[ds].get(run, (6, 4, "left"))
            ax.annotate(
                RUN_SHORT[run], (x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=7.3,
                fontweight="bold" if run == PRIMARY_RUN else "normal",
                color="#991B1B" if run == PRIMARY_RUN else "#1E293B",
                arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.6, shrinkA=0, shrinkB=4),
                zorder=5,
            )
        fx, fy = _pareto_frontier(xs_all, ys_all)
        ax.plot(fx, fy, "--", color="#DC2626", lw=1.2, alpha=0.75, zorder=2, label="Empirical Pareto frontier")
        ax.set_xscale("log")
        ax.set_xlim(38, 1750)
        ax.set_ylim(*ylims[ds])
        ax.set_xlabel("Throughput, Batch 32 (img/s, log scale)")
        ax.set_title(f"{_ds(ds)}")
        ax.grid(True, which="both", alpha=0.25)

    axes[0].set_ylabel("5-Fold Macro-F1 (%) ± Sample SD")
    handles = [Line2D([0], [0], marker=mk, color="w", markerfacecolor=col, markersize=7.5, label=fam) for fam, (col, mk) in FAMILY_STYLE.items()]
    handles.append(Line2D([0], [0], linestyle="--", color="#DC2626", lw=1.2, label="Pareto frontier"))
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    fig.suptitle("Accuracy–Efficiency Pareto Comparison (RTX 3060 BF16; Marker Size Scales with Peak VRAM b1)", y=1.01)
    plt.subplots_adjust(wspace=0.24, bottom=0.18)
    return _save(fig, "fig_pareto.pdf")


def _fig_split_consistency() -> Path | None:
    """Fig. 6: Top = per-fold Macro-F1 with staggered mean ± SD; Bottom = paired fold differences vs EVA-02@448."""
    top_runs = [
        "eva02_base_448_full_ft_r448_s42",
        "siglip2_base_512_full_ft_r512_s42",
        "siglip2_base_384_full_ft_r384_s42",
        "dinov3_base_full_ft_r256_s42",
        "mobilenetv4_full_ft_r256_s42",
    ]
    base_runs = [
        "siglip2_base_512_full_ft_r512_s42",
        "siglip2_base_384_full_ft_r384_s42",
        "dinov3_base_full_ft_r256_s42",
        "convnextv2_base_384_full_ft_r384_s42",
        "vit_b16_full_ft_r224_s42",
        "mobilenetv4_full_ft_r256_s42",
    ]
    ylims_top = {"trashnet": (75.5, 98.2), "realwaste": (86.5, 98.2), "mmorwad": (56.0, 96.5)}

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.6))
    for col_i, ds in enumerate(DATASET_ORDER):
        reg = PRIMARY_REGIME[ds]
        # Top panel
        ax = axes[0, col_i]
        for ri, run in enumerate(top_runs):
            ms = _fold_metrics(ds, reg, run)
            vals = [100 * m["macro_f1"] for m in ms]
            col, mk = FAMILY_STYLE[_family_of(run)]
            xs = np.arange(5) + (ri - 2) * 0.05
            ax.plot(xs, vals, marker=mk, ms=4.5, lw=1.0, alpha=0.80, color=col, label=RUN_SHORT[run])
            x_mean = 5.45 + ri * 0.22
            ax.errorbar([x_mean], [np.mean(vals)], yerr=[np.std(vals, ddof=1)], fmt="D", ms=5.0,
                        color=col, ecolor=col, capsize=2.8, lw=1.2)
        ax.axvline(4.85, color="#CBD5E1", lw=0.9, ls=":")
        ax.set_xticks([0, 1, 2, 3, 4, 5.9])
        ax.set_xticklabels(["F0", "F1", "F2", "F3", "F4", "Mean±SD"])
        ax.set_ylim(*ylims_top[ds])
        ax.set_title(f"{_ds(ds)} — Per-Fold Macro-F1")
        ax.grid(alpha=0.25)

        # Bottom panel: Paired deltas EVA-02@448 minus baseline
        ax_b = axes[1, col_i]
        eva_vals = [100 * m["macro_f1"] for m in _fold_metrics(ds, reg, PRIMARY_RUN)]
        ax_b.axhline(0.0, color="#0F172A", lw=1.0, ls="--", zorder=1)
        for bi, brun in enumerate(base_runs):
            b_vals = [100 * m["macro_f1"] for m in _fold_metrics(ds, reg, brun)]
            diffs = [e - b for e, b in zip(eva_vals, b_vals)]
            col, _ = FAMILY_STYLE[_family_of(brun)]
            ax_b.scatter([bi] * 5 + np.linspace(-0.12, 0.12, 5), diffs, s=18, color=col, alpha=0.45, zorder=3)
            ax_b.errorbar([bi], [np.mean(diffs)], yerr=[np.std(diffs, ddof=1)], fmt="o", ms=5.5,
                          color=col, ecolor=col, capsize=3.0, lw=1.4, zorder=4)
        ax_b.set_xticks(range(len(base_runs)))
        ax_b.set_xticklabels([RUN_SHORT[r] for r in base_runs], rotation=28, ha="right", fontsize=7.8)
        ax_b.set_title(f"{_ds(ds)} — Paired $\\Delta$ vs. EVA-02@448")
        ax_b.grid(alpha=0.25)

    axes[0, 0].set_ylabel("Test Macro-F1 (%)")
    axes[1, 0].set_ylabel("Paired $\\Delta$ Macro-F1 (pp)\n(EVA-02@448 − Baseline)")
    axes[0, 0].legend(fontsize=7.6, loc="lower left", ncol=2, frameon=True, framealpha=0.9)
    fig.suptitle("Split Consistency Across Identical Group-Aware Folds (Error Bars = Sample SD Across 5 Folds)", y=1.00)
    plt.subplots_adjust(hspace=0.34, wspace=0.22)
    return _save(fig, "fig_split_consistency.pdf")


def _fig_training_curves(metric_kind: str) -> Path | None:
    """Figs. 7 & 8: 5-fold mean ± sample SD shaded curves for accuracy and unsmoothed common CE loss (#62)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))
    for ax, ds in zip(axes, DATASET_ORDER):
        reg = PRIMARY_REGIME[ds]
        tr_curves, va_curves = [], []
        for f in range(5):
            hist = _fold_json(ds, reg, PRIMARY_RUN, f)["history"]
            ep = np.array([h["epoch"] for h in hist])
            if metric_kind == "acc":
                tr_curves.append([100.0 * h["train_eval_acc"] for h in hist])
                va_curves.append([100.0 * h["val_acc"] for h in hist])
            else:
                tr_curves.append([float(h["train_eval_loss"]) for h in hist])
                va_curves.append([float(h["val_loss"]) for h in hist])

        tr_arr, va_arr = np.array(tr_curves), np.array(va_curves)
        tr_m, tr_sd = tr_arr.mean(axis=0), tr_arr.std(axis=0, ddof=1)
        va_m, va_sd = va_arr.mean(axis=0), va_arr.std(axis=0, ddof=1)

        ax.plot(ep, tr_m, color="#0072B2", lw=1.8, label="Train (eval mode)")
        ax.fill_between(ep, tr_m - tr_sd, tr_m + tr_sd, color="#0072B2", alpha=0.18)
        ax.plot(ep, va_m, color="#D55E00", lw=1.8, label="Validation")
        ax.fill_between(ep, va_m - va_sd, va_m + va_sd, color="#D55E00", alpha=0.18)
        ax.axvline(2.0, color="#64748B", lw=1.0, ls="--")
        ylims = ax.get_ylim()
        ax.text(2.25, ylims[0] + 0.08 * (ylims[1] - ylims[0]), "Warm-up\nend", fontsize=7.5, color="#475569")
        ax.set_xlim(1, 20)
        ax.set_xticks([1, 2, 5, 10, 15, 20])
        ax.set_xlabel("Global Epoch (Immediate Full Fine-Tuning)")
        ax.set_title(_ds(ds))
        ax.grid(alpha=0.28)

    if metric_kind == "acc":
        axes[0].set_ylabel("Accuracy (%) — Mean ± 1 SD")
        title = "EVA-02 Base (448px) 5-Fold Training and Validation Accuracy (Shaded Band = ±1 Sample SD Across Folds)"
        out_name = "fig_accuracy_curves.pdf"
    else:
        axes[0].set_ylabel("Unsmoothed CE Loss — Mean ± 1 SD")
        title = "EVA-02 Base (448px) 5-Fold Deterministic Evaluation Loss (Common Unsmoothed Cross-Entropy; Shaded Band = ±1 SD)"
        out_name = "fig_loss_curves.pdf"

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.96), fontsize=9.2)
    fig.suptitle(title, y=1.03)
    plt.subplots_adjust(wspace=0.22, top=0.80)
    return _save(fig, out_name)


def _fig_confusions() -> Path | None:
    """Fig. 9: Generous GridSpec layout with TrashNet + MMoRWaD top row and RealWaste wide bottom row (#70)."""
    fig = plt.figure(figsize=(13.4, 11.6))
    gs = gridspec.GridSpec(2, 12, figure=fig, height_ratios=[1.0, 1.38], hspace=0.45, wspace=0.45)
    ax_specs = [
        ("trashnet", fig.add_subplot(gs[0, 0:5]), "(a) TrashNet (N = 2,524)"),
        ("mmorwad", fig.add_subplot(gs[0, 7:12]), "(b) MMoRWaD (N = 3,300)"),
        ("realwaste", fig.add_subplot(gs[1, 1:11]), "(c) RealWaste (N = 4,752)"),
    ]
    last_im = None
    for ds, ax, title in ax_specs:
        mats, labels = [], None
        for f in range(5):
            tm = _fold_json(ds, PRIMARY_REGIME[ds], PRIMARY_RUN, f)["test_metrics"]
            mats.append(np.array(tm["confusion_matrix"], dtype=float))
            labels = tm["classes"]
        cm = np.sum(mats, axis=0)
        sup = cm.sum(axis=1).astype(int)
        pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

        last_im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        disp_x = [_cls(c) for c in labels]
        disp_y = [f"{_cls(c)} (n={int(s):,})" for c, s in zip(labels, sup)]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(disp_x, rotation=32, ha="right", fontsize=8.6)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(disp_y, fontsize=8.6)
        ax.set_xlabel("Predicted Class", fontsize=9.2)
        if ds != "mmorwad":
            ax.set_ylabel("True Class (OOF Support)", fontsize=9.2)
        ax.set_title(title, fontsize=10.5, pad=8)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#475569")
        for i in range(len(labels)):
            for j in range(len(labels)):
                if pct[i, j] >= 0.5:
                    ax.text(j, i, f"{pct[i, j]:.1f}", ha="center", va="center", fontsize=8.0,
                            fontweight="bold" if i == j else "normal",
                            color="white" if pct[i, j] > 55 else "#0F172A")

    cax = fig.add_axes([0.28, 0.02, 0.44, 0.018])
    cb = fig.colorbar(last_im, cax=cax, orientation="horizontal")
    cb.set_label("Share of True Class (%)", fontsize=9.2)
    fig.suptitle("Pooled Out-of-Fold Row-Normalized Confusion Matrices for EVA-02 Base (448px)", y=0.98)
    plt.subplots_adjust(top=0.91, bottom=0.11)
    return _save(fig, "fig_confusions.pdf")


def _fig_top_confusions() -> Path | None:
    """Fig. 10: Dedicated off-diagonal error view showing top 6 confusion routes per dataset (#70)."""
    df = pd.read_csv(RESULTS_DIR / "summary" / "top_confusions.csv")
    df = df[df["run_name"] == PRIMARY_RUN].copy()
    residual_names = {"trash", "Miscellaneous Trash", "composite"}

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    for ax, ds in zip(axes, DATASET_ORDER):
        sub = df[df["dataset"] == ds].sort_values("error_count", ascending=False).head(6).iloc[::-1]
        y = np.arange(len(sub))
        vals = sub["pct_of_true_class"].values
        colors = [
            "#DC2626" if (r["true_label"] in residual_names or r["pred_label"] in residual_names) else "#2563EB"
            for _, r in sub.iterrows()
        ]
        ax.barh(y, vals, color=colors, height=0.62, alpha=0.88)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{_cls(r['true_label'])} → {_cls(r['pred_label'])}" for _, r in sub.iterrows()], fontsize=8.3)
        xmax = max(vals) * 1.52
        ax.set_xlim(0, xmax)
        for yi, (_, r) in enumerate(sub.iterrows()):
            ax.text(float(r["pct_of_true_class"]) + xmax * 0.02, yi,
                    f"{float(r['pct_of_true_class']):.1f}% ({int(r['error_count'])}/{int(r['true_class_support'])})",
                    va="center", ha="left", fontsize=7.6, color="#1E293B")
        ax.set_xlabel("% of True Class Misclassified")
        ax.set_title(f"{_ds(ds)} — Top 6 Routes")
        ax.grid(axis="x", alpha=0.28)

    handles = [
        plt.Rectangle((0, 0), 1, 1, fc="#DC2626", alpha=0.88, label="Involves residual / composite class"),
        plt.Rectangle((0, 0), 1, 1, fc="#2563EB", alpha=0.88, label="Between material classes"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=9.0)
    fig.suptitle("Top Out-of-Fold Off-Diagonal Confusion Routes for EVA-02 Base (448px)", y=1.01)
    plt.subplots_adjust(wspace=0.78, bottom=0.18)
    return _save(fig, "fig_top_confusions.pdf")


def _fig_reliability() -> Path | None:
    """Fig. 11: Out-of-fold reliability diagram (count-scaled markers) and selective risk–coverage curve (#57)."""
    data = json.loads((RESULTS_DIR / "summary" / "calibration_and_risk_coverage.json").read_text(encoding="utf-8"))
    ds_colors = {"trashnet": "#0072B2", "realwaste": "#009E73", "mmorwad": "#D55E00"}
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    axes[0].plot([0, 100], [0, 100], "k--", lw=1.0, label="Perfect calibration")
    for ds in DATASET_ORDER:
        d = data[f"{ds}/{PRIMARY_REGIME[ds]}/{PRIMARY_RUN}"]
        bins = [b for b in d["reliability_bins"] if b["count"] > 0 and b["avg_conf"] is not None]
        xs = [100 * b["avg_conf"] for b in bins]
        ys = [100 * b["accuracy"] for b in bins]
        sizes = [18 + 90 * (b["count"] / d["n_oof"]) ** 0.5 for b in bins]
        axes[0].plot(xs, ys, "-", lw=1.4, color=ds_colors[ds], label=f"{_ds(ds)} (ECE = {d['ece']:.3f})")
        axes[0].scatter(xs, ys, s=sizes, color=ds_colors[ds], alpha=0.85, zorder=4)

        rc = d["risk_coverage"]
        axes[1].plot([100 * r["coverage"] for r in rc], [100 * r["risk_error_rate"] for r in rc],
                     "o-", ms=4.5, lw=1.6, color=ds_colors[ds], label=f"{_ds(ds)} (AURC = {d['aurc']:.4f})")

    # Add MobileNetV4 contrast on MMoRWaD for risk-coverage
    d_mob = data["mmorwad/group_item_5fold/mobilenetv4_full_ft_r256_s42"]
    rc_m = d_mob["risk_coverage"]
    axes[1].plot([100 * r["coverage"] for r in rc_m], [100 * r["risk_error_rate"] for r in rc_m],
                 "s--", ms=3.8, lw=1.2, color="#64748B", label=f"MMoRWaD MobileNetV4 (AURC = {d_mob['aurc']:.4f})")

    axes[1].axvline(85.0, color="#64748B", lw=1.0, ls=":")
    axes[1].text(84.2, 16.5, "85% coverage\n(15% deferred)", ha="right", va="top", fontsize=7.8, color="#475569")

    axes[0].set_xlabel("Mean Softmax Confidence (%)")
    axes[0].set_ylabel("Empirical Accuracy (%)")
    axes[0].set_title("(a) Out-of-Fold Reliability Diagram (EVA-02@448)")
    axes[0].set_xlim(30, 103); axes[0].set_ylim(0, 105)
    axes[0].grid(alpha=0.28); axes[0].legend(fontsize=8.2, loc="upper left")

    axes[1].set_xlabel("Accepted Prediction Coverage (%)")
    axes[1].set_ylabel("Selective Error Rate (%)")
    axes[1].set_title("(b) Selective Risk–Coverage Curve")
    axes[1].set_xlim(48, 102); axes[1].set_ylim(0, 25)
    axes[1].grid(alpha=0.28); axes[1].legend(fontsize=8.0, loc="upper left")

    fig.suptitle("Confidence Calibration and Selective Prediction Across All Pooled Out-of-Fold Test Images", y=1.01)
    plt.subplots_adjust(wspace=0.22)
    return _save(fig, "fig_reliability.pdf")


def _fig_qualitative() -> Path | None:
    """Fig. 12: Paired MISCLASSIFIED vs CORRECT cards from exact EVA-02@448 checkpoints (#57, #80)."""
    pairs_spec = {
        "trashnet": [("trash", "plastic"), ("trash", "metal")],
        "realwaste": [("Miscellaneous Trash", "Plastic"), ("Miscellaneous Trash", "Metal")],
        "mmorwad": [("composite", "plastic"), ("composite", "paper_cardboard")],
    }
    row_titles = {
        "trashnet": "(a) TrashNet (Exact EVA-02@448 Group-CV Checkpoints)",
        "realwaste": "(b) RealWaste (Exact EVA-02@448 Group-CV Checkpoints)",
        "mmorwad": "(c) MMoRWaD (Exact EVA-02@448 Group-CV Checkpoints)",
    }

    fig = plt.figure(figsize=(13.2, 11.2))
    gs = gridspec.GridSpec(3, 4, figure=fig, left=0.02, right=0.98, top=0.91, bottom=0.02, wspace=0.14, hspace=0.34)
    used_keys: set[tuple[str, int, int]] = set()

    for r_idx, ds in enumerate(DATASET_ORDER):
        frames = []
        for f in range(5):
            df_f = pd.read_csv(RESULTS_DIR / ds / PRIMARY_REGIME[ds] / PRIMARY_RUN / f"fold_{f}" / "test_predictions.csv")
            df_f["fold"] = f
            frames.append(df_f)
        pdf = pd.concat(frames, ignore_index=True)

        cards = []
        for t_lbl, p_lbl in pairs_spec[ds]:
            err_df = pdf[(pdf["true_label"] == t_lbl) & (pdf["pred_label"] == p_lbl)].sort_values("confidence", ascending=False)
            er = err_df.iloc[0]
            used_keys.add((ds, int(er["fold"]), int(er["sample_idx"])))
            cor_df = pdf[(pdf["fold"] == er["fold"]) & (pdf["true_label"] == p_lbl) & (pdf["pred_label"] == p_lbl)].sort_values("confidence", ascending=False)
            cr = None
            for _, cand in cor_df.iterrows():
                if (ds, int(cand["fold"]), int(cand["sample_idx"])) not in used_keys:
                    cr = cand
                    used_keys.add((ds, int(cand["fold"]), int(cand["sample_idx"])))
                    break
            cards.append(("MISCLASSIFIED", er))
            cards.append(("CORRECT", cr))

        row_axes = []
        for c_idx, (status, rec) in enumerate(cards):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.28); ax.axis("off")
            is_err = status == "MISCLASSIFIED"
            hdr_col = "#DC2626" if is_err else "#059669"
            bg_col = "#FEF2F2" if is_err else "#ECFDF5"

            # Outer card frame & footer
            ax.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 1.26, boxstyle="round,pad=0.0,rounding_size=0.03", fc=bg_col, ec=hdr_col, lw=1.8))
            # Header banner
            ax.add_patch(FancyBboxPatch((0.01, 1.13), 0.98, 0.14, boxstyle="round,pad=0.0,rounding_size=0.02", fc=hdr_col, ec=hdr_col, lw=0.5))
            ax.text(0.50, 1.20, status, ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")

            # Image inset inside card
            img = Image.open(REPO_ROOT / str(rec["path"])).convert("RGB")
            w, h = img.size; side = min(w, h)
            img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize((320, 320), Image.Resampling.LANCZOS)
            ax.imshow(img, extent=[0.04, 0.96, 0.25, 1.11], aspect="auto", zorder=2)

            # Footer crisp vector labels
            t_txt = _cls(str(rec["true_label"]))
            p_txt = _cls(str(rec["pred_label"]))
            conf_txt = f"{100.0 * float(rec['confidence']):.1f}%"
            id_txt = f"Fold {int(rec['fold'])}, ID #{int(rec['sample_idx'])}"
            ax.text(0.50, 0.185, f"GT: {t_txt}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
            ax.text(0.50, 0.105, f"Pred: {p_txt}  |  {conf_txt}", ha="center", va="center", fontsize=8.2, color="#1E293B")
            ax.text(0.50, 0.038, id_txt, ha="center", va="center", fontsize=7.4, color="#475569")
            row_axes.append(ax)

        # Row title & subtle vertical divider between pair 1 and pair 2
        y_top = row_axes[0].get_position().y1 + 0.014
        fig.text(0.025, y_top, row_titles[ds], ha="left", va="bottom", fontsize=11.0, fontweight="bold", color="#0F172A")
        x_mid = 0.5 * (row_axes[1].get_position().x1 + row_axes[2].get_position().x0)
        y_bot = row_axes[0].get_position().y0
        fig.add_artist(Line2D([x_mid, x_mid], [y_bot, y_top - 0.012], color="#CBD5E1", lw=1.2, transform=fig.transFigure))

    fig.suptitle("Qualitative Error Inspection Paired with Correct Same-Fold Predicted-Class Examples (EVA-02 Base @448px)", y=0.98)
    return _save(fig, "fig_qualitative.pdf")


def _fig_error_categories() -> Path | None:
    """Fig. 13: Two-annotator error categorization & 4x4 agreement matrix strictly using Annotator A / Annotator B (#78)."""
    ag = json.loads((RESULTS_DIR / "summary" / "annotator_agreement.json").read_text(encoding="utf-8"))
    a_df = pd.read_csv(RESULTS_DIR / "summary" / "annotations" / "annotator_A_Umer.csv")
    b_df = pd.read_csv(RESULTS_DIR / "summary" / "annotations" / "annotator_B_Tan_Lih_Zhe.csv")
    merged = a_df.merge(b_df, on=["dataset", "fold", "sample_idx"], suffixes=("_a", "_b"))

    cats = ["clear_prediction_error", "visual_ambiguity", "possible_label_issue", "mixed_materials"]
    short_cats = [CAT_DISPLAY[c] for c in cats]
    mat = pd.crosstab(merged["category_a"], merged["category_b"]).reindex(index=cats, columns=cats, fill_value=0).values

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))

    # Left: grouped bar chart
    ax = axes[0]
    a_cnt = [ag["annotator_a_counts"].get(c, 0) for c in cats]
    b_cnt = [ag["annotator_b_counts"].get(c, 0) for c in cats]
    x = np.arange(len(cats)); w = 0.36
    b1 = ax.bar(x - w / 2, a_cnt, w, color="#0072B2", alpha=0.88, label="Annotator A")
    b2 = ax.bar(x + w / 2, b_cnt, w, color="#E69F00", alpha=0.88, label="Annotator B")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{int(h)}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(short_cats, fontsize=8.8)
    ax.set_ylim(0, max(a_cnt + b_cnt) + 6)
    ax.set_ylabel("Reviewed Error Cases (out of 60)")
    ax.set_title("(a) Category Distribution by Reviewer")
    ax.grid(axis="y", alpha=0.28); ax.legend(frameon=False, fontsize=9.0)

    # Right: 4x4 Agreement Matrix
    ax2 = axes[1]
    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0, vmax=max(16, int(mat.max())))
    ax2.set_xticks(range(4)); ax2.set_xticklabels([c.replace("\n", " ") for c in short_cats], rotation=28, ha="right", fontsize=8.2)
    ax2.set_yticks(range(4)); ax2.set_yticklabels([c.replace("\n", " ") for c in short_cats], fontsize=8.2)
    ax2.set_xlabel("Annotator B Classification")
    ax2.set_ylabel("Annotator A Classification")
    ax2.set_title("(b) Inter-Annotator Confusion Matrix (n = 60)")
    for sp in ax2.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#475569")
    for i in range(4):
        for j in range(4):
            val = int(mat[i, j])
            ax2.text(j, i, str(val), ha="center", va="center", fontsize=10.0,
                     fontweight="bold" if i == j else "normal",
                     color="white" if val > 9 else "#0F172A")
    fig.colorbar(im, ax=ax2, shrink=0.86, label="Number of Items")

    fig.suptitle(f"Independent Two-Annotator Review of 60 EVA-02@448 Errors (Exact Agreement = {100*ag['exact_agreement']:.1f}%, Cohen's κ = {ag['cohen_kappa']:.2f})", y=1.01)
    plt.subplots_adjust(wspace=0.35)
    return _save(fig, "fig_error_categories.pdf")


def _fig_latency_breakdown() -> Path | None:
    """Fig. 14: Per-stage Batch-1 latency breakdown + Batch-32 throughput & VRAM (#21 III-G)."""
    prof = _profile_data()
    by_id = {(p["model_key"], int(p["img_size"])): p for p in prof["profiles"]}
    items = []
    for run in MODEL_ORDER:
        mkey = next(k for k, v in MODEL_KEY_TO_RUN.items() if v == run)
        rsize = int(run.split("_r")[-1].split("_")[0])
        if (mkey, rsize) in by_id:
            items.append((run, by_id[(mkey, rsize)]))
    # Sort by batch-32 throughput ascending (fastest at top of horizontal bars)
    items.sort(key=lambda kv: kv[1]["throughput_batch_img_s"])

    labels = [RUN_SHORT[r] for r, _ in items]
    y = np.arange(len(items))
    prep = np.array([p["preprocess"]["median_ms"] for _, p in items])
    h2d = np.array([p["h2d_transfer"]["median_ms"] for _, p in items])
    fwd = np.array([p["forward_inference"]["median_ms"] for _, p in items])
    rdb = np.array([p["prediction_readback"]["median_ms"] for _, p in items])
    tot_med = np.array([p["total_end_to_end"]["median_ms"] for _, p in items])
    tot_p95 = np.array([p["total_end_to_end"]["p95_ms"] for _, p in items])
    thr_b32 = np.array([p["throughput_batch_img_s"] for _, p in items])
    vram_b1 = np.array([p["peak_vram_b1_mb"] for _, p in items])
    vram_b32 = np.array([p["peak_vram_batch_mb"] for _, p in items])

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), sharey=True)

    # Left: Stacked Batch-1 Latency
    ax = axes[0]
    ax.barh(y, prep, color="#60A5FA", label="Preprocess")
    ax.barh(y, h2d, left=prep, color="#FBBF24", label="H2D Transfer")
    ax.barh(y, fwd, left=prep + h2d, color="#F87171", label="Forward Inference")
    ax.barh(y, rdb, left=prep + h2d + fwd, color="#34D399", label="Readback")
    ax.scatter(tot_p95, y, marker="D", s=26, color="#0F172A", zorder=5, label="Total p95")
    for yi, m, p95 in zip(y, tot_med, tot_p95):
        ax.text(p95 + 2.5, yi, f"{m:.1f} ms (p95 {p95:.0f})", va="center", ha="left", fontsize=7.6, color="#1E293B")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlim(0, max(tot_p95) * 1.32)
    ax.set_xlabel("Batch-1 Latency per Image (ms)")
    ax.set_title("(a) Batch-1 Stage Breakdown (Median & p95)")
    ax.grid(axis="x", alpha=0.28); ax.legend(fontsize=7.6, loc="lower right", frameon=True, framealpha=0.9)

    # Right: Batch-32 Throughput
    ax2 = axes[1]
    colors_b = ["#DC2626" if r == PRIMARY_RUN else "#2563EB" for r, _ in items]
    ax2.barh(y, thr_b32, color=colors_b, alpha=0.86)
    for yi, t, vb1, vb32 in zip(y, thr_b32, vram_b1, vram_b32):
        ax2.text(t + 22, yi, f"{t:,.1f} img/s ({vb1:.0f}/{vb32:.0f} MB)", va="center", ha="left", fontsize=7.6, color="#1E293B")
    ax2.set_xlim(0, max(thr_b32) * 1.42)
    ax2.set_xlabel("Batch-32 Throughput (img/s)")
    ax2.set_title("(b) Batch-32 Throughput & Peak VRAM (b1/b32)")
    ax2.grid(axis="x", alpha=0.28)

    fig.suptitle("Measured Computational Profile on Local NVIDIA RTX 3060 Laptop GPU (BF16, In-Memory PIL Input)", y=1.01)
    plt.subplots_adjust(wspace=0.14)
    return _save(fig, "fig_latency_breakdown.pdf")


def _fig_sensitivity_ablations() -> Path | None:
    """Fig. 15: Leakage/Seed Sensitivity (left) and Input Resolution Sensitivity (right) (#21, #82)."""
    paired = pd.read_csv(RESULTS_DIR / "summary" / "paired_deltas.csv")
    seeds = pd.read_csv(RESULTS_DIR / "summary" / "seed_variance_summary.csv")
    bm = _summary_df()

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))

    # Left: Top half = Leakage paired deltas; Bottom half = Seed SD vs Partition SD
    ax = axes[0]
    y_lbls, d_means, d_sds, bar_cols = [], [], [], []
    for _, r in paired.iterrows():
        lrun = str(r["lhs"]).split("/")[-1]
        y_lbls.append(f"{RUN_SHORT[lrun]} ({_ds(str(r['dataset']))})")
        d_means.append(float(r["delta_f1_mean"]))
        d_sds.append(float(r["delta_f1_sd"]))
        bar_cols.append("#DC2626" if r["dataset"] == "mmorwad" else "#2563EB")
    yy = np.arange(len(y_lbls))
    ax.axvline(0.0, color="#0F172A", lw=1.0, ls="--")
    ax.errorbar(d_means, yy, xerr=d_sds, fmt="o", ms=6.5, color="#1D4ED8", ecolor="#64748B", capsize=3.5, lw=1.5)
    for yi, m, s in zip(yy, d_means, d_sds):
        ax.text(m + s + 0.35, yi, f"{m:+.2f}±{s:.2f}", va="center", ha="left", fontsize=7.8, color="#1E293B")
    ax.set_yticks(yy); ax.set_yticklabels(y_lbls, fontsize=8.4)
    ax.set_xlim(-10.5, 6.8)
    ax.set_xlabel("Paired $\\Delta$ Macro-F1 (Group − Random Splits, pp)")
    ax.set_title("(a) Duplicate-Leakage Sensitivity (5 Paired Folds)")
    ax.grid(alpha=0.28)

    # Inset box summarizing Seed SD vs Partition SD for DINOv3
    seed_lines = ["DINOv3-Base Variability (Macro-F1 SD):"]
    for _, sr in seeds.iterrows():
        ds = str(sr["dataset"])
        psd = float(bm[(bm["dataset"] == ds) & (bm["run_name"] == "dinov3_base_full_ft_r256_s42") & (bm["regime"] != "random_5fold")].iloc[0]["macro_f1_sd"])
        seed_lines.append(f"  {_ds(ds)}: Seed SD = {float(sr['macro_f1_seed_sd']):.2f} | Fold SD = {psd:.2f} pp")
    ax.text(0.02, 0.50, "\n".join(seed_lines), transform=ax.transAxes, fontsize=7.4, va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec="#94A3B8", lw=0.8))

    # Right: Resolution Sensitivity grouped bars
    ax2 = axes[1]
    res_specs = [
        ("eva02_base_full_ft_r224_s42", "eva02_base_448_full_ft_r448_s42", "EVA-02\n224→448"),
        ("convnextv2_base_full_ft_r224_s42", "convnextv2_base_384_full_ft_r384_s42", "ConvNeXtV2\n224→384"),
        ("siglip2_base_full_ft_r256_s42", "siglip2_base_384_full_ft_r384_s42", "SigLIP2\n256→384"),
        ("siglip2_base_384_full_ft_r384_s42", "siglip2_base_512_full_ft_r512_s42", "SigLIP2\n384→512"),
    ]
    ds_cols = {"trashnet": "#0072B2", "realwaste": "#009E73", "mmorwad": "#D55E00"}
    x = np.arange(len(res_specs)); w = 0.26
    ax2.axhline(0.0, color="#0F172A", lw=0.9, ls="--")
    for di, ds in enumerate(DATASET_ORDER):
        reg = PRIMARY_REGIME[ds]
        means, sds = [], []
        for lo_r, hi_r, _ in res_specs:
            lo = [100 * m["macro_f1"] for m in _fold_metrics(ds, reg, lo_r)]
            hi = [100 * m["macro_f1"] for m in _fold_metrics(ds, reg, hi_r)]
            dm, dsd = _paired_delta(lo, hi)
            means.append(dm); sds.append(dsd)
        bars = ax2.bar(x + (di - 1) * w, means, w, yerr=sds, capsize=2.5, color=ds_cols[ds], alpha=0.86,
                       ecolor="#475569", error_kw=dict(lw=0.9), label=_ds(ds))
        for xi, m, s in zip(x + (di - 1) * w, means, sds):
            if abs(m) >= 2.0:
                ax2.text(xi, m + s + 0.35, f"{m:+.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels([s[2] for s in res_specs], fontsize=8.4)
    ax2.set_ylim(-5.5, 18.2)
    ax2.set_ylabel("Paired $\\Delta$ Macro-F1 (pp, High − Low Resolution)")
    ax2.set_title("(b) Input-Resolution Sensitivity (5 Paired Folds)")
    ax2.grid(axis="y", alpha=0.28); ax2.legend(frameon=True, framealpha=0.9, fontsize=8.2, loc="upper center", ncol=3)

    fig.suptitle("Leakage, Training-Seed, and Input-Resolution Sensitivity Analyses", y=1.01)
    plt.subplots_adjust(wspace=0.25)
    return _save(fig, "fig_sensitivity_ablations.pdf")


def _fig_crossdataset() -> Path | None:
    """Fig. 16: Masked Macro-F1 + delta drop heatmap (left) and EVA-02@448 per-class transfer recall (right) (#66)."""
    df = pd.read_csv(RESULTS_DIR / "cross_dataset" / "summary.csv")
    indom = _compute_in_domain_canonical_oof()

    mat = np.zeros((len(CROSS_MODELS), len(CROSS_PAIR_ORDER)))
    dmat = np.zeros_like(mat)
    for i, m in enumerate(CROSS_MODELS):
        for j, (s, t) in enumerate(CROSS_PAIR_ORDER):
            sel = df[(df["model_key"] == m) & (df["source_dataset"] == s) & (df["target_dataset"] == t)]
            nc = 5 if "mmorwad" not in (s, t) else 4
            v = 100.0 * float(sel.iloc[0]["masked_macro_f1"])
            mat[i, j] = v
            dmat[i, j] = v - indom[(m, t, nc)]

    fig = plt.figure(figsize=(15.4, 5.4))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0], wspace=0.32)

    # Left: Heatmap
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(CROSS_PAIR_ORDER)))
    ax.set_xticklabels([f"{_ds(s)} →\n{_ds(t)}" for s, t in CROSS_PAIR_ORDER], fontsize=7.8, rotation=24, ha="right")
    ax.set_yticks(range(len(CROSS_MODELS)))
    ax.set_yticklabels([RUN_SHORT[MODEL_KEY_TO_RUN[m]] for m in CROSS_MODELS], fontsize=8.6)
    ax.set_title("(a) Masked Macro-F1 (%) and $\\Delta$ vs. Target Baseline")
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#475569")
    for i in range(len(CROSS_MODELS)):
        for j in range(len(CROSS_PAIR_ORDER)):
            col = "white" if mat[i, j] < 58 else "#0F172A"
            ax.text(j, i - 0.11, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=col)
            ax.text(j, i + 0.21, f"({dmat[i, j]:+.1f})", ha="center", va="center", fontsize=7.0, color=col)
    fig.colorbar(im, ax=ax, shrink=0.88, label="Masked Macro-F1 (%)")

    # Right: Per-class recall for EVA-02@448 on MMoRWaD pairs
    ax2 = fig.add_subplot(gs[0, 1])
    canon4 = ["glass", "metal", "paper_cardboard", "plastic"]
    probe_pairs = [
        ("trashnet", "mmorwad", "TrashNet → MMoRWaD", "#DC2626"),
        ("realwaste", "mmorwad", "RealWaste → MMoRWaD", "#F97316"),
        ("mmorwad", "trashnet", "MMoRWaD → TrashNet", "#2563EB"),
        ("mmorwad", "realwaste", "MMoRWaD → RealWaste", "#059669"),
    ]
    x = np.arange(len(canon4)); w = 0.20
    for pi, (s, t, lab, col) in enumerate(probe_pairs):
        jd = json.loads((RESULTS_DIR / "cross_dataset" / f"eva02_base_448_{s}_to_{t}.json").read_text(encoding="utf-8"))
        pc = jd["masked_shared_classes"]["per_class"]
        recs = [100.0 * pc[c]["recall"] for c in canon4]
        ax2.bar(x + (pi - 1.5) * w, recs, w, color=col, alpha=0.88, label=lab)
    ax2.set_xticks(x); ax2.set_xticklabels([_cls(c) for c in canon4], fontsize=8.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Per-Class Recall (%) [Masked]")
    ax2.set_title("(b) EVA-02@448 Per-Class Transfer Recall (4 Shared Classes)")
    ax2.grid(axis="y", alpha=0.28); ax2.legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True, framealpha=0.9)

    fig.suptitle("Targeted Cross-Dataset Generalization Probe Without Target Tuning (Fold-0 Group-CV Checkpoints)", y=1.01)
    return _save(fig, "fig_crossdataset.pdf")


def _short_model(name: str) -> str:
    """Compact display name for dense axes (mirrors the manuscript naming)."""
    return (str(name).replace("EVA-02 Base (448px)", "EVA-02@448").replace("EVA-02 Base (224px)", "EVA-02@224")
            .replace("SigLIP 2-Base (512px)", "SigLIP2@512").replace("SigLIP 2-Base (384px)", "SigLIP2@384")
            .replace("SigLIP 2-Base (256px)", "SigLIP2@256").replace("ConvNeXt V2-Base (384px)", "ConvNeXtV2@384")
            .replace("ConvNeXt V2-Base (224px)", "ConvNeXtV2@224").replace("MobileNetV4-Conv-M (256px)", "MobileNetV4")
            .replace("ViT-B/16 (224px)", "ViT-B/16").replace("DINOv3-Base (256px)", "DINOv3"))


def _fig_model_dataset_heatmap() -> Path | None:
    """Headline matrix: macro-F1 for every configuration on every dataset, one glance."""
    df = _summary_df()
    df = df[(df["regime"] != "random_5fold") & (df["n_folds"] == 5) & (df["seed"] == 42)]
    if df.empty:
        return None
    order = ["trashnet", "realwaste", "mmorwad"]
    mat = df.pivot_table(index="display_name", columns="dataset", values="macro_f1_mean").reindex(columns=order).dropna()
    mat = mat.loc[mat.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    vals = mat.values.astype(float)
    im = ax.imshow(vals, cmap="YlGnBu", aspect="auto", vmin=np.min(vals) - 4, vmax=np.max(vals) + 2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([d.title() for d in order], fontsize=10)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels([_short_model(m) for m in mat.index], fontsize=9.5)
    lo, hi = vals.min(), vals.max()
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9.5, fontweight="bold",
                    color="white" if v > lo + 0.62 * (hi - lo) else "#0F172A")
    ax.set_title("Macro-F1 (%) by configuration and dataset on identical group-aware folds", pad=10)
    ax.set_xlabel("Dataset")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Macro-F1 (%)")
    ax.tick_params(length=0)
    return _save(fig, "fig_model_dataset_heatmap.pdf")


def _fig_leakage_dumbbell() -> Path | None:
    """Paired per-fold macro-F1: stratified random vs group-aware splits (RQ1)."""
    p = RESULTS_DIR / "summary" / "paired_deltas.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df = df[df["comparison_type"] == "group_minus_random"]
    if df.empty:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    labels: list[str] = []
    for yi, (_, r) in enumerate(df.sort_values(["dataset", "lhs"]).iterrows()):
        ds = str(r["dataset"])
        lhs_reg, lhs_run = str(r["lhs"]).split("/", 1)
        rhs_reg, rhs_run = str(r["rhs"]).split("/", 1)
        rand = _fold_metrics(ds, rhs_reg, rhs_run)
        grp = _fold_metrics(ds, lhs_reg, lhs_run)
        if not rand or not grp:
            continue
        rv = [100 * m["macro_f1"] for m in rand]
        gv = [100 * m["macro_f1"] for m in grp]
        ax.plot([np.mean(rv), np.mean(gv)], [yi, yi], color="#94A3B8", lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(rv, [yi] * 5, s=26, color="#64748B", alpha=0.55, zorder=2)
        ax.scatter(gv, [yi] * 5, s=26, color="#2563EB", alpha=0.55, zorder=2)
        ax.scatter([np.mean(rv)], [yi], s=110, marker="o", facecolor="white", edgecolor="#475569", lw=1.6, zorder=3)
        ax.scatter([np.mean(gv)], [yi], s=110, marker="o", color="#2563EB", edgecolor="white", lw=1.2, zorder=4)
        ax.text(max(rv + gv) + 0.25, yi, f"$\\Delta$F1 {np.mean(gv) - np.mean(rv):+.2f}", va="center", fontsize=8.5,
                color="#B91C1C" if np.mean(gv) < np.mean(rv) else "#047857")
        labels.append(f"{_short_model(lhs_run.replace('_full_ft', '').replace('_s42', ''))} \u2014 {ds.title()}")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlabel("Macro-F1 (%) per fold")
    ax.set_title("Group-aware versus stratified-random splits: paired folds (grey dots = random, blue = group; rings = means)", pad=10)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, "fig_leakage_dumbbell.pdf")


def _fig_resolution_slopes() -> Path | None:
    """Macro-F1 versus input resolution for each family, one panel per dataset (RQ4)."""
    df = _summary_df()
    df = df[(df["regime"] != "random_5fold") & (df["n_folds"] == 5) & (df["seed"] == 42)]
    if df.empty:
        return None
    fam = {"eva02": ("EVA-02", "#C0392B", "o"), "convnextv2": ("ConvNeXt V2", "#059669", "s"),
           "siglip2": ("SigLIP 2", "#2563EB", "D")}
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0), sharey=False)
    for ax, ds in zip(axes, ["trashnet", "realwaste", "mmorwad"]):
        sub = df[df["dataset"] == ds]
        for prefix, (lab, col, mk) in fam.items():
            rows = sub[sub["model_key"].str.startswith(prefix)].sort_values("img_size")
            rows = rows.drop_duplicates(subset=["img_size"])
            if len(rows) < 2:
                continue
            ax.errorbar(rows["img_size"], rows["macro_f1_mean"], yerr=rows["macro_f1_sd"],
                        marker=mk, color=col, lw=1.8, ms=7, capsize=3, label=lab)
        ax.set_title(ds.title())
        ax.set_xlabel("Input resolution (px)")
        ax.grid(alpha=0.3)
        ax.set_xticks([224, 256, 384, 448, 512])
    axes[0].set_ylabel("Macro-F1 (%), mean $\\pm$ SD over 5 folds")
    axes[0].legend(fontsize=8.5, loc="lower right")
    fig.suptitle("Resolution sensitivity by family: gains concentrate on MMoRWaD", y=1.02)
    return _save(fig, "fig_resolution_slopes.pdf")


def build_figures() -> list[Path]:
    apply_pub_style()
    ensure_dirs()
    written: list[Path] = []
    builders = [
        _build_fig_dataset_rep,
        _fig_study_overview,
        _fig_class_distribution,
        _fig_architecture,
        _fig_pareto,
        _fig_model_dataset_heatmap,
        _fig_split_consistency,
        lambda: _fig_training_curves("acc"),
        lambda: _fig_training_curves("loss"),
        _fig_confusions,
        _fig_top_confusions,
        _fig_reliability,
        _fig_qualitative,
        _fig_error_categories,
        _fig_latency_breakdown,
        _fig_sensitivity_ablations,
        _fig_leakage_dumbbell,
        _fig_resolution_slopes,
        _fig_crossdataset,
    ]
    for builder in builders:
        path = builder()
        if path is not None:
            written.append(path)
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build LaTeX tables and figures for WasteSense.")
    parser.add_argument("--check", action="store_true", help="Inspect available inputs.")
    parser.add_argument("--tables", action="store_true", help="Generate LaTeX table fragments.")
    parser.add_argument("--figures", action="store_true", help="Generate vector and compressed figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    if args.check or (not args.tables and not args.figures):
        print(json.dumps(inspect_inputs(), indent=2))
    if args.tables:
        tables = build_tables()
        print(f"Generated {len(tables)} table(s): {[p.name for p in tables]}")
    if args.figures:
        figures = build_figures()
        print(f"Generated {len(figures)} figure(s) in {FIGURE_DIR}: {[p.name for p in figures]}")


if __name__ == "__main__":
    main()
