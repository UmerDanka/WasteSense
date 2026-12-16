"""Generate publication-grade LaTeX tables and vector/compressed figures for WasteSense.

Reads structured outputs from ``audit/``, ``splits/``, and ``results/`` and writes:
- ``Paper/generated/tab_*.tex`` for inclusion via ``\\input{generated/...}``
- ``Paper/Figure/fig_*.pdf``, ``*.svg``, and ``dataset_rep.jpg``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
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
LEADER_RUN = {
    "trashnet": "dinov3_base_full_ft_r256_s42",
    "realwaste": "siglip2_base_384_full_ft_r384_s42",
    "mmorwad": "siglip2_base_512_full_ft_r512_s42",
}

MODEL_ORDER = [
    "mobilenetv4_full_ft_r256_s42",
    "convnextv2_base_full_ft_r224_s42",
    "convnextv2_base_384_full_ft_r384_s42",
    "vit_b16_full_ft_r224_s42",
    "dinov3_base_full_ft_r256_s42",
    "siglip2_base_full_ft_r256_s42",
    "siglip2_base_384_full_ft_r384_s42",
    "siglip2_base_512_full_ft_r512_s42",
    "eva02_base_full_ft_r224_s42",
    "eva02_base_448_full_ft_r448_s42",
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

# Restrained Q1 IEEE publication palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#00798C",
    "vermilion": "#C84B31",
    "ochre": "#D9822B",
    "sage": "#2E7D5B",
    "slate": "#5A6772",
    "ink": "#1E293B",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "bg_soft": "#F8FAFC",
}

FAMILY_STYLE = {
    "EVA-02": (PALETTE["vermilion"], "o"),
    "SigLIP 2": (PALETTE["navy"], "s"),
    "DINOv3": (PALETTE["sage"], "D"),
    "ConvNeXt V2": (PALETTE["ochre"], "^"),
    "ViT-B/16": (PALETTE["teal"], "P"),
    "MobileNetV4": (PALETTE["slate"], "X"),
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
        "figure.titlesize": 11.0,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "grid.color": "#E2E8F0",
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
                    if mapped_l == cname:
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

def _build_tab_datasets() -> Path:
    audit = json.loads((AUDIT_DIR / "summary.json").read_text(encoding="utf-8"))
    splits = json.loads((SPLITS_DIR / "summary.json").read_text(encoding="utf-8"))
    provenance = {
        "trashnet": (r"GitHub \cite{thung2016trashnet}", "Studio, visual groups", "trash"),
        "realwaste": (r"UCI \cite{single2023realwaste}", "Landfill, visual groups", "Textile Trash"),
        "mmorwad": (r"Zenodo 18364275 \cite{kalaitzis2026mmorwad}", "RVM, 721 physical items", "glass"),
    }
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Dataset provenance, audited counts, fold sizes, and smallest-class support. Raw and audited counts precede and follow exact-copy conflict resolution.}\label{tab:datasets}",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lllccll@{}}\toprule",
        r"\textbf{Dataset} & \textbf{Source} & \textbf{Capture \& Grouping Basis} & \textbf{Classes} & \textbf{Raw / Audited} & \textbf{Test / Fold} & \textbf{Smallest Class} \\\midrule",
    ]
    for ds, (src, grp, smallest) in provenance.items():
        reg = PRIMARY_REGIME[ds]
        sp = splits[f"{ds}_{reg}"]
        counts = audit[ds]["class_counts"]
        fold_sizes = [len(pd.read_csv(SPLITS_DIR / ds / reg / f"fold_{f}.csv").query("split=='test'")) for f in range(5)]
        f_rng = f"{min(fold_sizes)}--{max(fold_sizes)}"
        lines.append(
            f"{_ds(ds)} & {src} & {grp} & {len(sp['class_test_counts_range'])} & "
            f"{audit[ds]['readable_images']:,} / {sp['n_images']:,} & {f_rng} & {_cls(smallest)} ({counts[smallest]}) \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_datasets.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_audit_grouping() -> Path:
    splits = json.loads((SPLITS_DIR / "summary.json").read_text(encoding="utf-8"))
    audit = json.loads((AUDIT_DIR / "summary.json").read_text(encoding="utf-8"))
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Image integrity audit and object-exposure results. Multi-image groups count connected visual components or physical item IDs with at least two images. Exposure is the mean percentage of test images whose group also appears in training.}\label{tab:audit_grouping}",
        r"\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
        r" & \textbf{Exact Copies} & \textbf{Multi-Image} & \textbf{Images in} & \multicolumn{2}{c}{\textbf{Test Exposure (\%)}}\\ ",
        r"\cmidrule(l){5-6}\textbf{Dataset} & \textbf{Removed} & \textbf{Groups} & \textbf{Groups} & \textbf{Random} & \textbf{Grouped} \\\midrule",
    ]
    for ds in DATASET_ORDER:
        regime = PRIMARY_REGIME[ds]
        fold = pd.read_csv(SPLITS_DIR / ds / regime / "fold_0.csv")
        groups = fold.groupby("group_id").size()
        multi = groups[groups > 1]
        cells = [
            _ds(ds),
            str(audit[ds]["exact_pixel_extra_copies"]),
            str(len(multi)),
            f"{multi.sum():,}",
            f"{splits[ds + '_random_5fold']['mean_leaked_test_pct']:.2f}",
            f"{splits[ds + '_' + regime]['mean_leaked_test_pct']:.2f}",
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_audit_grouping.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_grouping_validation() -> Path:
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
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Validation of similarity-grouping rules: (a) alignment with 110 manually reviewed pairs on TrashNet and RealWaste; (b) validation against MMoRWaD's 721 physical item IDs (10,934 same-item pairs across 5.44M total pairs).}\label{tab:grouping_validation}",
        r"\setlength{\tabcolsep}{4.5pt}\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}\toprule",
        r"\multicolumn{7}{@{}l@{}}{\textbf{(a) TrashNet and RealWaste Threshold Calibration (110 Manually Reviewed Pairs)}} \\\midrule",
        r"\textbf{Rule} & \textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{TrashNet Grouped (Max)} & \textbf{RealWaste Grouped (Max)} \\\midrule",
        *panel_a,
        r"\midrule",
        r"\multicolumn{7}{@{}l@{}}{\textbf{(b) MMoRWaD Validation Against Ground-Truth Physical Item IDs (721 Items)}} \\\midrule",
        r"\textbf{Method} & \textbf{Flagged Pairs} & \textbf{Pair Precision} & \textbf{Pair Recall} & \textbf{Groups} & \textbf{Max Group Size} & \textbf{Residual Item Leakage} \\\midrule",
        f"pHash ($d \\le 6$) & {mm_phash_pairs:,} & {mm_phash_prec:.2f}\\% & {mm_phash_rec:.2f}\\% & -- & -- & {mm_rand_leak:.2f}\\% (random) \\\\",
        f"Raw SSCD $\\ge 0.85$ & {int(r_s85['edge_pred']):,} & {100*r_s85['edge_precision']:.2f}\\% & {100*r_s85['edge_recall']:.2f}\\% & {int(r_s85['n_groups']):,} & {int(r_s85['max_group_size']):,} & Collapsed by background \\\\",
        f"Raw DINOv2 $\\ge 0.96$ & {int(r_d96['edge_pred']):,} & {100*r_d96['edge_precision']:.2f}\\% & {100*r_d96['edge_recall']:.2f}\\% & {int(r_d96['n_groups']):,} & {int(r_d96['max_group_size']):,} & Collapsed by background \\\\",
        f"Mean-Centered SSCD $\\ge 0.65$ & {int(c_65['edge_pred']):,} & {100*c_65['edge_precision']:.2f}\\% & {100*c_65['edge_recall']:.2f}\\% & {int(c_65['n_groups']):,} & {int(c_65['max_group_size']):,} & {mm_res_cen65:.2f}\\% \\\\",
        r"\textbf{721 Physical Item IDs (Selected)} & \textbf{10,934} & \textbf{100.0\%} & \textbf{100.0\%} & \textbf{721} & \textbf{19} & \textbf{0.00\%} \\",
        r"\bottomrule\end{tabular}}",
        r"\end{table}",
        "",
    ]
    out = GENERATED_DIR / "tab_grouping_validation.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_models() -> Path:
    profiles = _profile_lookup()
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Evaluated model configurations, exact \texttt{timm} identifiers, checkpoint revisions (first ten hex characters), architecture-family peak learning rates, and active parameter counts (linear 6-class head). Full environment records are archived with every fold.}\label{tab:models}",
        r"\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrlcr@{}}\toprule",
        r"\textbf{Configuration} & \textbf{Family} & \textbf{Px} & \textbf{Params (M)} & \textbf{\texttt{timm} Identifier (Revision)} & \textbf{Backbone / Head LR} & \textbf{Citations} \\\midrule",
    ]
    cites = {
        "MobileNetV4": r"\cite{qin2024mobilenetv4}",
        "ConvNeXt V2": r"\cite{woo2023convnextv2}",
        "ViT-B/16": r"\cite{dosovitskiy2021vit,steiner2022augreg}",
        "DINOv3": r"\cite{simeoni2025dinov3}",
        "SigLIP 2": r"\cite{tschannen2025siglip2}",
        "EVA-02": r"\cite{fang2024eva02}",
    }
    for run in MODEL_ORDER:
        rec = _fold_json("trashnet", PRIMARY_REGIME["trashnet"], run, 0)
        fam = _family_of(run)
        size = int(rec["img_size"])
        mkey = rec["model_key"]
        params = profiles[(mkey, size)]["params_m"]
        rev = rec["environment"]["hf_commit_sha"][:10]
        lr_str = r"$10^{-4}$ / $10^{-3}$" if fam in ("MobileNetV4", "ConvNeXt V2") else r"$3\!\times\!10^{-5}$ / $3\!\times\!10^{-4}$"
        lines.append(
            f"{RUN_SHORT[run]} & {fam} & {size} & {params:.2f} & "
            f"\\texttt{{{_tex_escape(rec['timm_id'])}}} (\\texttt{{{rev}}}) & {lr_str} & {cites[fam]} \\\\"
        )
    lines += [r"\bottomrule\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_models.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_literature_context() -> Path:
    """Protocol-annotated prior literature accuracies with separate Supervision and Split columns."""
    bm = _summary_df()
    rows = [
        (r"\multicolumn{5}{@{}l}{\emph{CNNs and hybrids (external)}} \\"),
        (r"InceptionV3 \cite{alkilinc2025ensemble,single2023realwaste} & Supervised FT & 5-fold CV (TN); 10\%/class test (RW) & 83.00 & 89.19 \\"),
        (r"MobileNetV2 \cite{aral2018trashnet,single2023realwaste} & Supervised FT & Single split (TN); 10\%/class test (RW) & 84.00 & 88.15 \\"),
        (r"EfficientNet-B0 \cite{huynh2020sorting,shetty2026model} & Supervised FT & Single split (TN); repeated splits (RW) & 90.02 & $91.30\pm1.11$ \\"),
        (r"ResNet50 \cite{meng2020garbage,shetty2026model} & Supervised FT & Single split (TN); repeated splits (RW) & 91.40 & $90.04\pm1.22$ \\"),
        (r"ResNet34 \cite{kumsetty2023augmentation} & Supervised + aug. & Single random split (TN) & 93.10 & -- \\"),
        (r"InceptionV4 \cite{aral2018trashnet} & Supervised FT & Single random split (TN) & 94.00 & -- \\"),
        (r"DenseNet121 \cite{bircanoglu2018recyclenet,single2023realwaste} & Supervised FT & 70/13/17 split (TN); 10\%/class test (RW) & 95.00 & 89.19 \\"),
        (r"DenseNet201 + MobileNetV2 \cite{hossen2024reliable} & Supervised dual-CNN & 5-fold CV (TN) & 95.00 & -- \\"),
        (r"EfficientNet-B4 \cite{qohhar2026efficientnet} & Supervised FT & 70/20/10 stratified, MD5+pHash (RW) & -- & 93.26 \\"),
        (r"DenseNet201 + Parallel SE \cite{islam2025solutions} & Supervised channel-attn. & 70/10/20 split (TN \& RW) & 95.06 & 93.17 \\"),
        (r"EfficientNetV2 \cite{huang2021portable,younis2024landfill} & Supervised FT & 70/13/17 (TN); single split (RW) & 94.69 & 96.31 \\"),
        (r"MobileNetV4 \cite{echchidmi2026compact} & Multi-student distill. & 70/15/15 stratified split (TN) & 97.09 & -- \\"),
        (r"\midrule"),
        (r"\multicolumn{5}{@{}l}{\emph{Transformers and ensembles (external)}} \\"),
        (r"ConvNeXtLarge \cite{alkilinc2025ensemble} & Supervised FT & 5-fold CV (TN) & 92.90 & -- \\"),
        (r"Weighted CNN Ensemble \cite{alkilinc2025ensemble} & Supervised ensemble & 5-fold CV (TN) & 96.00 & -- \\"),
        (r"ViT-B/16 \cite{huang2021portable} & Supervised FT & 70/13/17 split (TN) & 96.98 & -- \\"),
        (r"\midrule"),
        (r"\multicolumn{5}{@{}l}{\emph{Frozen vision--language baselines (external)}} \\"),
        (r"EVA-CLIP-8B \cite{funk2025fewshot} & Frozen 8.2B $k$-NN & Five 70/13/17 splits (TN \& RW) & $97.36\pm1.10$ & $95.25\pm0.39$ \\"),
        (r"EVA-CLIP-18B \cite{funk2025fewshot} & Frozen 18.3B $k$-NN & Five 70/13/17 splits (TN \& RW) & $97.74\pm0.70$ & $95.80\pm0.16$ \\"),
        (r"\midrule"),
        (r"\multicolumn{5}{@{}l}{\emph{WasteSense references (this study; Table~\ref{tab:benchmark})}} \\"),
    ]
    for run, label in [
        ("dinov3_base_full_ft_r256_s42", r"\textbf{DINOv3-Base (256px)}"),
        ("siglip2_base_384_full_ft_r384_s42", r"\textbf{SigLIP 2-Base (384px)}"),
        ("eva02_base_448_full_ft_r448_s42", r"\textbf{EVA-02 Base (448px)}"),
    ]:
        tn = bm[(bm.dataset == "trashnet") & (bm.regime == PRIMARY_REGIME["trashnet"]) & (bm.run_name == run)].iloc[0]
        rw = bm[(bm.dataset == "realwaste") & (bm.regime == PRIMARY_REGIME["realwaste"]) & (bm.run_name == run)].iloc[0]
        rows.append(
            f"{label} & Supervised full FT & 5-fold group CV (60/20/20) & "
            f"${tn.acc_mean:.2f}\\pm{tn.acc_sd:.2f}$ & ${rw.acc_mean:.2f}\\pm{rw.acc_sd:.2f}$ \\\\"
        )
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\scriptsize",
        r"\caption{Published accuracy (\%) on TrashNet (TN) and RealWaste (RW) alongside our controlled references, separating supervision regime from split protocol. Train/val/test ratios (e.g., 70/13/17) and single splits denote image-level holdouts without duplicate/object isolation; 5-fold CV denotes image-level cross-validation; 5-fold group CV (60/20/20) enforces 0.00\% object/near-duplicate leakage. Hardware timings appear separately in Table~\ref{tab:profile}.}\label{tab:literature_context}",
        r"\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabularx}{\linewidth}{@{}llXrr@{}}\toprule",
        r"\textbf{Model and Study} & \textbf{Supervision / Regime} & \textbf{Reported Split Protocol} & \textbf{TrashNet} & \textbf{RealWaste} \\\midrule",
        *rows,
        r"\bottomrule\end{tabularx}",
        r"\end{table}",
        "",
    ]
    out = GENERATED_DIR / "tab_literature_context.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_benchmark() -> Path:
    """Main controlled 10-configuration benchmark table (accuracy metrics ONLY; latency in separate Table X)."""
    summary = _summary_df()
    runs = summary[(summary.regime == summary.dataset.map(PRIMARY_REGIME))
                   & summary.run_name.isin(MODEL_ORDER)].set_index(["run_name", "dataset"])
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Controlled multi-backbone benchmark across identical 5-fold group-disjoint test partitions (training seed 42; values are mean $\pm$ sample SD in \% across five folds, with Min Rec.\ denoting the fold-wise lowest class recall $\min_k R_k$). Bold marks the highest unrounded mean per column within each dataset. Computational latency and memory footprint appear separately in Table~\ref{tab:profile}.}\label{tab:benchmark}",
        r"\setlength{\tabcolsep}{3.0pt}\renewcommand{\arraystretch}{1.16}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lr rrr rrr rrr@{}}\toprule",
        r" & & \multicolumn{3}{c}{\textbf{TrashNet}} & \multicolumn{3}{c}{\textbf{RealWaste}} & \multicolumn{3}{c}{\textbf{MMoRWaD}} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        r"\textbf{Configuration} & \textbf{Px} & \textbf{Acc} & \textbf{Macro-F1} & \textbf{Min Rec.} & \textbf{Acc} & \textbf{Macro-F1} & \textbf{Min Rec.} & \textbf{Acc} & \textbf{Macro-F1} & \textbf{Min Rec.} \\\midrule",
    ]
    best_acc = runs.groupby(level="dataset").acc_mean.max()
    best_f1 = runs.groupby(level="dataset").macro_f1_mean.max()
    best_min = runs.groupby(level="dataset").worst_rec_mean.max()

    for run in MODEL_ORDER:
        row0 = runs.loc[(run, "trashnet")]
        size = int(row0.img_size)
        fields = [RUN_SHORT[run].split("@")[0], str(size)]
        for ds in DATASET_ORDER:
            r = runs.loc[(run, ds)]
            acc_s = f"{r.acc_mean:.2f}$\\pm${r.acc_sd:.2f}"
            f1_s = f"{r.macro_f1_mean:.2f}$\\pm${r.macro_f1_sd:.2f}"
            min_s = f"{r.worst_rec_mean:.2f}"
            if r.acc_mean == best_acc[ds]:
                acc_s = rf"\textbf{{{acc_s}}}"
            if r.macro_f1_mean == best_f1[ds]:
                f1_s = rf"\textbf{{{f1_s}}}"
            if r.worst_rec_mean == best_min[ds]:
                min_s = rf"\textbf{{{min_s}}}"
            fields.extend([acc_s, f1_s, min_s])
        lines.append(" & ".join(fields) + r" \\")
    lines += [r"\bottomrule\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_benchmark.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_hardest_classes() -> Path:
    """Compact 6-column summary of weakest-class recall, F1, and primary confusion route."""
    pc = pd.read_csv(RESULTS_DIR / "summary" / "per_class_summary.csv")
    tc = pd.read_csv(RESULTS_DIR / "summary" / "top_confusions.csv")
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Worst-recall class performance and primary confusion destination for each dataset's macro-F1 leader alongside the EVA-02@448 continuity reference. Complete 20-class precision, recall, and error counts appear in Table~\ref{tab:perclass}.}\label{tab:hardest_classes}",
        r"\setlength{\tabcolsep}{5.0pt}\renewcommand{\arraystretch}{1.14}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lllrrl@{}}\toprule",
        r"\textbf{Dataset} & \textbf{Model} & \textbf{Weakest Class (Fold Supp.)} & \textbf{Recall (\%)} & \textbf{F1 (\%)} & \textbf{Top Confusion Route} \\\midrule",
    ]
    for di, ds in enumerate(DATASET_ORDER):
        reg = PRIMARY_REGIME[ds]
        pair_runs = [LEADER_RUN[ds]]
        if PRIMARY_RUN not in pair_runs:
            pair_runs.append(PRIMARY_RUN)
        for run in pair_runs:
            sub = pc[(pc.dataset == ds) & (pc.regime == reg) & (pc.run_name == run)].sort_values("recall_mean")
            w = sub.iloc[0]
            sup_str = f"{int(w['support_per_fold_min'])}--{int(w['support_per_fold_max'])}" if int(w["support_per_fold_min"]) != int(w["support_per_fold_max"]) else f"{int(w['support_per_fold_min'])}"
            cls_sup = f"{_cls(str(w['class_name']))} ({sup_str})"
            c = tc[(tc.dataset == ds) & (tc.regime == reg) & (tc.run_name == run) & (tc.true_label == w["class_name"])].sort_values("error_count", ascending=False)
            if len(c) > 0:
                cr = c.iloc[0]
                route = f"$\\rightarrow$ {_cls(str(cr['pred_label']))} ({int(cr['error_count'])}; {float(cr['pct_of_true_class']):.1f}\\%)"
            else:
                route = "--"
            role = f"{RUN_SHORT[run]} ({'Leader' if run == LEADER_RUN[ds] else 'Ref.'})"
            lines.append(
                f"{_ds(ds)} & {role} & {cls_sup} & "
                f"{_ms(w, 'recall_mean', 'recall_sd', 1)} & {_ms(w, 'f1_mean', 'f1_sd', 1)} & {route} \\\\"
            )
        if di < len(DATASET_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_hardest_classes.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_checkpoint_selection() -> Path:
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
        label = f"\\textbf{{{RUN_SHORT[run]}}}" if run == PRIMARY_RUN else RUN_SHORT[run]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Validation macro-F1 (mean $\pm$ sample SD across 5 folds) and selected global epoch range (out of 20 epochs of immediate full fine-tuning) under the fixed deterministic checkpoint-selection rule.}\label{tab:checkpoint_selection}",
        r"\setlength{\tabcolsep}{4.5pt}\renewcommand{\arraystretch}{1.14}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}\toprule",
        r" & \multicolumn{2}{c}{\textbf{TrashNet}} & \multicolumn{2}{c}{\textbf{RealWaste}} & \multicolumn{2}{c}{\textbf{MMoRWaD}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"\textbf{Configuration} & \textbf{Best Val. F1 (\%)} & \textbf{Epochs} & \textbf{Best Val. F1 (\%)} & \textbf{Epochs} & \textbf{Best Val. F1 (\%)} & \textbf{Epochs} \\\midrule",
        *rows,
        r"\bottomrule\end{tabular}}",
        r"\end{table}",
        "",
    ]
    out = GENERATED_DIR / "tab_checkpoint_selection.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_perclass() -> Path:
    df = pd.read_csv(RESULTS_DIR / "summary" / "per_class_summary.csv")
    df = df[df["run_name"] == PRIMARY_RUN]
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Out-of-fold class-wise performance for EVA-02 Base (448px) across all 20 dataset categories (5-fold mean $\pm$ sample SD). Weakest category per dataset is highlighted in bold.}\label{tab:perclass}",
        r"\setlength{\tabcolsep}{4.5pt}\renewcommand{\arraystretch}{1.10}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
        r"\textbf{Dataset / Category} & \textbf{Support / Fold} & \textbf{Precision (\%)} & \textbf{Recall (\%)} & \textbf{F1-Score (\%)} & \textbf{OOF Errors (of Total)} \\\midrule",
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
            sup_str = f"{int(r['support_per_fold_min'])}--{int(r['support_per_fold_max'])}" if int(r["support_per_fold_min"]) != int(r["support_per_fold_max"]) else f"{int(r['support_per_fold_min'])}"
            err_str = f"{int(r['oof_error_count'])} / {int(r['support_total_oof'])}"
            lines.append(
                f"{b0}{r['disp']}{b1} & {sup_str} & {_ms(r, 'precision_mean', 'precision_sd')} & "
                f"{b0}{_ms(r, 'recall_mean', 'recall_sd')}{b1} & {_ms(r, 'f1_mean', 'f1_sd')} & {err_str} \\\\"
            )
        if di < len(DATASET_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_perclass.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_topconfusions() -> Path:
    df = pd.read_csv(RESULTS_DIR / "summary" / "top_confusions.csv")
    df = df[df["run_name"] == PRIMARY_RUN].sort_values(["dataset", "error_count"], ascending=[True, False])
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Largest out-of-fold confusion routes for EVA-02 Base (448px): top five directed off-diagonal error pairs per dataset with true-class support and percentage share.}\label{tab:topconfusions}",
        r"\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular}{@{}llrrr@{}}\toprule",
        r"\textbf{Dataset} & \textbf{True $\rightarrow$ Predicted} & \textbf{OOF Errors} & \textbf{True Support} & \textbf{\% of True Class} \\\midrule",
    ]
    for di, ds in enumerate(DATASET_ORDER):
        for _, r in df[df["dataset"] == ds].head(5).iterrows():
            lines.append(
                f"{_ds(ds)} & {_cls(str(r['true_label']))} $\\rightarrow$ {_cls(str(r['pred_label']))} & "
                f"{int(r['error_count'])} & {int(r['true_class_support']):,} & {float(r['pct_of_true_class']):.2f}\\% \\\\"
            )
        if di < len(DATASET_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_topconfusions.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_profile_stages() -> Path:
    prof = { (p["model_key"], int(p["img_size"])): p for p in _profile_data()["profiles"] }
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Computational profile loaded directly from saved Fold-0 trained \texttt{.pt} checkpoints on an NVIDIA GeForce RTX 3060 Laptop GPU (BF16). Panel~A reports single-image stage medians and end-to-end latency percentiles (20 warm-up and 100 timed iterations on in-memory RGB inputs; TrashNet 6-class checkpoints reported, verified across saved 9-class RealWaste and 5-class MMoRWaD checkpoints within $0.79$~ms mean forward-pass spread). Panel~B reports active model parameters (excluding detached SigLIP~2 text towers), preloaded GPU batch-32 throughput, and peak allocated GPU memory.}\label{tab:profile}",
        r"\setlength{\tabcolsep}{3.8pt}\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule",
        r"\multicolumn{9}{@{}l}{\textit{A. Single-image in-memory latency breakdown and percentiles (ms)}} \\\midrule",
        r" & \multicolumn{4}{c}{\textbf{Stage Medians (ms)}} & \multicolumn{4}{c}{\textbf{End-to-End Total (ms)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Configuration} & \textbf{Prep} & \textbf{H2D} & \textbf{Fwd} & \textbf{Read} & \textbf{Mean} & \textbf{Median} & \textbf{p95} & \textbf{p99} \\\midrule",
    ]
    for run in MODEL_ORDER:
        rec = _fold_json("trashnet", PRIMARY_REGIME["trashnet"], run, 0)
        r = prof[(rec["model_key"], int(rec["img_size"]))]
        cells = [RUN_SHORT[run]]
        cells.extend(f"{r[stage]['median_ms']:.2f}" for stage in ["preprocess", "h2d_transfer", "forward_inference", "prediction_readback"])
        for metric in ["mean_ms", "median_ms", "p95_ms", "p99_ms"]:
            val = f"{r['total_end_to_end'][metric]:.1f}"
            cells.append(rf"\textbf{{{val}}}" if metric == "median_ms" else val)
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule\end{tabular}\par\medskip",
        r"\begin{tabular}{@{}lrrrr@{}}\toprule",
        r"\multicolumn{5}{@{}l}{\textit{B. Active parameter count, preloaded batch throughput, and peak allocated VRAM}} \\\midrule",
        r"\textbf{Configuration} & \textbf{Params (M)} & \textbf{Batch 32 (img/s)} & \textbf{Peak B=1 (MiB)} & \textbf{Peak B=32 (MiB)} \\\midrule",
    ]
    for run in MODEL_ORDER:
        rec = _fold_json("trashnet", PRIMARY_REGIME["trashnet"], run, 0)
        r = prof[(rec["model_key"], int(rec["img_size"]))]
        cells = [
            RUN_SHORT[run],
            f"{r['params_m']:.2f}",
            rf"\textbf{{{r['throughput_batch_img_s']:.1f}}}",
            f"{r['peak_vram_b1_mb']:.1f}",
            f"{r['peak_vram_batch_mb']:.1f}",
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_profile.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_ablations() -> Path:
    paired = pd.read_csv(RESULTS_DIR / "summary" / "paired_deltas.csv")
    seeds = pd.read_csv(RESULTS_DIR / "summary" / "seed_variance_summary.csv")
    bm = _summary_df()
    prof = _profile_lookup()

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\scriptsize",
        r"\caption{Complete sensitivity analyses (mean $\pm$ sample SD). Split regimes match fold indices (different test objects); resolution contrasts share identical test images.}\label{tab:ablations}",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.12}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrrr@{}}\toprule",
        r"\textbf{Comparison} & \textbf{Dataset} & \textbf{$\Delta$ Acc. (pp)} & \textbf{$\Delta$ Macro-F1 (pp)} & \textbf{$\Delta$ Min Rec. (pp)} & \textbf{Note / Speed Ratio} \\\midrule",
        r"\multicolumn{6}{@{}l}{\textit{(a) Duplicate-Leakage Sensitivity: Group-Aware Minus Stratified Random (5 paired fold indices)}} \\",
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
            f"{float(r['delta_f1_mean']):+.2f} $\\pm$ {float(r['delta_f1_sd']):.2f} & {dw:+.2f} $\\pm$ {dws:.2f} & 5 fold indices \\\\"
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
    lines.append(r"\multicolumn{6}{@{}l}{\textit{(c) Input-Resolution Increases Across 5 Paired Test Folds (High Resolution Minus Low Resolution)}} \\")
    res_pairs = [
        ("eva02_base_full_ft_r224_s42", "eva02_base_448_full_ft_r448_s42", r"EVA-02 Base: 224 $\rightarrow$ 448px", ("eva02_base", 224), ("eva02_base_448", 448)),
        ("convnextv2_base_full_ft_r224_s42", "convnextv2_base_384_full_ft_r384_s42", r"ConvNeXt V2-Base: 224 $\rightarrow$ 384px", ("convnextv2_base", 224), ("convnextv2_base_384", 384)),
        ("siglip2_base_full_ft_r256_s42", "siglip2_base_384_full_ft_r384_s42", r"SigLIP 2-Base: 256 $\rightarrow$ 384px", ("siglip2_base", 256), ("siglip2_base_384", 384)),
        ("siglip2_base_384_full_ft_r384_s42", "siglip2_base_512_full_ft_r512_s42", r"SigLIP 2-Base: 384 $\rightarrow$ 512px", ("siglip2_base_384", 384), ("siglip2_base_512", 512)),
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
    lines += [r"\bottomrule\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_ablations.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_ablation_summary() -> Path:
    """Clean 3-panel sensitivity summary with zero missing cells."""
    paired = pd.read_csv(RESULTS_DIR / "summary" / "paired_deltas.csv")
    seeds = pd.read_csv(RESULTS_DIR / "summary" / "seed_variance_summary.csv").set_index("dataset")
    bm = _summary_df()
    prof = _profile_lookup()

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\scriptsize",
        r"\caption{Ablation summary separating (a) split-leakage deltas, (b) fixed-Fold~0 training-seed variance versus 5-fold partition SD, and (c) end-to-end input-resolution contrasts across identical test folds. Full 12-pair resolution contrasts appear in Table~\ref{tab:ablations}.}\label{tab:split_probe}",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabularx}{\linewidth}{@{}lXrrr@{}}\toprule",
        r"\multicolumn{5}{@{}l@{}}{\textit{(a) Duplicate-Leakage Sensitivity (Group-Disjoint Minus Stratified Random, 5 paired fold indices)}} \\\midrule",
        r"\textbf{Model} & \textbf{Dataset} & \textbf{$\Delta$ Acc. (pp)} & \textbf{$\Delta$ Macro-F1 (pp)} & \textbf{$\Delta$ Min Rec. (pp)} \\\midrule",
    ]
    order_pairs = [
        ("dinov3_base_full_ft_r256_s42", "trashnet"),
        ("dinov3_base_full_ft_r256_s42", "realwaste"),
        ("dinov3_base_full_ft_r256_s42", "mmorwad"),
        ("siglip2_base_384_full_ft_r384_s42", "trashnet"),
        ("siglip2_base_384_full_ft_r384_s42", "realwaste"),
    ]
    for run, ds in order_pairs:
        pr = paired[(paired.dataset == ds) & (paired.lhs.str.endswith("/" + run))].iloc[0]
        lreg, lrun = str(pr["lhs"]).split("/")
        rreg, rrun = str(pr["rhs"]).split("/")
        lm = _fold_metrics(ds, lreg, lrun)
        rm = _fold_metrics(ds, rreg, rrun)
        dw, dws = _paired_delta([100 * m["worst_class_recall"] for m in rm], [100 * m["worst_class_recall"] for m in lm])
        lines.append(
            f"{RUN_SHORT[run]} & {_ds(ds)} & "
            f"{float(pr['delta_acc_mean']):+.2f} $\\pm$ {float(pr['delta_acc_sd']):.2f} & "
            f"{float(pr['delta_f1_mean']):+.2f} $\\pm$ {float(pr['delta_f1_sd']):.2f} & "
            f"{dw:+.2f} $\\pm$ {dws:.2f} \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{5}{@{}l@{}}{\textit{(b) Training-Seed SD on Fixed Fold~0 (DINOv3@256, Seeds 42/43/44) vs.\ 5-Fold Partition SD}} \\\midrule",
        r"\textbf{Model} & \textbf{Dataset} & \textbf{3-Seed Acc. SD} & \textbf{3-Seed F1 SD} & \textbf{5-Fold Part. F1 SD} \\\midrule",
    ]
    for ds in DATASET_ORDER:
        sr = seeds.loc[ds]
        part = bm[(bm.dataset == ds) & (bm.run_name == "dinov3_base_full_ft_r256_s42") & (bm.regime != "random_5fold")].iloc[0]
        lines.append(
            f"DINOv3@256 & {_ds(ds)} & {float(sr['acc_seed_sd']):.2f} & "
            f"{float(sr['macro_f1_seed_sd']):.2f} & {float(part['macro_f1_sd']):.2f} \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{5}{@{}l@{}}{\textit{(c) End-to-End Input-Resolution Upgrades Across Identical 5-Fold Test Partitions}} \\\midrule",
        r"\textbf{Resolution Upgrade} & \textbf{Dataset} & \textbf{$\Delta$ Macro-F1 (pp)} & \textbf{$\Delta$ Min Rec. (pp)} & \textbf{Batch-32 Speed Ratio} \\\midrule",
    ]
    res_hi = [
        ("eva02_base_full_ft_r224_s42", "eva02_base_448_full_ft_r448_s42", r"EVA-02: 224 $\rightarrow$ 448px", ("eva02_base", 224), ("eva02_base_448", 448)),
        ("siglip2_base_full_ft_r256_s42", "siglip2_base_512_full_ft_r512_s42", r"SigLIP 2: 256 $\rightarrow$ 512px", ("siglip2_base", 256), ("siglip2_base_512", 512)),
    ]
    for ds in DATASET_ORDER:
        reg = PRIMARY_REGIME[ds]
        for lo_r, hi_r, label, plo, phi in res_hi:
            lo, hi = _fold_metrics(ds, reg, lo_r), _fold_metrics(ds, reg, hi_r)
            df1, df1s = _paired_delta([100 * m["macro_f1"] for m in lo], [100 * m["macro_f1"] for m in hi])
            dw, dws = _paired_delta([100 * m["worst_class_recall"] for m in lo], [100 * m["worst_class_recall"] for m in hi])
            spd_ratio = prof[phi]["throughput_batch_img_s"] / prof[plo]["throughput_batch_img_s"]
            lines.append(
                f"{label} & {_ds(ds)} & {df1:+.2f} $\\pm$ {df1s:.2f} & "
                f"{dw:+.2f} $\\pm$ {dws:.2f} & {spd_ratio:.2f}$\\times$ \\\\"
            )

    lines += [r"\bottomrule\end{tabularx}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_split_probe.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_crossdataset() -> tuple[Path, Path]:
    df = pd.read_csv(RESULTS_DIR / "cross_dataset" / "summary.csv")
    indom = _compute_in_domain_canonical_oof()

    # Compact main-body 6x6 masked macro-F1 + in-domain delta matrix
    pair_order = [
        ("realwaste", "trashnet", 5),
        ("mmorwad", "trashnet", 4),
        ("trashnet", "realwaste", 5),
        ("mmorwad", "realwaste", 4),
        ("trashnet", "mmorwad", 4),
        ("realwaste", "mmorwad", 4),
    ]
    main_rows = []
    for src, tgt, nc in pair_order:
        sub = df[(df.source_dataset == src) & (df.target_dataset == tgt)]
        best_val = sub["masked_macro_f1"].max()
        cells = [f"{_ds(src)} $\\rightarrow$ {_ds(tgt)} ({nc})"]
        for mkey in CROSS_MODELS:
            r = sub[sub.model_key == mkey].iloc[0]
            mf1 = 100.0 * float(r["masked_macro_f1"])
            delta = mf1 - indom[(mkey, tgt, nc)]
            cell = f"{mf1:.1f} ({delta:+.1f})"
            if float(r["masked_macro_f1"]) == best_val:
                cell = rf"\textbf{{{mf1:.1f}}} ({delta:+.1f})"
            cells.append(cell)
        main_rows.append(" & ".join(cells) + r" \\")

    compact = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\scriptsize",
        r"\caption{Zero-shot cross-dataset transfer matrix using Fold-0 group-CV checkpoints (zero target tuning). Values report masked macro-F1 (\%; $\Delta$ pp relative to the same model's in-domain out-of-fold canonical baseline on the target dataset). TrashNet $\leftrightarrow$ RealWaste evaluates five shared classes; pairs involving MMoRWaD merge Cardboard and Paper into four shared macro-classes. Complete unmasked metrics appear in Table~\ref{tab:crossfull}.}\label{tab:crossdataset}",
        r"\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.14}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}\toprule",
        r"\textbf{Source $\rightarrow$ Target (Classes)} & \textbf{EVA-02@448} & \textbf{SigLIP2@512} & \textbf{SigLIP2@384} & \textbf{DINOv3@256} & \textbf{ConvNeXtV2@384} & \textbf{MobileNetV4@256} \\\midrule",
        *main_rows,
        r"\bottomrule\end{tabular}}",
        r"\end{table}",
        "",
    ]
    out_main = GENERATED_DIR / "tab_crossdataset.tex"
    out_main.write_text("\n".join(compact), encoding="utf-8")

    # Full supplementary table
    full = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\scriptsize",
        r"\caption{Full cross-dataset transfer results (Fold-0 group-CV checkpoints, zero target tuning) across all 36 directed model--dataset pairs.}\label{tab:crossfull}",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.05}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}\toprule",
        r"\textbf{Model} & \textbf{Source $\rightarrow$ Target (Classes)} & \textbf{In-Dom. F1} & \textbf{Masked F1} & \textbf{$\Delta$ (pp)} & \textbf{Unmasked F1} & \textbf{Worst Rec.} \\\midrule",
    ]
    src_ord = {d: i for i, d in enumerate(DATASET_ORDER)}
    sub = df.copy()
    sub["m_ord"] = sub["model_key"].apply(lambda k: CROSS_MODELS.index(k))
    sub["s_ord"] = sub["source_dataset"].apply(lambda d: src_ord[d])
    sub = sub.sort_values(["s_ord", "m_ord", "target_dataset"])
    for _, r in sub.iterrows():
        src, tgt = str(r["source_dataset"]), str(r["target_dataset"])
        mkey, nc = str(r["model_key"]), int(r["num_canonical_classes"])
        ind = indom[(mkey, tgt, nc)]
        mf1 = 100.0 * float(r["masked_macro_f1"])
        full.append(
            f"{RUN_SHORT[MODEL_KEY_TO_RUN[mkey]]} & {_ds(src)} $\\rightarrow$ {_ds(tgt)} ({nc}) & "
            f"{ind:.1f} & {mf1:.1f} & {mf1 - ind:+.1f} & {100.0 * float(r['unmasked_macro_f1']):.1f} & "
            f"{100.0 * float(r['masked_worst_class_recall']):.1f} \\\\"
        )
    full += [r"\bottomrule\end{tabular}}", r"\end{table}", ""]
    out_full = GENERATED_DIR / "tab_crossdataset_full.tex"
    out_full.write_text("\n".join(full), encoding="utf-8")
    return out_main, out_full


def _build_tab_supp_folds() -> Path:
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Individual held-out test macro-F1 (\%) by fold alongside five-fold accuracy and macro-F1 summaries (mean $\pm$ sample SD, seed 42).}\label{tab:supp_folds}",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.04}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule",
        r"\textbf{Configuration} & \textbf{Fold 0} & \textbf{Fold 1} & \textbf{Fold 2} & \textbf{Fold 3} & \textbf{Fold 4} & \textbf{Accuracy (\%)} & \textbf{Macro-F1 (\%)} \\\midrule",
    ]
    for di, ds in enumerate(DATASET_ORDER):
        lines.append(r"\multicolumn{8}{@{}l}{\textbf{" + _ds(ds) + r"}} \\")
        for run in MODEL_ORDER:
            folds = _fold_metrics(ds, PRIMARY_REGIME[ds], run)
            f1 = np.array([100 * m["macro_f1"] for m in folds])
            acc = np.array([100 * m["accuracy"] for m in folds])
            cells = [
                RUN_SHORT[run],
                *(f"{v:.2f}" for v in f1),
                fr"{acc.mean():.2f} $\pm$ {acc.std(ddof=1):.2f}",
                fr"{f1.mean():.2f} $\pm$ {f1.std(ddof=1):.2f}",
            ]
            lines.append(" & ".join(cells) + r" \\")
        if di < len(DATASET_ORDER) - 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_supp_folds.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_supp_agreement() -> Path:
    df = _summary_df()
    df = df[(df["regime"] != "random_5fold") & (df["n_folds"] == 5) & (df["seed"] == 42)]
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\scriptsize",
        r"\caption{Classification agreement (Cohen's $\kappa$, multiclass MCC), unsmoothed test cross-entropy loss (5-fold mean $\pm$ sample SD), and pooled out-of-fold calibration (ECE) and selective prediction risk (AURC).}\label{tab:supp_agreement}",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.10}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}\toprule",
        r"\textbf{Dataset} & \textbf{Configuration} & \textbf{Cohen's $\kappa$} & \textbf{MCC} & \textbf{Test CE Loss} & \textbf{OOF ECE} & \textbf{OOF AURC} \\\midrule",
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
            b0, b1 = (r"\textbf{", "}") if run == LEADER_RUN[ds] else ("", "")
            lines.append(
                f"{_ds(ds)} & {b0}{RUN_SHORT[run]}{b1} & "
                f"{np.mean(kappas):.4f} $\\pm$ {np.std(kappas, ddof=1):.4f} & "
                f"{np.mean(mccs):.4f} $\\pm$ {np.std(mccs, ddof=1):.4f} & "
                f"{np.mean(losses):.3f} $\\pm$ {np.std(losses, ddof=1):.3f} & "
                f"{float(r['oof_ece']):.4f} & {float(r['oof_aurc']):.5f} \\\\"
            )
        if di < len(DATASET_ORDER) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_supp_agreement.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _build_tab_old_vs_new() -> Path:
    earlier = {"trashnet": ("97.22", "0.59", "95.94", "0.89"), "realwaste": ("97.40", "0.89", "97.45", "0.86")}
    summary = _summary_df()
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\small",
        r"\caption{EVA-02 Base at 448 pixels across the earlier WasteSense evaluation (repeated image-level holdouts, 70\% train fraction, staged schedule) and the current group-disjoint protocol (60\% train fraction, immediate 20-epoch full fine-tuning). Mean $\pm$ sample SD (\%).}\label{tab:old_vs_new}",
        r"\begin{tabular}{@{}llrr@{}}\toprule",
        r"\textbf{Dataset} & \textbf{Study Protocol} & \textbf{Accuracy (\%)} & \textbf{Macro-F1 (\%)} \\\midrule",
    ]
    for ds, (acc, acc_sd, f1, f1_sd) in earlier.items():
        row = summary[(summary.dataset == ds) & (summary.regime == PRIMARY_REGIME[ds]) & (summary.run_name == PRIMARY_RUN)].iloc[0]
        lines += [
            fr"{_ds(ds)} & Earlier protocol & {acc} $\pm$ {acc_sd} & {f1} $\pm$ {f1_sd} \\",
            fr" & Current group-CV & {_ms(row, 'acc_mean', 'acc_sd')} & {_ms(row, 'macro_f1_mean', 'macro_f1_sd')} \\",
            r"\addlinespace",
        ]
    lines += [r"\bottomrule\end{tabular}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_old_vs_new.tex"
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
        _build_tab_literature_context,
        _build_tab_benchmark,
        _build_tab_hardest_classes,
        _build_tab_old_vs_new,
        _build_tab_checkpoint_selection,
        _build_tab_perclass,
        _build_tab_topconfusions,
        _build_tab_profile_stages,
        _build_tab_ablations,
        _build_tab_ablation_summary,
        _build_tab_supp_folds,
        _build_tab_supp_agreement,
    ):
        path = builder()
        if path is not None:
            written.append(path)
    p1, p2 = _build_tab_crossdataset()
    written.extend([p1, p2])
    return written


# ---------------------------------------------------------------------------
# FIGURE HELPERS & BUILDERS (Q1 IEEE STYLE)
# ---------------------------------------------------------------------------

def _save(fig: plt.Figure, name: str, **kwargs) -> Path:
    out = FIGURE_DIR / name
    kwargs.setdefault("pad_inches", 0.02)
    fig.savefig(out, bbox_inches="tight", dpi=220, **kwargs)
    plt.close(fig)
    return out


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#F8FAFC",
    ec: str = "#94A3B8",
    lw: float = 0.85,
    r: float = 0.08,
    ls: str = "-",
    zorder: float = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#334155",
    lw: float = 1.15,
    rad: float = 0.0,
    ls: str = "-",
    zorder: float = 4,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=4.2,head_width=2.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _crop_square(path: Path, size: int = 240) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        side = min(im.size)
        x0 = (im.width - side) // 2
        y0 = (im.height - side) // 2
        return np.asarray(im.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.Resampling.LANCZOS))


def _fig_teaser() -> Path:
    """Clean, aesthetically simple smart-bin optical sorting pipeline without confusing error loops."""
    fig, ax = plt.subplots(figsize=(7.4, 2.40))
    ax.set(xlim=(0.05, 12.85), ylim=(0.18, 4.60))
    ax.axis("off")

    ax.text(1.75, 4.35, "Mixed Waste Stream", ha="center", va="center", fontsize=9.0, weight="bold", color=PALETTE["navy"])
    ax.add_patch(Rectangle((0.20, 0.78), 3.10, 0.22, fc="#CBD5E1", ec=PALETTE["slate"], lw=0.8, zorder=2))
    for wx in [0.50, 1.33, 2.16, 3.00]:
        ax.add_patch(Circle((wx, 0.89), 0.07, fc=PALETTE["slate"], ec="none", zorder=3))

    df_tn = pd.read_csv(SPLITS_DIR / "trashnet" / PRIMARY_REGIME["trashnet"] / "fold_0.csv")
    df_rw = pd.read_csv(SPLITS_DIR / "realwaste" / PRIMARY_REGIME["realwaste"] / "fold_0.csv")
    sample_specs = [
        (0.32, 1.10, df_tn, "glass"),
        (1.06, 1.10, df_tn, "metal"),
        (1.80, 1.10, df_tn, "plastic"),
        (2.54, 1.10, df_rw, "Miscellaneous Trash"),
    ]
    for sx, sy, df_src, cls_name in sample_specs:
        p = REPO_ROOT / df_src.loc[df_src.label == cls_name, "path"].sort_values().iloc[0]
        ax.imshow(_crop_square(p, 140), extent=(sx, sx + 0.66, sy, sy + 0.66), aspect="auto", zorder=3)
        ax.add_patch(Rectangle((sx, sy), 0.66, 0.66, fill=False, ec=PALETTE["slate"], lw=0.75, zorder=4))

    _arrow(ax, (3.38, 1.43), (4.15, 1.43), color=PALETTE["navy"], lw=1.45)

    _rbox(ax, 4.25, 2.92, 1.28, 0.84, fc="#F0FDFA", ec=PALETTE["teal"], lw=1.05, r=0.12, zorder=3)
    ax.add_patch(Circle((4.89, 3.34), 0.23, fc=PALETTE["teal"], ec=PALETTE["navy"], lw=1.0, zorder=4))
    ax.add_patch(Circle((4.89, 3.34), 0.10, fc="white", ec="none", zorder=5))
    ax.text(4.89, 4.08, "Camera", ha="center", va="center", fontsize=8.8, weight="bold", color=PALETTE["navy"])
    ax.add_patch(Polygon([(4.65, 2.92), (5.13, 2.92), (5.46, 1.06), (4.32, 1.06)],
                         closed=True, fc="#CCFBF1", ec=PALETTE["teal"], lw=0.7, ls=":", alpha=0.45, zorder=1))
    _rbox(ax, 4.44, 1.10, 0.90, 0.68, fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, r=0.06, zorder=3)
    ax.imshow(_crop_square(REPO_ROOT / df_tn.loc[df_tn.label == "plastic", "path"].sort_values().iloc[2], 140),
              extent=(4.50, 5.28, 1.15, 1.73), aspect="auto", zorder=4)

    _arrow(ax, (5.52, 1.84), (6.12, 2.28), color=PALETTE["navy"], lw=1.45)

    _rbox(ax, 6.18, 1.28, 2.45, 2.08, fc=PALETTE["navy"], ec=PALETTE["navy"], lw=1.0, r=0.18, zorder=3)
    ax.text(7.405, 2.98, "Vision\nClassifier", ha="center", va="center", fontsize=8.8, weight="bold", color="white", zorder=4)
    net_layers = [
        [(6.70, 2.18), (6.70, 1.88), (6.70, 1.58)],
        [(7.405, 2.31), (7.405, 2.02), (7.405, 1.74), (7.405, 1.45)],
        [(8.11, 2.18), (8.11, 1.88), (8.11, 1.58)],
    ]
    for a in net_layers[0]:
        for b in net_layers[1]:
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#93C5FD", lw=0.7, alpha=0.55, zorder=4)
    for a in net_layers[1]:
        for b in net_layers[2]:
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#93C5FD", lw=0.7, alpha=0.55, zorder=4)
    for li, layer in enumerate(net_layers):
        for nx, ny in layer:
            ax.add_patch(Circle((nx, ny), 0.085, fc="#FEF3C7" if li == 1 else "#E0F2FE", ec=PALETTE["navy"], lw=0.5, zorder=5))

    ax.text(11.30, 4.35, "Sorted Output Bins", ha="center", va="center", fontsize=9.0, weight="bold", color=PALETTE["navy"])
    bins = [
        ("Glass", PALETTE["teal"], "#CCFBF1", 3.42),
        ("Metal", PALETTE["slate"], "#E2E8F0", 2.68),
        ("Paper", PALETTE["sage"], "#D1FAE5", 1.94),
        ("Plastic", PALETTE["navy"], "#DBEAFE", 1.20),
        ("Residual", PALETTE["vermilion"], "#FEE2E2", 0.30),
    ]
    ax.plot([9.75, 12.70], [1.02, 1.02], color="#CBD5E1", lw=0.85, ls="--", zorder=2)
    for lbl, col, bg, by in bins:
        _arrow(ax, (8.68, 2.30), (9.74, by + 0.28), color=col, lw=1.2)
        body = Polygon([(9.88, by + 0.44), (10.42, by + 0.44), (10.36, by + 0.02), (9.94, by + 0.02)],
                       closed=True, fc=bg, ec=col, lw=1.1, zorder=3)
        ax.add_patch(body)
        _rbox(ax, 9.83, by + 0.45, 0.64, 0.09, fc=col, ec=col, lw=0.0, r=0.03, zorder=4)
        ax.add_patch(Arc((10.15, by + 0.54), 0.20, 0.10, theta1=0, theta2=180, color=col, lw=1.0, zorder=4))
        _rbox(ax, 10.64, by + 0.06, 2.02, 0.44, fc=bg, ec=col, lw=0.95, r=0.09, zorder=3)
        ax.text(11.65, by + 0.28, lbl, ha="center", va="center", fontsize=8.2, weight="bold", color=col, zorder=4)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(FIGURE_DIR / "fig_teaser.svg", bbox_inches="tight", pad_inches=0.02)
    return _save(fig, "fig_teaser.pdf")


def _build_fig_dataset_rep() -> Path:
    """3x5 dataset sample montage with tight horizontal spacing and 5 common material/residual columns."""
    labels = [
        ("glass", "metal", "paper", "plastic", "trash"),
        ("Glass", "Metal", "Paper", "Plastic", "Miscellaneous Trash"),
        ("glass", "metal", "paper_cardboard", "plastic", "composite"),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(7.45, 4.75))
    col_titles = ["Glass", "Metal", "Paper / Cardboard", "Plastic", "Residual / Composite"]
    for row, (ds, classes) in enumerate(zip(DATASET_ORDER, labels)):
        df = pd.read_csv(SPLITS_DIR / ds / PRIMARY_REGIME[ds] / "fold_0.csv")
        for j, cls in enumerate(classes):
            path = df.loc[df.label == cls, "path"].sort_values().iloc[0]
            axes[row, j].imshow(_crop_square(REPO_ROOT / path, 280))
            axes[row, j].set_xticks([])
            axes[row, j].set_yticks([])
            for sp in axes[row, j].spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.8)
            title_txt = col_titles[j] if row == 0 else _cls(cls)
            axes[row, j].set_title(title_txt, fontsize=8.6, pad=4, weight="bold" if row == 0 else "normal", color=PALETTE["ink"])
        axes[row, 0].set_ylabel(_ds(ds), fontsize=10.0, weight="bold", color=PALETTE["navy"], labelpad=8)
    fig.subplots_adjust(left=0.065, right=0.992, top=0.93, bottom=0.02, wspace=0.05, hspace=0.23)
    out = FIGURE_DIR / "dataset_rep.jpg"
    fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.02, pil_kwargs={"quality": 88, "optimize": True})
    plt.close(fig)
    return out


def _fig_methodology() -> Path:
    """Graphical 5-stage horizontal WasteSense workflow with embedded visual motifs."""
    fig, ax = plt.subplots(figsize=(7.4, 2.15))
    ax.set(xlim=(0.06, 15.52), ylim=(0.10, 4.22))
    ax.axis("off")

    df_tn = pd.read_csv(SPLITS_DIR / "trashnet" / PRIMARY_REGIME["trashnet"] / "fold_0.csv")
    df_rw = pd.read_csv(SPLITS_DIR / "realwaste" / PRIMARY_REGIME["realwaste"] / "fold_0.csv")
    df_mm = pd.read_csv(SPLITS_DIR / "mmorwad" / PRIMARY_REGIME["mmorwad"] / "fold_0.csv")

    cards = [
        ("01", "Datasets", "3 Domains · 10,579", PALETTE["slate"]),
        ("02", "Integrity Audit", "SSCD+DINOv2 · 721 IDs", PALETTE["teal"]),
        ("03", "Group 5-Fold", "60/20/20 · 0% Leak", PALETTE["navy"]),
        ("04", "Fine-Tuning", "10 Configs · 20 Ep", PALETTE["ochre"]),
        ("05", "Multi-Axis Eval", "F1 · Shift · Latency", PALETTE["sage"]),
    ]
    w, gap = 2.74, 0.40
    for i, (num, title, stat, col) in enumerate(cards):
        x = 0.14 + i * (w + gap)
        cx = x + w / 2
        _rbox(ax, x, 0.18, w, 3.96, fc="#FFFFFF", ec=col, lw=1.05, r=0.14, zorder=2)
        _rbox(ax, x, 3.48, w, 0.66, fc=col, ec=col, lw=0.0, r=0.10, zorder=3)
        ax.text(x + 0.28, 3.81, num, ha="center", va="center", fontsize=7.8, weight="bold", color="#CBD5E1", zorder=4)
        ax.text(x + 0.56, 3.81, title, ha="left", va="center", fontsize=7.6, weight="bold", color="white", zorder=4)
        # Footer stat strip — generous width & compact type so text never clips pill border
        _rbox(ax, x + 0.08, 0.28, w - 0.16, 0.44, fc="#F8FAFC", ec="#E2E8F0", lw=0.65, r=0.06, zorder=3)
        ax.text(cx, 0.50, stat, ha="center", va="center", fontsize=5.85, weight="bold", color=PALETTE["ink"], zorder=4)

        # Dedicated vector graphic inside canvas (y=0.88 .. 3.30)
        if i == 0:
            # 3 staggered dataset thumbnails labeled directly with full dataset names
            crops = [
                (REPO_ROOT / df_tn.loc[df_tn.label == "plastic", "path"].sort_values().iloc[0], x + 0.20, 2.34, "TrashNet", PALETTE["navy"]),
                (REPO_ROOT / df_rw.loc[df_rw.label == "Plastic", "path"].sort_values().iloc[0], x + 0.48, 1.62, "RealWaste", PALETTE["teal"]),
                (REPO_ROOT / df_mm.loc[df_mm.label == "plastic", "path"].sort_values().iloc[0], x + 0.76, 0.90, "MMoRWaD", PALETTE["ochre"]),
            ]
            for cpath, tx, ty, d_lbl, d_col in crops:
                ax.imshow(_crop_square(cpath, 120), extent=(tx, tx + 0.66, ty, ty + 0.66), aspect="auto", zorder=3)
                ax.add_patch(Rectangle((tx, ty), 0.66, 0.66, fill=False, ec=d_col, lw=0.80, zorder=4))
                ax.text(tx + 0.76, ty + 0.33, d_lbl, ha="left", va="center", fontsize=6.0, weight="bold", color=d_col, zorder=4)
        elif i == 1:
            # Visual graph motif: cluster + separated singleton nodes
            c_pts = [(cx - 0.78, 2.58), (cx - 0.12, 2.88), (cx - 0.32, 2.02)]
            for u, v in [(0, 1), (1, 2), (0, 2)]:
                ax.plot([c_pts[u][0], c_pts[v][0]], [c_pts[u][1], c_pts[v][1]], color=PALETTE["sage"], lw=1.5, zorder=3)
            for px, py in c_pts:
                ax.add_patch(Circle((px, py), 0.14, fc=PALETTE["sage"], ec="#14532D", lw=0.7, zorder=4))
            ax.plot([cx + 0.34, cx + 0.80], [1.48, 1.80], color=PALETTE["vermilion"], ls=":", lw=1.2, zorder=3)
            ax.add_patch(Circle((cx + 0.34, 1.48), 0.13, fc=PALETTE["teal"], ec=PALETTE["navy"], lw=0.7, zorder=4))
            ax.add_patch(Circle((cx + 0.80, 1.80), 0.13, fc=PALETTE["vermilion"], ec="#7F1D1D", lw=0.7, zorder=4))
            ax.text(cx, 1.06, "Exact + Visual Graph", ha="center", va="center", fontsize=6.3, color=PALETTE["teal"], weight="bold")
        elif i == 2:
            # 5x5 cyclic fold mini-matrix
            cs = 0.34
            gx0 = cx - (5 * cs + 4 * 0.03) / 2
            gy0 = 1.15
            for r_k in range(5):
                for c_k in range(5):
                    rc = PALETTE["navy"] if r_k == c_k else ("#F59E0B" if c_k == (r_k + 1) % 5 else "#CBD5E1")
                    _rbox(ax, gx0 + c_k * (cs + 0.03), gy0 + (4 - r_k) * (cs + 0.03), cs, cs, fc=rc, ec="none", lw=0, r=0.04, zorder=3)
        elif i == 3:
            # Warmup + cosine LR sparkline + encoder bars
            ts = np.linspace(0, 1, 40)
            lrs = np.where(ts <= 0.12, ts / 0.12, 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * (ts - 0.12) / 0.88)))
            ax.plot(cx - 0.98 + ts * 1.96, 1.12 + lrs * 1.02, color=PALETTE["ochre"], lw=1.8, zorder=4)
            ax.fill_between(cx - 0.98 + ts * 1.96, 1.12, 1.12 + lrs * 1.02, color="#FEF3C7", alpha=0.6, zorder=3)
            for bi, bw_col in enumerate([PALETTE["slate"], PALETTE["navy"], PALETTE["teal"], PALETTE["vermilion"]]):
                _rbox(ax, cx - 0.92 + bi * 0.49, 2.55, 0.36, 0.45, fc=bw_col, ec="none", lw=0, r=0.05, zorder=4)
            ax.text(cx, 2.33, "CNN & ViT Backbones", ha="center", va="center", fontsize=6.2, color=PALETTE["muted"])
        else:
            # Multi-axis evaluation mini icons (matrix + curve + Pareto scatter)
            mat_cols = [PALETTE["navy"], "#93C5FD", "#E2E8F0", "#DBEAFE", PALETTE["navy"], "#93C5FD", "#E2E8F0", "#DBEAFE", PALETTE["navy"]]
            for idx_m, mc in enumerate(mat_cols):
                rr, cc = divmod(idx_m, 3)
                ax.add_patch(Rectangle((cx - 0.98 + cc * 0.25, 2.15 + (2 - rr) * 0.25), 0.22, 0.22, fc=mc, ec="white", lw=0.4, zorder=3))
            pxs = np.array([0.0, 0.3, 0.65, 1.0]) * 0.90 + (cx + 0.08)
            pys = np.array([0.1, 0.55, 0.78, 0.92]) * 0.82 + 2.08
            ax.plot(pxs, pys, color=PALETTE["sage"], lw=1.5, ls="--", zorder=3)
            ax.scatter(pxs, pys, s=16, c=PALETTE["sage"], zorder=4)
            ax.plot([cx - 0.92, cx + 0.92], [1.45, 1.45], color=PALETTE["navy"], lw=1.3, zorder=3)
            ax.scatter([cx - 0.65, cx + 0.65], [1.45, 1.45], s=24, c=[PALETTE["navy"], PALETTE["vermilion"]], zorder=4)
            ax.text(cx, 1.12, "CM · Pareto · Zero-Shot", ha="center", va="center", fontsize=6.1, color=PALETTE["muted"])

        if i < len(cards) - 1:
            _arrow(ax, (x + w + 0.04, 2.20), (x + w + gap - 0.04, 2.20), color=PALETTE["navy"], lw=1.45)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(FIGURE_DIR / "fig_methodology.svg", bbox_inches="tight", pad_inches=0.02)
    return _save(fig, "fig_methodology.pdf")


def _fig_audit_arch() -> Path:
    """High-craft Q1 IEEE diagram of 3-stage audit: real duplicate pair -> dual SSCD/DINOv2 embeddings -> group graph & RVM proof."""
    fig, ax = plt.subplots(figsize=(7.4, 3.05))
    ax.set(xlim=(0.04, 14.96), ylim=(0.08, 5.70))
    ax.axis("off")

    _rbox(ax, 0.12, 0.16, 10.08, 5.46, fc="#FFFFFF", ec=PALETTE["border"], lw=0.95, r=0.14, zorder=1)
    ax.text(0.38, 5.34, "(a) Dual-Stream Visual Similarity Audit (TrashNet & RealWaste)", fontsize=8.6, weight="bold", color=PALETTE["navy"])

    _rbox(ax, 0.36, 4.46, 3.22, 0.52, fc="#F8FAFC", ec=PALETTE["slate"], lw=0.85, r=0.08, zorder=2)
    ax.text(1.97, 4.72, "Stage 1 · Exact Hash", ha="center", va="center", fontsize=6.7, weight="bold", color=PALETTE["slate"])
    _arrow(ax, (3.62, 4.72), (4.06, 4.72), color=PALETTE["slate"], lw=1.0)
    _rbox(ax, 4.10, 4.46, 2.68, 0.52, fc="#EFF6FF", ec=PALETTE["navy"], lw=0.80, r=0.08, zorder=2)
    ax.text(5.44, 4.72, "3 Conflicts Adjudicated", ha="center", va="center", fontsize=6.3, weight="bold", color=PALETTE["navy"])
    _arrow(ax, (6.82, 4.72), (7.22, 4.72), color=PALETTE["sage"], lw=1.0)
    _rbox(ax, 7.26, 4.46, 2.74, 0.52, fc="#ECFDF5", ec=PALETTE["sage"], lw=0.80, r=0.08, zorder=2)
    ax.text(8.63, 4.72, "2,527 → 2,524 TN · 0 RW", ha="center", va="center", fontsize=6.2, weight="bold", color=PALETTE["sage"])

    img_i = _crop_square(REPO_ROOT / "trashnet/cardboard/cardboard15.jpg", 130)
    img_j = _crop_square(REPO_ROOT / "trashnet/cardboard/cardboard361.jpg", 130)
    ax.imshow(img_i, extent=(0.40, 1.30, 2.76, 3.66), aspect="auto", zorder=3)
    ax.imshow(img_j, extent=(0.40, 1.30, 1.08, 1.98), aspect="auto", zorder=3)
    ax.add_patch(Rectangle((0.40, 2.76), 0.90, 0.90, fill=False, ec=PALETTE["navy"], lw=0.95, zorder=4))
    ax.add_patch(Rectangle((0.40, 1.08), 0.90, 0.90, fill=False, ec=PALETTE["teal"], lw=0.95, zorder=4))
    ax.text(0.85, 3.78, r"$I_i$ (Near-Dup)", ha="center", va="bottom", fontsize=6.6, weight="bold", color=PALETTE["navy"])
    ax.text(0.85, 0.94, r"$I_j$ (Near-Dup)", ha="center", va="top", fontsize=6.6, weight="bold", color=PALETTE["teal"])

    _arrow(ax, (1.36, 3.21), (1.88, 3.21), color=PALETTE["navy"], lw=1.1)
    _arrow(ax, (1.36, 1.53), (1.88, 1.53), color=PALETTE["teal"], lw=1.1)
    _arrow(ax, (1.36, 3.01), (1.88, 1.73), color=PALETTE["teal"], lw=0.75, ls=":")
    _arrow(ax, (1.36, 1.73), (1.88, 3.01), color=PALETTE["navy"], lw=0.75, ls=":")

    _rbox(ax, 1.92, 2.50, 2.78, 1.44, fc="#EFF6FF", ec=PALETTE["navy"], lw=1.0, r=0.10, zorder=2)
    ax.text(3.31, 3.74, "SSCD · ResNet-50", ha="center", va="center", fontsize=7.1, weight="bold", color=PALETTE["navy"])
    for bi, (bh, col_b) in enumerate([(0.50, "#BFDBFE"), (0.40, "#93C5FD"), (0.30, "#60A5FA"), (0.22, PALETTE["navy"])]):
        bx = 2.06 + bi * 0.24
        by = 3.17 - bh / 2
        _rbox(ax, bx + 0.035, by + 0.035, 0.17, bh, fc="#CBD5E1", ec="none", lw=0, r=0.02, zorder=2)
        _rbox(ax, bx, by, 0.17, bh, fc=col_b, ec=PALETTE["navy"], lw=0.5, r=0.02, zorder=3)
    _rbox(ax, 3.10, 2.99, 0.54, 0.36, fc="white", ec=PALETTE["navy"], lw=0.75, r=0.05, zorder=3)
    ax.text(3.37, 3.17, "GeM", ha="center", va="center", fontsize=6.1, weight="bold", color=PALETTE["navy"])
    vec_cols_a = ["#1B365D", "#3B82F6", "#93C5FD", "#1E40AF", "#60A5FA", "#1B365D", "#2563EB", "#DBEAFE"]
    for vi, vc in enumerate(vec_cols_a):
        ax.add_patch(Rectangle((3.74 + vi * 0.10, 3.02), 0.08, 0.30, fc=vc, ec="none", zorder=3))
    ax.text(4.14, 2.87, "L2 512-D", ha="center", va="center", fontsize=5.7, color=PALETTE["navy"], weight="bold")
    _rbox(ax, 2.61, 2.57, 1.40, 0.24, fc="white", ec="#93C5FD", lw=0.6, r=0.04, zorder=3)
    ax.text(3.31, 2.69, "cos \u2265 0.60", ha="center", va="center", fontsize=6.2, weight="bold", color=PALETTE["ink"])

    _rbox(ax, 1.92, 0.82, 2.78, 1.44, fc="#F0FDFA", ec=PALETTE["teal"], lw=1.0, r=0.10, zorder=2)
    ax.text(3.31, 2.06, "DINOv2-S · ViT-S/14", ha="center", va="center", fontsize=7.1, weight="bold", color=PALETTE["teal"])
    for gx in range(3):
        for gy in range(3):
            ax.add_patch(Rectangle((2.06 + gx * 0.12, 1.33 + gy * 0.12), 0.09, 0.09, fc=PALETTE["teal"], alpha=0.80, zorder=3))
    for bi in range(3):
        ax.add_patch(Rectangle((2.52 + bi * 0.17, 1.33), 0.12, 0.36, fc=PALETTE["teal"], alpha=0.55 + 0.15 * bi, ec=PALETTE["navy"], lw=0.4, zorder=3))
    _rbox(ax, 3.10, 1.33, 0.54, 0.36, fc="white", ec=PALETTE["teal"], lw=0.75, r=0.05, zorder=3)
    ax.text(3.37, 1.51, "CLS", ha="center", va="center", fontsize=6.1, weight="bold", color=PALETTE["teal"])
    vec_cols_b = ["#00798C", "#14B8A6", "#99F6E4", "#0F766E", "#2DD4BF", "#115E59", "#5EEAD4", "#CCFBF1"]
    for vi, vc in enumerate(vec_cols_b):
        ax.add_patch(Rectangle((3.74 + vi * 0.10, 1.36), 0.08, 0.30, fc=vc, ec="none", zorder=3))
    ax.text(4.14, 1.21, "L2 384-D", ha="center", va="center", fontsize=5.7, color=PALETTE["teal"], weight="bold")
    _rbox(ax, 2.61, 0.89, 1.40, 0.24, fc="white", ec="#99F6E4", lw=0.6, r=0.04, zorder=3)
    ax.text(3.31, 1.01, "cos \u2265 0.84", ha="center", va="center", fontsize=6.2, weight="bold", color=PALETTE["ink"])

    _arrow(ax, (4.74, 3.21), (5.20, 2.60), color=PALETTE["navy"], lw=1.1)
    _arrow(ax, (4.74, 1.54), (5.20, 2.16), color=PALETTE["teal"], lw=1.1)
    ax.add_patch(Circle((5.42, 2.38), 0.32, fc=PALETTE["navy"], ec="#0F172A", lw=0.95, zorder=4))
    ax.text(5.42, 2.38, "AND", ha="center", va="center", fontsize=7.0, weight="bold", color="white", zorder=5)

    _arrow(ax, (5.77, 2.38), (6.04, 2.38), color=PALETTE["navy"], lw=1.1)
    ax.add_patch(Circle((6.36, 2.38), 0.29, fc=PALETTE["ochre"], ec="#92400E", lw=0.95, zorder=4))
    ax.text(6.36, 2.38, "OR", ha="center", va="center", fontsize=7.0, weight="bold", color="white", zorder=5)

    _rbox(ax, 4.92, 0.28, 2.18, 0.64, fc="#FEF3C7", ec=PALETTE["ochre"], lw=0.9, r=0.08, zorder=3)
    ax.text(6.01, 0.71, r"Human-Verified ($\mathcal{M}_{\mathrm{keep}}$)", ha="center", va="center", fontsize=5.75, weight="bold", color="#92400E")
    ax.text(6.01, 0.45, "36 dup./unc. of 110", ha="center", va="center", fontsize=5.55, color="#78350F")
    _arrow(ax, (6.36, 0.96), (6.36, 2.05), color=PALETTE["ochre"], lw=1.1)

    _arrow(ax, (6.68, 2.38), (7.18, 2.38), color=PALETTE["sage"], lw=1.35)
    _rbox(ax, 7.22, 0.44, 2.74, 3.74, fc="#F0FDF4", ec=PALETTE["sage"], lw=1.05, r=0.12, zorder=2)
    ax.text(8.59, 3.92, "Connected Groups", ha="center", va="center", fontsize=7.7, weight="bold", color=PALETTE["sage"])
    ax.add_patch(Circle((8.02, 2.98), 0.62, fc="#DCFCE7", ec=PALETTE["sage"], ls="--", lw=0.75, zorder=2))
    c1 = [(7.66, 2.96), (8.24, 3.30), (8.16, 2.54)]
    for u, v in [(0, 1), (1, 2), (0, 2)]:
        ax.plot([c1[u][0], c1[v][0]], [c1[u][1], c1[v][1]], color=PALETTE["sage"], lw=1.5, zorder=3)
    for nx, ny in c1:
        ax.add_patch(Circle((nx, ny), 0.13, fc=PALETTE["sage"], ec="#14532D", lw=0.7, zorder=4))
    ax.add_patch(Circle((9.22, 2.42), 0.52, fc="#CCFBF1", ec=PALETTE["teal"], ls="--", lw=0.75, zorder=2))
    ax.plot([9.00, 9.44], [2.62, 2.22], color=PALETTE["teal"], lw=1.5, zorder=3)
    for nx, ny in [(9.00, 2.62), (9.44, 2.22)]:
        ax.add_patch(Circle((nx, ny), 0.13, fc=PALETTE["teal"], ec=PALETTE["navy"], lw=0.7, zorder=4))
    ax.add_patch(Circle((7.76, 1.62), 0.12, fc=PALETTE["slate"], ec="white", lw=0.5, zorder=4))
    ax.add_patch(Circle((8.54, 1.56), 0.12, fc=PALETTE["slate"], ec="white", lw=0.5, zorder=4))
    ax.text(8.59, 0.88, "118 TN (max 7)\n290 RW (max 28)", ha="center", va="center", fontsize=6.5, weight="bold", color=PALETTE["ink"], linespacing=1.3)

    _rbox(ax, 10.36, 0.16, 4.52, 5.46, fc="#FFFFFF", ec=PALETTE["border"], lw=0.95, r=0.14, zorder=1)
    ax.text(12.62, 5.34, "(b) MMoRWaD Chamber Check", ha="center", fontsize=8.6, weight="bold", color=PALETTE["navy"])
    mm_a = _crop_square(REPO_ROOT / "MMoRWaD/color_img/color_img/1ic_M01H00T1L1C0D0.png", 130)
    mm_b = _crop_square(REPO_ROOT / "MMoRWaD/color_img/color_img/583ic_M21H99T0L0C0D0.png", 130)
    ax.imshow(mm_a, extent=(10.90, 12.14, 3.68, 4.92), aspect="auto", zorder=3)
    ax.imshow(mm_b, extent=(13.10, 14.34, 3.68, 4.92), aspect="auto", zorder=3)
    ax.add_patch(Rectangle((10.90, 3.68), 1.24, 1.24, fill=False, ec=PALETTE["navy"], lw=0.95, zorder=4))
    ax.add_patch(Rectangle((13.10, 3.68), 1.24, 1.24, fill=False, ec=PALETTE["ochre"], lw=0.95, zorder=4))
    ax.text(11.52, 3.52, "Item A (Plastic)", ha="center", va="top", fontsize=6.1, weight="bold", color=PALETTE["navy"])
    ax.text(13.72, 3.52, "Item B (Paper)", ha="center", va="top", fontsize=6.1, weight="bold", color=PALETTE["ochre"])
    ax.text(12.62, 4.30, "\u2260", ha="center", va="center", fontsize=11.0, weight="bold", color=PALETTE["slate"])

    _rbox(ax, 10.58, 1.80, 4.08, 1.28, fc="#FEF2F2", ec="#FCA5A5", lw=0.95, r=0.10, zorder=2)
    ax.text(10.88, 2.74, "\u2717", ha="center", va="center", fontsize=11.0, weight="bold", color=PALETTE["vermilion"])
    ax.text(11.16, 2.74, "pHash / Raw Embeddings", ha="left", va="center", fontsize=7.0, weight="bold", color=PALETTE["vermilion"])
    ax.plot([10.92, 11.56], [2.22, 2.22], color=PALETTE["vermilion"], lw=1.2, ls=":")
    ax.add_patch(Circle((10.92, 2.22), 0.105, fc=PALETTE["navy"], ec="none", zorder=3))
    ax.add_patch(Circle((11.56, 2.22), 0.105, fc=PALETTE["ochre"], ec="none", zorder=3))
    ax.text(11.82, 2.18, "0.92% prec. · Merged by walls", ha="left", va="center", fontsize=5.85, color=PALETTE["ink"])

    _rbox(ax, 10.58, 0.38, 4.08, 1.28, fc="#ECFDF5", ec=PALETTE["sage"], lw=1.05, r=0.10, zorder=2)
    ax.text(10.88, 1.32, "\u2713", ha="center", va="center", fontsize=11.0, weight="bold", color=PALETTE["sage"])
    ax.text(11.16, 1.32, "721 Physical Item IDs", ha="left", va="center", fontsize=7.1, weight="bold", color=PALETTE["sage"])
    _rbox(ax, 10.84, 0.56, 0.56, 0.38, fc="white", ec=PALETTE["navy"], lw=0.8, r=0.05, zorder=3)
    ax.add_patch(Circle((11.12, 0.75), 0.10, fc=PALETTE["navy"], zorder=4))
    _rbox(ax, 11.52, 0.56, 0.56, 0.38, fc="white", ec=PALETTE["ochre"], lw=0.8, r=0.05, zorder=3)
    ax.add_patch(Circle((11.80, 0.75), 0.10, fc=PALETTE["ochre"], zorder=4))
    ax.text(12.24, 0.75, "100% prec. · 0.00% leak", ha="left", va="center", fontsize=6.1, weight="bold", color=PALETTE["ink"])

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(FIGURE_DIR / "fig_audit_arch.svg", bbox_inches="tight", pad_inches=0.02)
    return _save(fig, "fig_audit_arch.pdf")


def _fig_group_cv() -> Path:
    """Real multi-view image capsules proving leakage vs group isolation alongside cyclic 5-fold schedule."""
    fig, ax = plt.subplots(figsize=(7.4, 2.85))
    ax.set(xlim=(0.04, 12.76), ylim=(0.08, 4.44))
    ax.axis("off")

    a_paths = [
        REPO_ROOT / "MMoRWaD/color_img/color_img/1ic_M01H00T1L1C0D0.png",
        REPO_ROOT / "MMoRWaD/color_img/color_img/2ic_M01H00T0L1C0D0.png",
        REPO_ROOT / "MMoRWaD/color_img/color_img/3ic_M01H00T0L0C0D0.png",
    ]
    b_paths = [
        REPO_ROOT / "MMoRWaD/color_img/color_img/583ic_M21H99T0L0C0D0.png",
        REPO_ROOT / "MMoRWaD/color_img/color_img/584ic_M21H99T0L0C1D0.png",
        REPO_ROOT / "MMoRWaD/color_img/color_img/585ic_M21H99T0L0C1D1.png",
    ]
    a_imgs = [_crop_square(p, 110) for p in a_paths]
    b_imgs = [_crop_square(p, 110) for p in b_paths]

    ax.text(0.10, 4.26, "(a) Object-Group Split Isolation", fontsize=8.4, weight="bold", color=PALETTE["navy"])
    _rbox(ax, 0.10, 0.15, 5.45, 3.88, fc="#FFFFFF", ec="#CBD5E1", lw=0.85, r=0.10)

    _rbox(ax, 0.26, 2.12, 5.13, 1.76, fc="#FEF2F2", ec="#FECACA", lw=0.85, r=0.08, zorder=1)
    ax.text(0.42, 3.66, "Image-Level Random Split", fontsize=7.4, weight="bold", color=PALETTE["vermilion"])
    _rbox(ax, 3.74, 3.54, 1.50, 0.26, fc="#FEE2E2", ec=PALETTE["vermilion"], lw=0.6, r=0.06, zorder=2)
    ax.text(4.49, 3.67, "7.4–89.9% Leak", ha="center", va="center", fontsize=6.1, weight="bold", color=PALETTE["vermilion"])

    ax.text(1.58, 3.36, "Train", ha="center", va="center", fontsize=6.7, weight="bold", color="#7F1D1D")
    ax.text(4.24, 3.36, "Test", ha="center", va="center", fontsize=6.7, weight="bold", color=PALETTE["vermilion"])
    ax.plot([3.06, 3.06], [2.22, 3.44], color=PALETTE["vermilion"], ls="--", lw=1.25, zorder=2)

    rand_specs = [
        (0.42, 2.78, a_imgs[0], "A1", PALETTE["navy"]),
        (1.06, 2.78, a_imgs[1], "A2", PALETTE["navy"]),
        (1.94, 2.78, b_imgs[0], "B1", PALETTE["ochre"]),
        (3.32, 2.78, a_imgs[2], "A3", PALETTE["navy"]),
        (3.98, 2.78, b_imgs[1], "B2", PALETTE["ochre"]),
        (4.64, 2.78, b_imgs[2], "B3", PALETTE["ochre"]),
    ]
    for tx, ty, im, tag, col in rand_specs:
        ax.imshow(im, extent=(tx, tx + 0.50, ty, ty + 0.50), aspect="auto", zorder=4)
        ax.add_patch(Rectangle((tx, ty), 0.50, 0.50, fill=False, ec=col, lw=1.05, zorder=5))
        ax.text(tx + 0.25, ty - 0.13, tag, ha="center", va="center", fontsize=5.8, weight="bold", color=col)

    for x0_l, x1_l, rad in [(1.31, 3.57, 0.18), (2.19, 4.23, 0.22)]:
        arc = FancyArrowPatch(
            (x0_l, 2.52), (x1_l, 2.52),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="<->,head_length=3.2,head_width=2.0",
            color=PALETTE["vermilion"], lw=1.15, ls=":", zorder=3,
        )
        ax.add_patch(arc)

    _rbox(ax, 0.26, 0.28, 5.13, 1.70, fc="#ECFDF5", ec="#A7F3D0", lw=0.85, r=0.08, zorder=1)
    ax.text(0.42, 1.78, "Group-Disjoint Split", fontsize=7.4, weight="bold", color=PALETTE["sage"])
    _rbox(ax, 3.96, 1.66, 1.28, 0.26, fc="#D1FAE5", ec=PALETTE["sage"], lw=0.6, r=0.06, zorder=2)
    ax.text(4.60, 1.79, "0.00% Overlap", ha="center", va="center", fontsize=6.1, weight="bold", color=PALETTE["sage"])

    ax.text(1.58, 1.48, "Train Item Capsule", ha="center", va="center", fontsize=6.6, weight="bold", color=PALETTE["sage"])
    ax.text(4.24, 1.48, "Unseen Test Item", ha="center", va="center", fontsize=6.6, weight="bold", color=PALETTE["sage"])
    ax.plot([3.06, 3.06], [0.36, 1.56], color=PALETTE["sage"], lw=1.45, zorder=2)

    _rbox(ax, 0.52, 0.44, 2.12, 0.90, fc="white", ec=PALETTE["navy"], lw=1.0, r=0.08, zorder=3)
    for ti, im in enumerate(a_imgs):
        tx = 0.64 + ti * 0.66
        ax.imshow(im, extent=(tx, tx + 0.56, 0.64, 1.20), aspect="auto", zorder=4)
        ax.add_patch(Rectangle((tx, 0.64), 0.56, 0.56, fill=False, ec=PALETTE["navy"], lw=0.9, zorder=5))
        ax.text(tx + 0.28, 0.52, f"A{ti+1}", ha="center", va="center", fontsize=5.8, weight="bold", color=PALETTE["navy"])

    _rbox(ax, 3.24, 0.44, 2.02, 0.90, fc="white", ec=PALETTE["ochre"], lw=1.0, r=0.08, zorder=3)
    for ti, im in enumerate(b_imgs):
        tx = 3.34 + ti * 0.63
        ax.imshow(im, extent=(tx, tx + 0.54, 0.64, 1.20), aspect="auto", zorder=4)
        ax.add_patch(Rectangle((tx, 0.64), 0.54, 0.54, fill=False, ec=PALETTE["ochre"], lw=0.9, zorder=5))
        ax.text(tx + 0.27, 0.52, f"B{ti+1}", ha="center", va="center", fontsize=5.8, weight="bold", color=PALETTE["ochre"])

    ax.text(5.76, 4.26, "(b) Cyclic 5-Fold Stratified Group CV", fontsize=8.4, weight="bold", color=PALETTE["navy"])
    _rbox(ax, 5.76, 0.15, 6.94, 3.88, fc="#FFFFFF", ec="#CBD5E1", lw=0.85, r=0.10)

    col_x0, col_w = 6.76, 1.02
    for j in range(5):
        ax.text(col_x0 + j * (col_w + 0.06) + col_w / 2, 3.68, f"Fold $F_{j}$", ha="center", va="center", fontsize=7.4, weight="bold", color=PALETTE["ink"])

    roles = [("Train", "#E2E8F0", PALETTE["ink"]), ("Val", "#FEF3C7", "#92400E"), ("Test", PALETTE["navy"], "white")]
    for k in range(5):
        ry = 2.94 - k * 0.54
        ax.text(6.22, ry + 0.20, f"Split {k}", ha="center", va="center", fontsize=7.3, weight="bold", color=PALETTE["ink"])
        for j in range(5):
            role_idx = 2 if j == k else (1 if j == (k + 1) % 5 else 0)
            lbl, fc_c, tc_c = roles[role_idx]
            rx = col_x0 + j * (col_w + 0.06)
            _rbox(ax, rx, ry, col_w, 0.40, fc=fc_c, ec=fc_c, lw=0.5, r=0.06, zorder=3)
            ax.text(rx + col_w / 2, ry + 0.20, lbl, ha="center", va="center", fontsize=7.1, weight="bold" if role_idx == 2 else "normal", color=tc_c, zorder=4)

    ax.plot([12.22, 12.34, 12.34, 12.22], [3.34, 3.34, 0.78, 0.78], color=PALETTE["navy"], lw=1.0)
    ax.text(12.50, 2.06, "100% OOF", ha="center", va="center", rotation=90, fontsize=6.6, weight="bold", color=PALETTE["navy"])
    ax.text(9.20, 0.36, "60% Train / 20% Val / 20% Test  |  Every audited image tested once",
            ha="center", va="center", fontsize=6.8, color=PALETTE["muted"], style="italic")

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(FIGURE_DIR / "fig_group_cv.svg", bbox_inches="tight", pad_inches=0.02)
    return _save(fig, "fig_group_cv.pdf")


def _fig_backbone_arch() -> Path:
    """High-craft Q1 IEEE architectural diagram: ConvNet pyramid + drawn micro-blocks vs Isotropic ViT encoder."""
    fig, ax = plt.subplots(figsize=(7.4, 3.75))
    ax.set(xlim=(0.04, 14.36), ylim=(0.06, 7.02))
    ax.axis("off")

    df_tn = pd.read_csv(SPLITS_DIR / "trashnet" / PRIMARY_REGIME["trashnet"] / "fold_0.csv")
    img_in = _crop_square(REPO_ROOT / df_tn.loc[df_tn.label == "metal", "path"].sort_values().iloc[0], 140)

    _rbox(ax, 0.12, 3.56, 14.16, 3.38, fc="#FFFFFF", ec=PALETTE["border"], lw=0.95, r=0.14, zorder=1)
    ax.text(0.38, 6.66, "(a) Hierarchical ConvNets · MobileNetV4-M (8.4M) & ConvNeXt V2-B (87.7M)", fontsize=8.6, weight="bold", color=PALETTE["navy"])

    ax.imshow(img_in, extent=(0.46, 1.46, 5.26, 6.26), aspect="auto", zorder=3)
    ax.add_patch(Rectangle((0.46, 5.26), 1.00, 1.00, fill=False, ec=PALETTE["ink"], lw=0.9, zorder=4))
    ax.text(0.96, 5.06, r"RGB $S\!\times\!S$", ha="center", va="center", fontsize=6.6, color=PALETTE["ink"])

    _arrow(ax, (1.54, 5.76), (2.06, 5.76), color=PALETTE["slate"], lw=1.15)
    _rbox(ax, 2.12, 5.38, 0.80, 0.76, fc="#F1F5F9", ec=PALETTE["slate"], lw=0.85, r=0.06, zorder=3)
    ax.text(2.52, 5.76, "Conv\nStem", ha="center", va="center", fontsize=6.4, weight="bold", color=PALETTE["ink"])
    _arrow(ax, (2.96, 5.76), (3.44, 5.76), color=PALETTE["slate"], lw=1.1)

    stages = [
        (3.52, 1.04, 0.60, 3, "H/4", "#DBEAFE"),
        (5.28, 0.86, 0.62, 4, "H/8", "#BFDBFE"),
        (7.08, 0.68, 0.64, 5, "H/16", "#93C5FD"),
        (8.92, 0.50, 0.68, 6, "H/32", "#60A5FA"),
    ]
    for si, (sx, bh, bw, depth_l, lbl, fc_s) in enumerate(stages):
        by = 5.76 - bh / 2
        for dl in range(depth_l - 1, 0, -1):
            dx, dy = dl * 0.055, dl * 0.042
            _rbox(ax, sx + dx, by + dy, bw, bh, fc="#E2E8F0", ec=PALETTE["slate"], lw=0.42, r=0.04, zorder=2)
        _rbox(ax, sx, by, bw, bh, fc=fc_s, ec=PALETTE["navy"], lw=0.85, r=0.04, zorder=3)
        ax.text(sx + bw / 2, 5.06, lbl, ha="center", va="center", fontsize=6.6, weight="bold", color=PALETTE["ink"])
        if si < len(stages) - 1:
            _arrow(ax, (sx + bw + depth_l * 0.055 + 0.06, 5.76), (stages[si + 1][0] - 0.06, 5.76), color=PALETTE["slate"], lw=1.05)

    _arrow(ax, (9.96, 5.76), (11.20, 5.76), color=PALETTE["navy"], lw=1.15)
    _rbox(ax, 11.26, 5.38, 0.92, 0.76, fc="#F1F5F9", ec=PALETTE["slate"], lw=0.85, r=0.07, zorder=3)
    ax.text(11.72, 5.76, "GAP", ha="center", va="center", fontsize=7.3, weight="bold", color=PALETTE["ink"])
    _arrow(ax, (12.22, 5.76), (12.66, 5.76), color=PALETTE["navy"], lw=1.15)
    _rbox(ax, 12.72, 5.30, 1.28, 0.92, fc=PALETTE["navy"], ec=PALETTE["navy"], lw=0.0, r=0.09, zorder=3)
    ax.text(13.36, 5.76, "Head\n(K)", ha="center", va="center", fontsize=7.2, weight="bold", color="white")

    _rbox(ax, 0.46, 3.74, 6.20, 1.04, fc="#F8FAFC", ec=PALETTE["slate"], lw=0.8, r=0.08, zorder=2)
    ax.text(0.68, 4.58, "MobileNetV4 UIB Block", ha="left", va="center", fontsize=6.7, weight="bold", color=PALETTE["slate"])
    for bx, bw, blbl, bfc, btc in [(0.86, 0.92, "DW Conv", "white", PALETTE["ink"]),
                                     (2.12, 0.96, "PW Exp", PALETTE["slate"], "white"),
                                     (3.42, 0.92, "DW Conv", "white", PALETTE["ink"]),
                                     (4.68, 0.96, "PW Proj", PALETTE["slate"], "white"),
                                     (5.94, 0.42, "+", "#FEF3C7", "#92400E")]:
        _rbox(ax, bx, 4.02, bw, 0.40, fc=bfc, ec=PALETTE["slate"], lw=0.65, r=0.05, zorder=3)
        ax.text(bx + bw / 2, 4.22, blbl, ha="center", va="center", fontsize=5.8, weight="bold", color=btc, zorder=4)
    for x0_b, x1_b in [(1.78, 2.12), (3.08, 3.42), (4.34, 4.68), (5.64, 5.94)]:
        _arrow(ax, (x0_b, 4.22), (x1_b, 4.22), color=PALETTE["slate"], lw=0.8)
    ax.plot([0.70, 0.70, 6.15, 6.15], [4.22, 3.84, 3.84, 4.00], color=PALETTE["ochre"], lw=0.95, ls="--", zorder=3)

    _rbox(ax, 7.00, 3.74, 7.00, 1.04, fc="#FFFBEB", ec=PALETTE["ochre"], lw=0.85, r=0.08, zorder=2)
    ax.text(7.22, 4.58, "ConvNeXt V2 FCMAE Block", ha="left", va="center", fontsize=6.7, weight="bold", color="#92400E")
    for bx, bw, blbl, bfc, btc in [(7.42, 1.06, "7\u00d77 DW", "white", PALETTE["ink"]),
                                     (8.80, 0.66, "LN", "white", PALETTE["ink"]),
                                     (9.78, 0.96, "4C MLP", PALETTE["ochre"], "white"),
                                     (11.06, 0.86, "GRN", PALETTE["navy"], "white"),
                                     (12.24, 0.86, "1C Proj", "white", PALETTE["ink"]),
                                     (13.38, 0.42, "+", "#FEF3C7", "#92400E")]:
        _rbox(ax, bx, 4.02, bw, 0.40, fc=bfc, ec=PALETTE["ochre"], lw=0.65, r=0.05, zorder=3)
        ax.text(bx + bw / 2, 4.22, blbl, ha="center", va="center", fontsize=5.8, weight="bold", color=btc, zorder=4)
    for x0_b, x1_b in [(8.48, 8.80), (9.46, 9.78), (10.74, 11.06), (11.92, 12.24), (13.10, 13.38)]:
        _arrow(ax, (x0_b, 4.22), (x1_b, 4.22), color=PALETTE["ochre"], lw=0.8)
    ax.plot([7.26, 7.26, 13.59, 13.59], [4.22, 3.84, 3.84, 4.00], color=PALETTE["ochre"], lw=0.95, ls="--", zorder=3)

    _rbox(ax, 0.12, 0.14, 14.16, 3.22, fc="#FFFFFF", ec=PALETTE["border"], lw=0.95, r=0.14, zorder=1)
    ax.text(0.38, 3.06, "(b) Isotropic Patch ViTs · ViT-B/16, DINOv3, SigLIP 2 & EVA-02 (86–94M Active)", fontsize=8.6, weight="bold", color=PALETTE["navy"])

    ax.imshow(img_in, extent=(0.46, 1.46, 1.56, 2.56), aspect="auto", zorder=3)
    for g in range(1, 4):
        gx = 0.46 + g * (1.00 / 4)
        gy = 1.56 + g * (1.00 / 4)
        ax.plot([gx, gx], [1.56, 2.56], color="white", lw=0.85, zorder=4)
        ax.plot([0.46, 1.46], [gy, gy], color="white", lw=0.85, zorder=4)
    ax.add_patch(Rectangle((0.46, 1.56), 1.00, 1.00, fill=False, ec=PALETTE["vermilion"], lw=0.95, zorder=5))
    ax.text(0.96, 1.36, "Patch Grid", ha="center", va="center", fontsize=6.6, color=PALETTE["ink"])

    _arrow(ax, (1.54, 2.06), (2.06, 2.06), color=PALETTE["navy"], lw=1.15)
    _rbox(ax, 2.10, 1.46, 1.88, 1.20, fc="#F0FDFA", ec=PALETTE["teal"], lw=0.9, r=0.08, zorder=2)
    ax.text(3.04, 2.42, "Patch + Pos/RoPE", ha="center", va="center", fontsize=6.5, weight="bold", color=PALETTE["teal"])
    tok_cols = [PALETTE["navy"], PALETTE["teal"], PALETTE["sage"], PALETTE["ochre"], PALETTE["vermilion"]]
    for ti, tc in enumerate(tok_cols):
        _rbox(ax, 2.24 + ti * 0.32, 1.62, 0.26, 0.50, fc=tc, ec="none", lw=0, r=0.04, zorder=3)
    ax.text(2.37, 1.87, "CLS", ha="center", va="center", fontsize=4.8, weight="bold", color="white", zorder=4)

    _arrow(ax, (4.02, 2.06), (4.42, 2.06), color=PALETTE["navy"], lw=1.15)

    _rbox(ax, 4.46, 1.16, 6.46, 1.64, fc="#EFF6FF", ec=PALETTE["navy"], lw=1.0, r=0.10, zorder=2)
    ax.text(7.69, 2.58, "L = 12 Pre-Norm Isotropic Transformer Blocks", ha="center", va="center", fontsize=7.0, weight="bold", color=PALETTE["navy"])
    sub_blocks = [
        (4.74, 0.64, "LN", "white", PALETTE["ink"]),
        (5.56, 1.32, "MHSA", PALETTE["navy"], "white"),
        (7.10, 0.40, "+", "#FEF3C7", "#92400E"),
        (7.76, 0.64, "LN", "white", PALETTE["ink"]),
        (8.58, 1.42, "FFN/SwiGLU", PALETTE["teal"], "white"),
        (10.22, 0.40, "+", "#FEF3C7", "#92400E"),
    ]
    for bx, bw, blbl, bfc, btc in sub_blocks:
        _rbox(ax, bx, 1.56, bw, 0.52, fc=bfc, ec=PALETTE["navy"], lw=0.7, r=0.06, zorder=3)
        ty_off = 0.08 if blbl == "MHSA" else 0.0
        ax.text(bx + bw / 2, 1.82 + ty_off, blbl, ha="center", va="center",
                fontsize=6.1 if len(blbl) > 4 else 6.8, weight="bold", color=btc, zorder=4)
    for hi in range(4):
        ax.add_patch(Rectangle((5.76 + hi * 0.24, 1.63), 0.16, 0.11, fc="#93C5FD", ec="none", zorder=4))
    for x0_s, x1_s in [(5.38, 5.56), (6.88, 7.10), (7.50, 7.76), (8.40, 8.58), (10.00, 10.22)]:
        _arrow(ax, (x0_s, 1.82), (x1_s, 1.82), color=PALETTE["navy"], lw=0.85)
    for xs_r, xe_r in [(4.60, 7.30), (7.62, 10.42)]:
        ax.plot([xs_r, xs_r, xe_r, xe_r], [1.82, 1.30, 1.30, 1.54], color=PALETTE["ochre"], lw=1.0, ls="--", zorder=3)

    _arrow(ax, (10.96, 2.06), (11.24, 2.06), color=PALETTE["navy"], lw=1.15)
    _rbox(ax, 11.28, 1.68, 0.90, 0.76, fc="#F1F5F9", ec=PALETTE["slate"], lw=0.85, r=0.07, zorder=3)
    ax.text(11.73, 2.06, "Pool", ha="center", va="center", fontsize=7.3, weight="bold", color=PALETTE["ink"])
    _arrow(ax, (12.22, 2.06), (12.66, 2.06), color=PALETTE["navy"], lw=1.15)
    _rbox(ax, 12.72, 1.60, 1.28, 0.92, fc=PALETTE["navy"], ec=PALETTE["navy"], lw=0.0, r=0.09, zorder=3)
    ax.text(13.36, 2.06, "Head\n(K)", ha="center", va="center", fontsize=7.2, weight="bold", color="white")

    chips = [
        ("Supervised · ViT-B/16 (224)", PALETTE["teal"], "#F0FDFA"),
        ("Self-Sup. · DINOv3 (256)", PALETTE["sage"], "#ECFDF5"),
        ("VL · SigLIP 2 (256–512)", PALETTE["navy"], "#EFF6FF"),
        ("MIM · EVA-02 (224–448)", PALETTE["vermilion"], "#FEF2F2"),
    ]
    for ci, (lbl, col, bg) in enumerate(chips):
        cx = 0.42 + ci * 3.40
        _rbox(ax, cx, 0.28, 3.24, 0.52, fc=bg, ec=col, lw=0.85, r=0.07, zorder=3)
        _rbox(ax, cx + 0.04, 0.72, 3.16, 0.08, fc=col, ec="none", lw=0, r=0.02, zorder=4)
        ax.text(cx + 1.62, 0.50, lbl, ha="center", va="center", fontsize=6.1, weight="bold", color=col, zorder=4)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(FIGURE_DIR / "fig_backbone_arch.svg", bbox_inches="tight", pad_inches=0.02)
    return _save(fig, "fig_backbone_arch.pdf")


def _fig_class_distribution() -> Path:
    """Post-audit class distribution by image count (following deduplication)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.95), layout="constrained")
    bottlenecks = {"trashnet": {"trash"}, "realwaste": {"Miscellaneous Trash", "Textile Trash"}, "mmorwad": {"glass", "composite"}}
    x_specs = {
        "trashnet": (720, [0, 200, 400, 600], "TrashNet (2,527 \u2192 2,524)"),
        "realwaste": (1120, [0, 300, 600, 900], "RealWaste (4,752)"),
        "mmorwad": (2750, [0, 750, 1500, 2250], "MMoRWaD (3,300)"),
    }
    for ds, ax in zip(DATASET_ORDER, axes):
        manifest = pd.read_csv(SPLITS_DIR / ds / PRIMARY_REGIME[ds] / "fold_0.csv")
        counts = manifest.label.value_counts()
        xmax, xticks, title = x_specs[ds]
        for i, (label, n) in enumerate(counts.items()):
            col = PALETTE["vermilion"] if label in bottlenecks[ds] else PALETTE["teal"]
            ax.barh(i, n, height=0.55, color=col)
            ax.text(n + xmax * 0.02, i, f"{n:,}", va="center", fontsize=7.6,
                    weight="bold" if label in bottlenecks[ds] else "normal",
                    color=PALETTE["vermilion"] if label in bottlenecks[ds] else PALETTE["ink"])
        ax.set(yticks=range(len(counts)), yticklabels=[_cls(x) for x in counts.index],
               xlim=(0, xmax), xticks=xticks, ylim=(8.6, -0.8))
        ax.set_title(title, fontsize=9.8, color=PALETTE["navy"])
        ax.set_xlabel("Audited image count")
        ax.tick_params(axis="y", length=0, labelsize=8)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", alpha=0.5)
    return _save(fig, "fig_class_distribution.pdf")


def _fig_pareto() -> Path:
    """Clean 3-panel Macro-F1 vs RTX 3060 median latency highlighting Pareto-optimal frontiers only."""
    summary = _summary_df()
    profiles = _profile_lookup()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.15), sharex=True)

    ylims = {"trashnet": (84.0, 97.9), "realwaste": (89.0, 97.2), "mmorwad": (64.0, 91.5)}
    yticks = {"trashnet": [85, 89, 93, 97], "realwaste": [90, 92, 94, 96], "mmorwad": [65, 73, 81, 89]}

    # Non-overlapping label offsets strictly for Pareto-optimal points
    pareto_offsets = {
        "trashnet": {
            "vit_b16_full_ft_r224_s42": (6, -15, "left"),
            "siglip2_base_384_full_ft_r384_s42": (-10, 20, "left"),
            "dinov3_base_full_ft_r256_s42": (6, 9, "left"),
        },
        "realwaste": {
            "vit_b16_full_ft_r224_s42": (7, -14, "left"),
            "siglip2_base_384_full_ft_r384_s42": (8, 5, "left"),
        },
        "mmorwad": {
            "vit_b16_full_ft_r224_s42": (7, -12, "left"),
            "siglip2_base_384_full_ft_r384_s42": (8, 12, "left"),
            "siglip2_base_512_full_ft_r512_s42": (-5, 11, "left"),
        },
    }

    for ax, ds in zip(axes, DATASET_ORDER):
        rows = summary[(summary.dataset == ds) & (summary.regime == PRIMARY_REGIME[ds]) & summary.run_name.isin(MODEL_ORDER)]
        pts = []
        for row in rows.itertuples():
            lat = profiles[(row.model_key, int(row.img_size))]["total_end_to_end"]["median_ms"]
            pts.append((lat, float(row.macro_f1_mean), row.run_name))

        best = -np.inf
        frontier = []
        pareto_runs = set()
        for lat, score, rname in sorted(pts, key=lambda t: (t[0], -t[1])):
            if score > best + 1e-9:
                frontier.append((lat, score, rname))
                pareto_runs.add(rname)
                best = score

        for lat, score, rname in pts:
            colour, marker = FAMILY_STYLE[_family_of(rname)]
            if rname not in pareto_runs:
                ax.scatter(lat, score, marker=marker, s=34, c=colour, alpha=0.40, edgecolors="white", linewidth=0.4, zorder=3)

        fx, fy, _ = zip(*frontier)
        ax.plot(fx, fy, color=PALETTE["navy"], linestyle="--", lw=1.35, zorder=4)
        for lat, score, rname in frontier:
            colour, marker = FAMILY_STYLE[_family_of(rname)]
            ax.scatter(lat, score, marker=marker, s=64, c=colour, edgecolors="#0F172A", linewidth=0.95, zorder=5)
            dx, dy, ha = pareto_offsets[ds].get(rname, (5, 5, "left"))
            is_top = (rname == frontier[-1][2])
            ax.annotate(
                RUN_SHORT[rname],
                (lat, score),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.0,
                weight="bold" if is_top else "normal",
                color=PALETTE["navy"] if is_top else PALETTE["ink"],
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86),
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.70, shrinkA=0, shrinkB=4),
                zorder=6,
            )

        ax.set_title(_ds(ds), fontsize=10.2, color=PALETTE["navy"])
        ax.grid(axis="both", alpha=0.5)
        ax.set(xlim=(31.0, 50.5), ylim=ylims[ds], xticks=[32, 36, 40, 44, 48], yticks=yticks[ds])
    axes[0].set_ylabel("Mean macro-F1 (%)")
    handles = [Line2D([], [], marker=m, color=c, lw=0, markersize=6, label=f) for f, (c, m) in FAMILY_STYLE.items()]
    handles.append(Line2D([], [], color=PALETTE["navy"], ls="--", lw=1.35, label="Pareto frontier"))
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=7.2, columnspacing=0.9, handletextpad=0.3)
    fig.text(0.54, 0.145, "Median single-image end-to-end latency on RTX 3060 (ms)", ha="center", fontsize=9.0)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.28, wspace=0.22)
    return _save(fig, "fig_pareto.pdf")


def _fig_latency_breakdown() -> Path:
    """Two-panel RTX 3060 BF16 profile: (a) single-image stage stacks + p95 tail, (b) preloaded batch-32 speed & VRAM."""
    prof = _profile_lookup()
    # Order fastest E2E median at top to slowest at bottom for intuitive scanning
    ordered_runs = sorted(
        MODEL_ORDER,
        key=lambda r: prof[(_fold_json("trashnet", PRIMARY_REGIME["trashnet"], r, 0)["model_key"],
                            int(_fold_json("trashnet", PRIMARY_REGIME["trashnet"], r, 0)["img_size"]))]["total_end_to_end"]["median_ms"],
    )
    recs = []
    for run in ordered_runs:
        fj = _fold_json("trashnet", PRIMARY_REGIME["trashnet"], run, 0)
        recs.append((run, prof[(fj["model_key"], int(fj["img_size"]))]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.85), sharey=True)
    y = np.arange(len(recs))

    prep = np.array([r["preprocess"]["median_ms"] for _, r in recs])
    xfer = np.array([r["h2d_transfer"]["median_ms"] + r["prediction_readback"]["median_ms"] for _, r in recs])
    fwd = np.array([r["forward_inference"]["median_ms"] for _, r in recs])
    med = np.array([r["total_end_to_end"]["median_ms"] for _, r in recs])
    p95 = np.array([r["total_end_to_end"]["p95_ms"] for _, r in recs])

    # Panel (a): Stacked single-image stage breakdown + p95 diamond
    ax1.barh(y, prep, height=0.62, color="#94A3B8", label="Host Prep")
    ax1.barh(y, xfer, left=prep, height=0.62, color=PALETTE["teal"], label="H2D + Read")
    ax1.barh(y, fwd, left=prep + xfer, height=0.62, color=PALETTE["navy"], label="GPU Forward")

    ax1.scatter(p95, y, marker="D", s=26, color=PALETTE["vermilion"], edgecolors="white", lw=0.5, zorder=5, label="E2E p95")
    for idx, (m_val, p95_val) in enumerate(zip(med, p95)):
        # Place E2E median cleanly after the p95 diamond or beside bar
        x_lbl = max(m_val, p95_val) + 1.4
        ax1.text(x_lbl, idx, f"{m_val:.1f} (p95 {p95_val:.1f})", ha="left", va="center", fontsize=6.2, weight="bold", color=PALETTE["ink"])

    ax1.set_title("(a) Single-Image Stages (ms)", fontsize=9.8, color=PALETTE["navy"])
    ax1.set(xlim=(0, 74), xticks=[0, 15, 30, 45, 60], xlabel="Latency (ms)",
            yticks=y, yticklabels=[RUN_SHORT[run] for run, _ in recs])
    ax1.invert_yaxis()
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0, labelsize=7.6)
    ax1.grid(axis="x", alpha=0.45)

    # Panel (b): Preloaded Batch-32 throughput (log x-axis) + peak VRAM tag
    thr = np.array([r["throughput_batch_img_s"] for _, r in recs])
    vram = np.array([r["peak_vram_batch_mb"] / 1024.0 for _, r in recs])  # GiB
    bar_cols = [FAMILY_STYLE[_family_of(run)][0] for run, _ in recs]
    ax2.barh(y, thr, height=0.62, color=bar_cols, alpha=0.88)
    for idx, (tv, vb) in enumerate(zip(thr, vram)):
        ax2.text(tv * 1.08, idx, f"{tv:.0f} ({vb:.1f}G)", ha="left", va="center", fontsize=6.4, weight="bold", color=PALETTE["ink"])
    ax2.set_xscale("log")
    ax2.set_title("(b) Batch-32 Throughput & VRAM", fontsize=9.8, color=PALETTE["navy"])
    ax2.set(xlim=(35, 6800), xticks=[50, 150, 500, 1500], xlabel="GPU throughput (img/s, log)")
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.grid(axis="x", alpha=0.45)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.185, right=0.985, top=0.90, bottom=0.21, wspace=0.10)
    return _save(fig, "fig_latency_breakdown.pdf")


def _fig_split_consistency() -> Path:
    """Paired per-fold Macro-F1 gains/losses relative to ViT-B/16@224 with dataset-specific x-scales."""
    runs = [
        "mobilenetv4_full_ft_r256_s42",
        "convnextv2_base_384_full_ft_r384_s42",
        "dinov3_base_full_ft_r256_s42",
        "siglip2_base_384_full_ft_r384_s42",
        PRIMARY_RUN,
        "siglip2_base_512_full_ft_r512_s42",
    ]
    xspecs = {
        "trashnet": ((-13.5, 8.5), [-12, -8, -4, 0, 4, 8]),
        "realwaste": ((-6.5, 3.0), [-6, -4, -2, 0, 2]),
        "mmorwad": ((-15.0, 22.5), [-10, 0, 10, 20]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 3.30), sharex=False, sharey=True)
    for ax, ds in zip(axes, DATASET_ORDER):
        (xlo, xhi), ticks = xspecs[ds]
        ax.axvspan(xlo, 0, color="#FEF2F2", alpha=0.45, zorder=0)
        ax.axvspan(0, xhi, color="#F0FDF4", alpha=0.40, zorder=0)
        def fold_f1(run):
            return np.array([100 * m["macro_f1"] for m in _fold_metrics(ds, PRIMARY_REGIME[ds], run)])
        baseline = fold_f1("vit_b16_full_ft_r224_s42")
        ax.axvline(0, c=PALETTE["slate"], lw=1.0, ls="--", zorder=1)
        for i, run in enumerate(runs):
            diff = fold_f1(run) - baseline
            col = FAMILY_STYLE[_family_of(run)][0]
            ax.scatter(diff, i + np.linspace(-0.18, 0.18, 5), s=15, c=col, alpha=0.40, zorder=2)
            ax.errorbar(diff.mean(), i, xerr=diff.std(ddof=1), fmt="D", ms=4.5,
                        color=col, mfc=col, mec="white", mew=0.5, capsize=2.8, lw=1.25, zorder=3)
            ax.text(diff.mean(), i - 0.29, f"{diff.mean():+.1f}", ha="center", va="bottom",
                    fontsize=6.1, weight="bold", color=col)
        pad_l = (xhi - xlo) * 0.03
        ax.text(xlo + pad_l, -0.56, "Worse", fontsize=6.2, color=PALETTE["vermilion"], weight="bold", ha="left")
        ax.text(xhi - pad_l, -0.56, "Better", fontsize=6.2, color=PALETTE["sage"], weight="bold", ha="right")
        ax.set_title(_ds(ds), fontsize=10.2, color=PALETTE["navy"])
        ax.set(yticks=range(len(runs)), yticklabels=[RUN_SHORT[r] for r in runs],
               xlim=(xlo, xhi), xticks=ticks, ylim=(len(runs) - 0.45, -0.85))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.45)

    handles = [
        Line2D([], [], ls="", marker="o", ms=4.5, c=PALETTE["navy"], alpha=0.45, label="Single test fold (k=0..4)"),
        Line2D([], [], marker="D", ms=4.8, c=PALETTE["navy"], lw=1.25, label="5-fold paired mean ± SD vs. ViT-B/16@224"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.6)
    fig.text(0.57, 0.125, "Paired fold-by-fold macro-F1 change over ViT-B/16@224 baseline (pp, dataset-specific scales)", ha="center", fontsize=8.5)
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.25, top=0.89, wspace=0.14)
    return _save(fig, "fig_split_consistency.pdf")


def _fig_training_curves(metric_kind: str) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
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

        ax.plot(ep, tr_m, color=PALETTE["navy"], lw=1.7, label="Train (eval mode)")
        ax.fill_between(ep, tr_m - tr_sd, tr_m + tr_sd, color=PALETTE["navy"], alpha=0.16)
        ax.plot(ep, va_m, color=PALETTE["vermilion"], lw=1.7, label="Validation")
        ax.fill_between(ep, va_m - va_sd, va_m + va_sd, color=PALETTE["vermilion"], alpha=0.16)
        ax.axvline(2.0, color=PALETTE["slate"], lw=0.9, ls="--")

        ax.set_xlim(1, 20)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Epoch")
        ax.set_title(_ds(ds), color=PALETTE["navy"])
        ax.grid(alpha=0.4)

    if metric_kind == "acc":
        axes[0].set_ylabel("Accuracy (%)")
        out_name = "fig_accuracy_curves.pdf"
    else:
        axes[0].set_ylabel("Cross-entropy loss")
        out_name = "fig_loss_curves.pdf"

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=9.0)
    plt.subplots_adjust(wspace=0.38, top=0.76, bottom=0.20)
    return _save(fig, out_name)


def _fig_confusions_stacked(run_map: dict[str, str], filename: str, show_model_tag: bool = False) -> Path:
    fig, axes = plt.subplots(
        3, 1, figsize=(6.45, 7.85),
        gridspec_kw={"height_ratios": [6, 9, 5]},
    )
    for ax, ds in zip(axes, DATASET_ORDER):
        run = run_map[ds]
        folds = _fold_metrics(ds, PRIMARY_REGIME[ds], run)
        labels = folds[0]["classes"]
        n_cls = len(labels)
        matrix = np.sum([m["confusion_matrix"] for m in folds], axis=0)
        support = matrix.sum(axis=1)
        pct = 100 * matrix / support[:, None]
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        title = f"{_ds(ds)} — {RUN_SHORT[run]}" if show_model_tag else _ds(ds)
        ax.set_title(title, fontsize=10.2, loc="left", color=PALETTE["navy"], pad=6)
        ax.set_yticks(range(n_cls), [f"{i+1}  {_cls(c)} ({n:,})" for i, (c, n) in enumerate(zip(labels, support))])
        ax.set_xticks(range(n_cls), range(1, n_cls + 1))
        ax.set_xticks(np.arange(-0.5, n_cls, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_cls, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.1)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(length=0, labelsize=8.2)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.7)
        for i, j in np.ndindex(matrix.shape):
            if pct[i, j] >= 0.5:
                ax.text(j, i, f"{pct[i, j]:.1f}", ha="center", va="center", fontsize=8.2,
                        color="white" if pct[i, j] >= 55 else PALETTE["ink"],
                        weight="bold" if i == j else "normal")
    fig.subplots_adjust(left=0.28, right=0.97, top=0.95, bottom=0.04, hspace=0.32)
    return _save(fig, filename)


def _fig_reliability() -> Path:
    """Reliability & selective prediction for the 3 dataset Macro-F1 leaders."""
    data = json.loads((RESULTS_DIR / "summary" / "calibration_and_risk_coverage.json").read_text(encoding="utf-8"))
    fig, (reliability, risk) = plt.subplots(1, 2, figsize=(7.2, 3.15))
    reliability.plot([0, 100], [0, 100], color="#94A3B8", ls="--", lw=1.0)
    styles = [
        ("trashnet", PALETTE["sage"], "D"),
        ("realwaste", PALETTE["navy"], "s"),
        ("mmorwad", PALETTE["vermilion"], "^"),
    ]
    for ds, colour, marker in styles:
        run = LEADER_RUN[ds]
        entry = data[f"{ds}/{PRIMARY_REGIME[ds]}/{run}"]
        bins = [b for b in entry["reliability_bins"] if b["count"]]
        x = [100 * b["avg_conf"] for b in bins]
        y = [100 * b["accuracy"] for b in bins]
        sizes = [14 + 55 * np.sqrt(b["count"] / entry["n_oof"]) for b in bins]
        reliability.plot(x, y, color=colour, lw=1.0)
        reliability.scatter(x, y, color=colour, s=sizes, marker=marker, edgecolors="white", lw=0.4, zorder=3)
        curve = entry["risk_coverage"]
        lbl = f"{_ds(ds)} ({RUN_SHORT[run]}, ECE={entry['ece']:.3f})"
        risk.plot([100 * r["coverage"] for r in curve], [100 * r["risk_error_rate"] for r in curve],
                  marker=marker, ms=3.8, color=colour, lw=1.4, label=lbl)
    reliability.set(xlim=(0, 102), ylim=(0, 104), xlabel="Mean confidence (%)",
                    ylabel="Observed accuracy (%)")
    reliability.set_title("(a) Reliability (10 bins)", fontsize=10.0, color=PALETTE["navy"])
    risk.set(xlabel="Predictions retained (%)", ylabel="Error among retained (%)", ylim=(0, None))
    risk.set_title("(b) Selective Risk\u2013Coverage", fontsize=10.0, color=PALETTE["navy"])
    for ax in (reliability, risk):
        ax.grid(axis="both", alpha=0.45)
    handles, labels = risk.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.6)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.28, wspace=0.34)
    return _save(fig, "fig_reliability.pdf")


def _fig_qualitative(extra_routes: bool = False) -> Path:
    """Traceable qualitative panels: 3x4 main (6 errors + 6 matched controls) or 2x2 Trash->Metal/Paper supp."""
    if extra_routes:
        datasets = ["trashnet", "trashnet"]
        routes = [("trash", "metal"), ("trash", "paper")]
        fig, axes = plt.subplots(2, 2, figsize=(4.95, 4.75))
        for col, (ds, (truth, prediction)) in enumerate(zip(datasets, routes)):
            folder = RESULTS_DIR / ds / PRIMARY_REGIME[ds] / PRIMARY_RUN
            records = pd.concat([pd.read_csv(folder / f"fold_{f}" / "test_predictions.csv").assign(fold=f)
                                 for f in range(5)], ignore_index=True)
            ranked = records.sort_values(["confidence", "sample_idx"], ascending=[False, True])
            error = ranked[(ranked.true_label == truth) & (ranked.pred_label == prediction)].iloc[0]
            control = ranked[(ranked.fold == error.fold) & (ranked.true_label == prediction)
                             & (ranked.pred_label == prediction)].iloc[0]
            for j, rec in enumerate([error, control]):
                ax = axes[j, col]
                ax.imshow(_crop_square(REPO_ROOT / rec.path, 340))
                ax.set_xticks([])
                ax.set_yticks([])
                is_err = (j == 0)
                frame_col = PALETTE["vermilion"] if is_err else PALETTE["sage"]
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(frame_col)
                    sp.set_linewidth(2.1)
                if j == 0:
                    ax.set_title(f"Trash \u2192 {_cls(prediction)}", fontsize=10.0, pad=6, color=PALETTE["navy"])
                badge = "ERROR" if is_err else "CORRECT"
                ax.text(0.5, -0.06, f"[{badge}] True: {_cls(rec.true_label)}",
                        transform=ax.transAxes, ha="center", va="top", fontsize=8.0,
                        weight="bold", color=frame_col)
                ax.text(0.5, -0.20, f"Pred: {_cls(rec.pred_label)} ({100 * rec.confidence:.1f}%)",
                        transform=ax.transAxes, ha="center", va="top", fontsize=7.9, color=PALETTE["ink"])
                ax.text(0.5, -0.34, f"Fold {rec.fold} · ID {rec.sample_idx}",
                        transform=ax.transAxes, ha="center", va="top", fontsize=7.2, color=PALETTE["muted"])
        fig.subplots_adjust(top=0.92, bottom=0.14, hspace=0.58, wspace=0.18)
        return _save(fig, "fig_trash_routes.pdf")

    # Main Figure: 3 rows (TrashNet, RealWaste, MMoRWaD) x 4 cols (2 errors + 2 matched same-fold controls)
    spec_rows = [
        ("trashnet", [("trash", "plastic"), ("trash", "paper")]),
        ("realwaste", [("Miscellaneous Trash", "Plastic"), ("Miscellaneous Trash", "Textile Trash")]),
        ("mmorwad", [("composite", "plastic"), ("composite", "paper_cardboard")]),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(7.45, 6.65))
    for r_i, (ds, pairs) in enumerate(spec_rows):
        folder = RESULTS_DIR / ds / PRIMARY_REGIME[ds] / PRIMARY_RUN
        records = pd.concat([pd.read_csv(folder / f"fold_{f}" / "test_predictions.csv").assign(fold=f)
                             for f in range(5)], ignore_index=True)
        ranked = records.sort_values(["confidence", "sample_idx"], ascending=[False, True])

        errors = [ranked[(ranked.true_label == t) & (ranked.pred_label == p)].iloc[0] for t, p in pairs]
        controls = [
            ranked[(ranked.fold == err.fold) & (ranked.true_label == p) & (ranked.pred_label == p)].iloc[0]
            for err, (_, p) in zip(errors, pairs)
        ]

        row_recs = [(errors[0], True), (errors[1], True), (controls[0], False), (controls[1], False)]
        for c_i, (rec, is_err) in enumerate(row_recs):
            ax = axes[r_i, c_i]
            ax.imshow(_crop_square(REPO_ROOT / rec.path, 300))
            ax.set_xticks([])
            ax.set_yticks([])
            frame_col = PALETTE["vermilion"] if is_err else PALETTE["sage"]
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(frame_col)
                sp.set_linewidth(2.0)
            if r_i == 0:
                col_heads = ["Error: Primary Route", "Error: Secondary Route", "Control: Primary Dest.", "Control: Secondary Dest."]
                ax.set_title(col_heads[c_i], fontsize=8.4, pad=6,
                             color=PALETTE["vermilion"] if c_i < 2 else PALETTE["sage"], weight="bold")
            tag = "ERR" if is_err else "OK"
            if is_err:
                line1 = f"[{tag}] {_cls(rec.true_label)} \u2192 {_cls(rec.pred_label)}"
            else:
                line1 = f"[{tag}] {_cls(rec.true_label)}"
            ax.text(0.5, -0.05, line1, transform=ax.transAxes, ha="center", va="top",
                    fontsize=6.9, weight="bold", color=frame_col)
            ax.text(0.5, -0.18, f"Conf. {100 * rec.confidence:.1f}% · Fold {rec.fold} (ID {rec.sample_idx})",
                    transform=ax.transAxes, ha="center", va="top", fontsize=6.4, color=PALETTE["ink"])
        axes[r_i, 0].set_ylabel(_ds(ds), fontsize=9.8, weight="bold", color=PALETTE["navy"], labelpad=8)

    fig.text(0.30, 0.965, "High-Confidence Errors (EVA-02@448)", ha="center", fontsize=9.3, weight="bold", color=PALETTE["vermilion"])
    fig.text(0.77, 0.965, "Matched Same-Fold Correct Controls", ha="center", fontsize=9.3, weight="bold", color=PALETTE["sage"])
    fig.subplots_adjust(left=0.065, right=0.99, top=0.90, bottom=0.07, wspace=0.14, hspace=0.42)
    return _save(fig, "fig_qualitative.pdf")


def _fig_crossdataset() -> Path:
    """Clean 3-regime annotated heatmap of all 36 bidirectional zero-shot masked macro-F1 scores (%)."""
    df = pd.read_csv(RESULTS_DIR / "cross_dataset" / "summary.csv")
    regimes = [
        ("Close-up \u2194 Close-up", [("realwaste", "trashnet", "RW\u2192TN"), ("trashnet", "realwaste", "TN\u2192RW")], PALETTE["navy"]),
        ("RVM \u2192 Close-up", [("mmorwad", "trashnet", "MM\u2192TN"), ("mmorwad", "realwaste", "MM\u2192RW")], PALETTE["teal"]),
        ("Into RVM (Collapse)", [("trashnet", "mmorwad", "TN\u2192MM"), ("realwaste", "mmorwad", "RW\u2192MM")], PALETTE["vermilion"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 3.25), sharey=True)
    im_ref = None
    for gi, (ax, (r_title, pairs, t_col)) in enumerate(zip(axes, regimes)):
        mat = np.zeros((len(CROSS_MODELS), len(pairs)))
        for i, m in enumerate(CROSS_MODELS):
            sub = df[df.model_key == m].set_index(["source_dataset", "target_dataset"])
            for j, (src, dst, _) in enumerate(pairs):
                mat[i, j] = 100.0 * sub.loc[(src, dst), "masked_macro_f1"]

        im_ref = ax.imshow(mat, cmap="YlGnBu", vmin=5, vmax=90, aspect="auto")
        col_max = mat.max(axis=0)
        for i in range(len(CROSS_MODELS)):
            for j in range(len(pairs)):
                val = mat[i, j]
                is_best = abs(val - col_max[j]) < 1e-6
                txt_col = "white" if val >= 52 else PALETTE["ink"]
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                        fontsize=7.6, weight="bold" if is_best else "normal", color=txt_col)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels([p[2] for p in pairs], fontsize=8.4, weight="bold", color=PALETTE["ink"])
        ax.set_yticks(range(len(CROSS_MODELS)))
        ax.set_yticklabels([RUN_SHORT[MODEL_KEY_TO_RUN[m]] for m in CROSS_MODELS], fontsize=8.0)
        ax.tick_params(length=0)
        ax.set_title(r_title, fontsize=9.4, color=t_col, pad=7)
        for x in np.arange(-0.5, len(pairs), 1):
            ax.axvline(x, color="white", lw=1.4)
        for y_l in np.arange(-0.5, len(CROSS_MODELS), 1):
            ax.axhline(y_l, color="white", lw=1.4)
        if gi == 2:
            for sp in ax.spines.values():
                sp.set_edgecolor(PALETTE["vermilion"])
                sp.set_linewidth(1.3)

    cbar = fig.colorbar(im_ref, ax=axes, orientation="horizontal", fraction=0.055, pad=0.17, aspect=34)
    cbar.set_label("Zero-shot masked macro-F1 (%)", fontsize=8.6)
    cbar.ax.tick_params(labelsize=7.5)
    fig.subplots_adjust(left=0.185, right=0.985, top=0.87, bottom=0.28, wspace=0.12)
    return _save(fig, "fig_crossdataset.pdf")


def _fig_resolution_slopes() -> Path:
    """Clean 3x2 horizontal paired resolution-gain bar chart grouped by dataset."""
    upgrades = [
        ("ConvNeXt V2 (224→384)", PALETTE["ochre"], "convnextv2_base_full_ft_r224_s42", "convnextv2_base_384_full_ft_r384_s42"),
        ("SigLIP 2 (256→384)", PALETTE["teal"], "siglip2_base_full_ft_r256_s42", "siglip2_base_384_full_ft_r384_s42"),
        ("SigLIP 2 (256→512)", PALETTE["navy"], "siglip2_base_full_ft_r256_s42", "siglip2_base_512_full_ft_r512_s42"),
        ("EVA-02 (224→448)", PALETTE["vermilion"], "eva02_base_full_ft_r224_s42", "eva02_base_448_full_ft_r448_s42"),
    ]
    ds_rows = [
        ("trashnet", "TrashNet (Studio)", False),
        ("realwaste", "RealWaste (Landfill)", False),
        ("mmorwad", "MMoRWaD (RVM Chamber)", True),
    ]
    fig, axes = plt.subplots(
        3, 2, figsize=(7.4, 3.95), sharex="col", sharey=True,
        gridspec_kw={"hspace": 0.30, "wspace": 0.14},
    )
    y = np.arange(len(upgrades), dtype=float)

    for r_i, (ds, ds_label, is_rvm) in enumerate(ds_rows):
        reg = PRIMARY_REGIME[ds]
        ax_f1, ax_wr = axes[r_i, 0], axes[r_i, 1]
        for c_i, (ax, xlim) in enumerate([(ax_f1, (-1.2, 11.4)), (ax_wr, (-9.2, 18.4))]):
            if is_rvm:
                ax.set_facecolor("#FFF7ED")
                for spine_name in ("bottom", "left", "top", "right"):
                    if spine_name in ax.spines:
                        ax.spines[spine_name].set_edgecolor("#E2C49A")
                        ax.spines[spine_name].set_visible(True)
            ax.axvline(0.0, color=PALETTE["ink"], lw=0.9, zorder=2)
            ax.set_xlim(*xlim)
            ax.set_ylim(-0.62, len(upgrades) - 0.38)
            ax.grid(axis="x", alpha=0.45, zorder=1)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", labelsize=7.5)
            if r_i < 2:
                ax.tick_params(axis="x", bottom=False)

        ax_f1.text(
            0.0, 1.045, ds_label,
            transform=ax_f1.transAxes, ha="left", va="bottom",
            fontsize=8.3, weight="bold",
            color=PALETTE["vermilion"] if is_rvm else PALETTE["navy"],
        )

        for u_i, (label, col, low_run, high_run) in enumerate(upgrades):
            lm = _fold_metrics(ds, reg, low_run)
            hm = _fold_metrics(ds, reg, high_run)
            df1, _ = _paired_delta([l["macro_f1"] for l in lm], [h["macro_f1"] for h in hm])
            dwr, _ = _paired_delta([l["worst_class_recall"] for l in lm], [h["worst_class_recall"] for h in hm])
            v1, v2 = df1 * 100.0, dwr * 100.0

            ax_f1.barh(u_i, v1, height=0.62, color=col, edgecolor="white", linewidth=0.5, zorder=3)
            ax_wr.barh(u_i, v2, height=0.62, color=col, edgecolor="white", linewidth=0.5, zorder=3)

            ax_f1.text(
                v1 + (0.22 if v1 >= 0 else -0.22), u_i, f"{v1:+.1f}",
                ha="left" if v1 >= 0 else "right", va="center",
                fontsize=6.8, weight="bold", color=col,
            )
            ax_wr.text(
                v2 + (0.30 if v2 >= 0 else -0.30), u_i, f"{v2:+.1f}",
                ha="left" if v2 >= 0 else "right", va="center",
                fontsize=6.8, weight="bold", color=col,
            )

        ax_f1.set_yticks(y)
        ax_f1.set_yticklabels([u[0] for u in upgrades], fontsize=7.3, color=PALETTE["ink"])

    axes[0, 0].invert_yaxis()
    axes[0, 0].set_title("(a) Paired \u0394 Macro-F1 (pp)", fontsize=9.8, color=PALETTE["navy"], pad=16)
    axes[0, 1].set_title("(b) Paired \u0394 Worst-Class Recall (pp)", fontsize=9.8, color=PALETTE["navy"], pad=16)
    fig.supxlabel("Paired gain vs. low native resolution (pp)", fontsize=8.5, color=PALETTE["ink"], y=0.015)
    fig.subplots_adjust(left=0.225, right=0.98, top=0.895, bottom=0.105)
    return _save(fig, "fig_resolution_slopes.pdf")


def build_figures() -> list[Path]:
    apply_pub_style()
    ensure_dirs()
    written: list[Path] = []
    builders = [
        _fig_teaser,
        _build_fig_dataset_rep,
        _fig_methodology,
        _fig_audit_arch,
        _fig_class_distribution,
        _fig_group_cv,
        _fig_backbone_arch,
        _fig_latency_breakdown,
        _fig_pareto,
        _fig_split_consistency,
        lambda: _fig_training_curves("acc"),
        lambda: _fig_training_curves("loss"),
        lambda: _fig_confusions_stacked(LEADER_RUN, "fig_confusions_leaders.pdf", show_model_tag=True),
        lambda: _fig_confusions_stacked({d: PRIMARY_RUN for d in DATASET_ORDER}, "fig_confusions.pdf", show_model_tag=False),
        _fig_reliability,
        _fig_qualitative,
        _fig_crossdataset,
        _fig_resolution_slopes,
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
