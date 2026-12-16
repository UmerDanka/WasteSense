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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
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
    """Protocol-annotated prior literature accuracies on TrashNet & RealWaste (no mixed local timings)."""
    bm = _summary_df()
    rows = [
        (r"\multicolumn{4}{@{}l}{\emph{CNNs and hybrids (external)}} \\"),
        (r"InceptionV3 \cite{alkilinc2025ensemble,single2023realwaste} & Supervised; 5-fold (TN) / 10\% test per class (RW) & 83.00 & 89.19 \\"),
        (r"MobileNetV2 \cite{aral2018trashnet,single2023realwaste} & Supervised; holdout (TN) / 10\% test per class (RW) & 84.00 & 88.15 \\"),
        (r"EfficientNet-B0 \cite{huynh2020sorting,shetty2026model} & Supervised; holdout (TN) / repeated splits (RW) & 90.02 & $91.30\pm1.11$ \\"),
        (r"ResNet50 \cite{meng2020garbage,shetty2026model} & Supervised; holdout (TN) / repeated splits (RW) & 91.40 & $90.04\pm1.22$ \\"),
        (r"ResNet34 \cite{kumsetty2023augmentation} & Supervised with augmentation; holdout & 93.10 & -- \\"),
        (r"InceptionV4 \cite{aral2018trashnet} & Supervised; holdout & 94.00 & -- \\"),
        (r"DenseNet121 \cite{bircanoglu2018recyclenet,single2023realwaste} & Supervised; train/val/test (TN) / 10\% test (RW) & 95.00 & 89.19 \\"),
        (r"DenseNet201 + MobileNetV2 \cite{hossen2024reliable} & Supervised dual-CNN fusion; holdout & 95.00 & -- \\"),
        (r"EfficientNet-B4 \cite{qohhar2026efficientnet} & Supervised; MD5 + pHash duplicate-screened & -- & 93.26 \\"),
        (r"DenseNet201 + Parallel SE \cite{islam2025solutions} & Supervised channel-attention CNN; holdout & 95.06 & 93.17 \\"),
        (r"EfficientNetV2 \cite{huang2021portable,younis2024landfill} & Supervised; holdout & 94.69 & 96.31 \\"),
        (r"MobileNetV4 \cite{echchidmi2026compact} & Multi-student distillation; holdout & 97.09 & -- \\"),
        (r"\midrule"),
        (r"\multicolumn{4}{@{}l}{\emph{Transformers and ensembles (external)}} \\"),
        (r"ConvNeXtLarge \cite{alkilinc2025ensemble} & Supervised; 5-fold evaluation & 92.90 & -- \\"),
        (r"Weighted CNN Ensemble \cite{alkilinc2025ensemble} & Supervised ensemble; 5-fold evaluation & 96.00 & -- \\"),
        (r"ViT-B/16 \cite{huang2021portable} & Supervised; holdout & 96.98 & -- \\"),
        (r"\midrule"),
        (r"\multicolumn{4}{@{}l}{\emph{Frozen vision--language baselines (external)}} \\"),
        (r"EVA-CLIP-8B \cite{funk2025fewshot} & Frozen 8.2B image $k$-NN; five 70/13/17 splits & $97.36\pm1.10$ & $95.25\pm0.39$ \\"),
        (r"EVA-CLIP-18B \cite{funk2025fewshot} & Frozen 18.3B image $k$-NN; five 70/13/17 splits & $97.74\pm0.70$ & $95.80\pm0.16$ \\"),
        (r"\midrule"),
        (r"\multicolumn{4}{@{}l}{\emph{WasteSense references (this study; Table~\ref{tab:benchmark})}} \\"),
    ]
    for run, label in [
        ("dinov3_base_full_ft_r256_s42", r"\textbf{DINOv3-Base (256px)}"),
        ("siglip2_base_384_full_ft_r384_s42", r"\textbf{SigLIP 2-Base (384px)}"),
        ("eva02_base_448_full_ft_r448_s42", r"\textbf{EVA-02 Base (448px)}"),
    ]:
        tn = bm[(bm.dataset == "trashnet") & (bm.regime == PRIMARY_REGIME["trashnet"]) & (bm.run_name == run)].iloc[0]
        rw = bm[(bm.dataset == "realwaste") & (bm.regime == PRIMARY_REGIME["realwaste"]) & (bm.run_name == run)].iloc[0]
        rows.append(
            f"{label} & Supervised full FT; 5-fold group CV (60/20/20) & "
            f"${tn.acc_mean:.2f}\\pm{tn.acc_sd:.2f}$ & ${rw.acc_mean:.2f}\\pm{rw.acc_sd:.2f}$ \\\\"
        )
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\scriptsize",
        r"\caption{Published accuracy (\%) on TrashNet and RealWaste alongside our controlled references. External studies vary in split design and duplicate screening; hardware timings appear separately in Table~\ref{tab:profile}.}\label{tab:literature_context}",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabularx}{\linewidth}{@{}p{4.4cm}Xrr@{}}\toprule",
        r"\textbf{Model and Study} & \textbf{Supervision and Reported Split Protocol} & \textbf{TrashNet} & \textbf{RealWaste} \\\midrule",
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
        r"\caption{Computational profile on an NVIDIA GeForce RTX 3060 Laptop GPU (BF16). Panel~A reports single-image stage medians and total end-to-end latency distribution (20 warm-up and 100 timed iterations on in-memory RGB inputs). Panel~B reports active model parameters (excluding detached SigLIP~2 text towers), preloaded GPU batch-32 throughput, and peak allocated GPU memory.}\label{tab:profile}",
        r"\setlength{\tabcolsep}{3.6pt}\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule",
        r"\multicolumn{9}{@{}l}{\textit{A. Single-image in-memory latency stages and tail distribution (ms)}} \\\midrule",
        r"\textbf{Configuration} & \textbf{Prep} & \textbf{H2D} & \textbf{Forward} & \textbf{Readback} & \textbf{Mean} & \textbf{Median} & \textbf{p95} & \textbf{p99} \\\midrule",
    ]
    for run in MODEL_ORDER:
        rec = _fold_json("trashnet", PRIMARY_REGIME["trashnet"], run, 0)
        r = prof[(rec["model_key"], int(rec["img_size"]))]
        cells = [RUN_SHORT[run]]
        cells.extend(f"{r[stage]['median_ms']:.2f}" for stage in ["preprocess", "h2d_transfer", "forward_inference", "prediction_readback"])
        cells.extend(f"{r['total_end_to_end'][metric]:.1f}" for metric in ["mean_ms", "median_ms", "p95_ms", "p99_ms"])
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule\end{tabular}\par\medskip",
        r"\begin{tabular}{@{}lrrrr@{}}\toprule",
        r"\multicolumn{5}{@{}l}{\textit{B. Active parameter count, batch throughput, and peak allocated VRAM}} \\\midrule",
        r"\textbf{Configuration} & \textbf{Params (M)} & \textbf{Batch 32 (img/s)} & \textbf{Peak B=1 (MiB)} & \textbf{Peak B=32 (MiB)} \\\midrule",
    ]
    for run in MODEL_ORDER:
        rec = _fold_json("trashnet", PRIMARY_REGIME["trashnet"], run, 0)
        r = prof[(rec["model_key"], int(rec["img_size"]))]
        cells = [
            RUN_SHORT[run],
            f"{r['params_m']:.2f}",
            f"{r['throughput_batch_img_s']:.1f}",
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
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Ablation summary separating (a) split-leakage deltas, (b) fixed-Fold~0 training-seed variance versus 5-fold partition SD, and (c) end-to-end input-resolution contrasts across identical test folds. Full 12-pair resolution contrasts appear in Table~\ref{tab:ablations}.}\label{tab:split_probe}",
        r"\setlength{\tabcolsep}{4.5pt}\renewcommand{\arraystretch}{1.13}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrr@{}}\toprule",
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

    lines += [r"\bottomrule\end{tabular}}", r"\end{table}", ""]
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
    """Clean, minimal visual schematic of vision-based automated waste sorting and asymmetric routing risk."""
    fig, ax = plt.subplots(figsize=(7.4, 2.35))
    ax.set(xlim=(0, 14.0), ylim=(0, 4.4))
    ax.axis("off")

    # 1. Mixed Input Stream (conveyor + 4 real dataset item thumbnails)
    ax.text(1.75, 4.10, "Mixed Waste Stream", ha="center", va="center", fontsize=8.8, weight="bold", color=PALETTE["navy"])
    ax.add_patch(Rectangle((0.20, 0.72), 3.10, 0.24, fc="#CBD5E1", ec=PALETTE["slate"], lw=0.8, zorder=2))
    for wx in [0.48, 1.33, 2.18, 3.02]:
        ax.add_patch(Circle((wx, 0.84), 0.075, fc=PALETTE["slate"], ec="none", zorder=3))

    df_tn = pd.read_csv(SPLITS_DIR / "trashnet" / PRIMARY_REGIME["trashnet"] / "fold_0.csv")
    df_rw = pd.read_csv(SPLITS_DIR / "realwaste" / PRIMARY_REGIME["realwaste"] / "fold_0.csv")
    sample_specs = [
        (0.32, 1.05, df_tn, "glass"),
        (1.06, 1.05, df_tn, "metal"),
        (1.80, 1.05, df_tn, "plastic"),
        (2.54, 1.05, df_rw, "Miscellaneous Trash"),
    ]
    for sx, sy, df_src, cls_name in sample_specs:
        p = REPO_ROOT / df_src.loc[df_src.label == cls_name, "path"].sort_values().iloc[0]
        ax.imshow(_crop_square(p, 140), extent=(sx, sx + 0.66, sy, sy + 0.66), aspect="auto", zorder=3)
        ax.add_patch(Rectangle((sx, sy), 0.66, 0.66, fill=False, ec=PALETTE["slate"], lw=0.75, zorder=4))

    # Moving arrow onto scanner zone
    _arrow(ax, (3.42, 1.38), (4.22, 1.38), color=PALETTE["navy"], lw=1.4)

    # 2. Optical RGB Sensor above belt
    _rbox(ax, 4.30, 2.78, 1.30, 0.85, fc="#F1F5F9", ec=PALETTE["teal"], lw=1.0, r=0.10, zorder=3)
    ax.add_patch(Circle((4.95, 3.22), 0.23, fc=PALETTE["teal"], ec=PALETTE["navy"], lw=1.0, zorder=4))
    ax.add_patch(Circle((4.95, 3.22), 0.10, fc="white", ec="none", zorder=5))
    ax.text(4.95, 3.92, "RGB Sensor", ha="center", va="center", fontsize=8.4, weight="bold", color=PALETTE["navy"])
    # FOV cone lines
    ax.add_patch(Polygon([(4.72, 2.78), (5.18, 2.78), (5.55, 1.02), (4.35, 1.02)],
                         closed=True, fc="#CCFBF1", ec=PALETTE["teal"], lw=0.7, ls=":", alpha=0.45, zorder=1))
    _rbox(ax, 4.46, 1.05, 0.98, 0.72, fc="#FFFFFF", ec=PALETTE["teal"], lw=1.1, r=0.06, zorder=3)
    ax.imshow(_crop_square(REPO_ROOT / df_tn.loc[df_tn.label == "plastic", "path"].sort_values().iloc[2], 140),
              extent=(4.52, 5.38, 1.10, 1.72), aspect="auto", zorder=4)

    _arrow(ax, (5.55, 1.85), (6.12, 2.20), color=PALETTE["navy"], lw=1.4)

    # 3. Vision Classifier Block
    _rbox(ax, 6.18, 1.15, 2.94, 2.15, fc=PALETTE["navy"], ec=PALETTE["navy"], lw=1.0, r=0.14, zorder=3)
    ax.text(7.65, 2.95, "Vision Classifier", ha="center", va="center", fontsize=8.8, weight="bold", color="white", zorder=4)
    for bi, (bt, bfc) in enumerate([("Pretrained Backbone", "#E2E8F0"), ("Linear Head", "#E0F2FE"), ("Confidence Gate", "#FEF3C7")]):
        by = 2.28 - bi * 0.48
        _rbox(ax, 6.34, by, 2.62, 0.36, fc=bfc, ec="none", lw=0, r=0.06, zorder=4)
        ax.text(7.65, by + 0.18, bt, ha="center", va="center", fontsize=7.0, weight="bold", color=PALETTE["ink"], zorder=5)

    # 4. Sorted Output Streams (4 Recyclables + 1 Residual/Reject)
    ax.text(11.95, 4.10, "Sorted Output Streams", ha="center", va="center", fontsize=8.8, weight="bold", color=PALETTE["navy"])
    streams = [
        ("Glass", PALETTE["teal"], "#F0FDFA", 3.28),
        ("Metal", PALETTE["slate"], "#F1F5F9", 2.60),
        ("Paper / Card.", PALETTE["sage"], "#ECFDF5", 1.92),
        ("Plastic", PALETTE["navy"], "#EFF6FF", 1.24),
        ("Residual / Reject", PALETTE["vermilion"], "#FEF2F2", 0.44),
    ]
    for lbl, col, bg, sy in streams:
        _arrow(ax, (9.16, 2.20), (10.35, sy + 0.24), color=col, lw=1.15)
        _rbox(ax, 10.42, sy, 2.70, 0.48, fc=bg, ec=col, lw=1.0, r=0.08, zorder=3)
        ax.text(11.77, sy + 0.24, lbl, ha="center", va="center", fontsize=7.8, weight="bold", color=col, zorder=4)

    # Minimal asymmetric error routing indicators between Plastic & Residual
    arr_contam = FancyArrowPatch(
        (13.18, 0.72), (13.18, 1.48),
        connectionstyle="arc3,rad=0.45",
        arrowstyle="-|>,head_length=4.0,head_width=2.4",
        color=PALETTE["vermilion"], lw=1.2, ls="--", zorder=5,
    )
    ax.add_patch(arr_contam)
    ax.text(13.52, 1.10, "Contam.", ha="left", va="center", fontsize=6.6, weight="bold", color=PALETTE["vermilion"])

    arr_loss = FancyArrowPatch(
        (10.36, 1.42), (10.36, 0.68),
        connectionstyle="arc3,rad=0.42",
        arrowstyle="-|>,head_length=4.0,head_width=2.4",
        color=PALETTE["ochre"], lw=1.1, ls=":", zorder=5,
    )
    ax.add_patch(arr_loss)
    ax.text(9.45, 0.92, "Recovery\nloss", ha="center", va="center", fontsize=6.4, weight="bold", color=PALETTE["ochre"])

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(FIGURE_DIR / "fig_teaser.svg", bbox_inches="tight")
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
    fig.savefig(out, dpi=180, bbox_inches="tight", pil_kwargs={"quality": 88, "optimize": True})
    plt.close(fig)
    return out


def _fig_methodology() -> Path:
    """Crisp, uncluttered 5-step horizontal overview of the WasteSense study workflow."""
    fig, ax = plt.subplots(figsize=(7.4, 1.55))
    ax.set(xlim=(0, 15.0), ylim=(0, 3.0))
    ax.axis("off")

    steps = [
        ("01", "Datasets", "3 Domains\n10,579 Raw", PALETTE["slate"]),
        ("02", "Integrity Audit", "Exact & Visual\nGrouping + IDs", PALETTE["teal"]),
        ("03", "Group 5-Fold CV", "60/20/20 Splits\n0% Overlap", PALETTE["navy"]),
        ("04", "Uniform Training", "10 Configs (6 Fam.)\n20-Ep Full FT", PALETTE["ochre"]),
        ("05", "Multi-Axis Eval", "Acc · Error · Transfer\nCost & Scaling", PALETTE["sage"]),
    ]
    w = 2.58
    gap = 0.44
    for i, (num, title, sub, col) in enumerate(steps):
        x = 0.18 + i * (w + gap)
        _rbox(ax, x, 0.25, w, 2.35, fc="#FFFFFF", ec=col, lw=1.1, r=0.14, zorder=2)
        _rbox(ax, x, 2.02, w, 0.58, fc=col, ec=col, lw=0.0, r=0.10, zorder=3)
        ax.text(x + 0.26, 2.31, num, ha="center", va="center", fontsize=7.6, weight="bold", color="#CBD5E1", zorder=4)
        ax.text(x + 0.52, 2.31, title, ha="left", va="center", fontsize=7.1, weight="bold", color="white", zorder=4)
        ax.text(x + w / 2, 1.12, sub, ha="center", va="center", fontsize=7.2, color=PALETTE["ink"], linespacing=1.35, zorder=4)
        if i < len(steps) - 1:
            _arrow(ax, (x + w + 0.04, 1.42), (x + w + gap - 0.04, 1.42), color=PALETTE["navy"], lw=1.35)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    fig.savefig(FIGURE_DIR / "fig_methodology.svg", bbox_inches="tight")
    return _save(fig, "fig_methodology.pdf")


def _fig_audit_arch() -> Path:
    """Purely visual schematic of exact-copy resolution, SSCD + DINOv2 similarity grouping, and MMoRWaD ID validation."""
    fig, ax = plt.subplots(figsize=(7.3, 2.30))
    ax.set(xlim=(0, 14.2), ylim=(0, 4.4))
    ax.axis("off")

    # Left panel: Dual-Embedding Graph Grouping (TrashNet & RealWaste)
    _rbox(ax, 0.12, 0.18, 9.75, 4.00, fc="#FFFFFF", ec=PALETTE["border"], lw=0.9, r=0.14, zorder=1)
    ax.text(0.38, 3.88, "(a) Visual Similarity Grouping (TrashNet & RealWaste)", fontsize=8.8, weight="bold", color=PALETTE["navy"])

    # Two sample pair frames
    df_tn = pd.read_csv(SPLITS_DIR / "trashnet" / PRIMARY_REGIME["trashnet"] / "fold_0.csv")
    img1 = _crop_square(REPO_ROOT / df_tn.loc[df_tn.label == "plastic", "path"].sort_values().iloc[0], 120)
    img2 = _crop_square(REPO_ROOT / df_tn.loc[df_tn.label == "plastic", "path"].sort_values().iloc[1], 120)
    ax.imshow(img1, extent=(0.45, 1.35, 2.25, 3.15), aspect="auto", zorder=3)
    ax.imshow(img2, extent=(0.45, 1.35, 0.85, 1.75), aspect="auto", zorder=3)
    ax.add_patch(Rectangle((0.45, 2.25), 0.90, 0.90, fill=False, ec=PALETTE["navy"], lw=0.8, zorder=4))
    ax.add_patch(Rectangle((0.45, 0.85), 0.90, 0.90, fill=False, ec=PALETTE["navy"], lw=0.8, zorder=4))
    ax.text(0.90, 3.30, r"Image $i$", ha="center", va="bottom", fontsize=7.2, weight="bold", color=PALETTE["ink"])
    ax.text(0.90, 0.68, r"Image $j$", ha="center", va="top", fontsize=7.2, weight="bold", color=PALETTE["ink"])

    # Arrows to frozen dual encoders
    _arrow(ax, (1.42, 2.70), (2.25, 2.78), color=PALETTE["navy"], lw=1.1)
    _arrow(ax, (1.42, 1.30), (2.25, 1.22), color=PALETTE["teal"], lw=1.1)
    _arrow(ax, (1.42, 2.55), (2.25, 1.38), color=PALETTE["teal"], lw=0.8, ls=":")
    _arrow(ax, (1.42, 1.45), (2.25, 2.62), color=PALETTE["navy"], lw=0.8, ls=":")

    # Top encoder: SSCD
    _rbox(ax, 2.30, 2.32, 2.15, 0.95, fc="#EFF6FF", ec=PALETTE["navy"], lw=1.0, r=0.10, zorder=3)
    ax.text(3.38, 2.94, "SSCD Encoder", ha="center", va="center", fontsize=8.0, weight="bold", color=PALETTE["navy"], zorder=4)
    ax.text(3.38, 2.56, "cos \u2265 0.60", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=4)

    # Bottom encoder: DINOv2-Small
    _rbox(ax, 2.30, 0.72, 2.15, 0.95, fc="#F0FDFA", ec=PALETTE["teal"], lw=1.0, r=0.10, zorder=3)
    ax.text(3.38, 1.34, "DINOv2-Small", ha="center", va="center", fontsize=8.0, weight="bold", color=PALETTE["teal"], zorder=4)
    ax.text(3.38, 0.96, "cos \u2265 0.84", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], zorder=4)

    # Conjunction + Manual gate
    _arrow(ax, (4.50, 2.78), (5.35, 2.15), color=PALETTE["navy"], lw=1.1)
    _arrow(ax, (4.50, 1.22), (5.35, 1.85), color=PALETTE["teal"], lw=1.1)
    ax.add_patch(Circle((5.75, 2.00), 0.42, fc="#FFFFFF", ec=PALETTE["navy"], lw=1.1, zorder=4))
    ax.text(5.75, 2.00, "AND", ha="center", va="center", fontsize=8.5, weight="bold", color=PALETTE["navy"], zorder=5)

    # Manual Keep chip
    _rbox(ax, 4.92, 0.42, 1.66, 0.50, fc="#FEF3C7", ec=PALETTE["ochre"], lw=0.85, r=0.08, zorder=3)
    ax.text(5.75, 0.67, "OR M_keep (110 rev.)", ha="center", va="center", fontsize=6.9, weight="bold", color="#92400E", zorder=4)
    _arrow(ax, (5.75, 0.96), (5.75, 1.54), color=PALETTE["ochre"], lw=1.0)

    # Connected Component Graph output
    _arrow(ax, (6.22, 2.00), (7.05, 2.00), color=PALETTE["sage"], lw=1.3)
    _rbox(ax, 7.12, 0.62, 2.52, 2.80, fc="#ECFDF5", ec=PALETTE["sage"], lw=1.0, r=0.12, zorder=3)
    ax.text(8.38, 3.12, "Group Graph", ha="center", va="center", fontsize=8.0, weight="bold", color=PALETTE["sage"], zorder=4)
    # Cluster 1 (linked)
    nodes_c1 = [(7.62, 2.40), (8.22, 2.68), (8.04, 1.86)]
    for u, v in [(0, 1), (1, 2), (0, 2)]:
        ax.plot([nodes_c1[u][0], nodes_c1[v][0]], [nodes_c1[u][1], nodes_c1[v][1]], color=PALETTE["sage"], lw=1.4, zorder=4)
    for nx, ny in nodes_c1:
        ax.add_patch(Circle((nx, ny), 0.14, fc=PALETTE["sage"], ec="#14532D", lw=0.7, zorder=5))
    # Cluster 2 (pair)
    ax.plot([8.88, 9.25], [2.25, 1.68], color=PALETTE["teal"], lw=1.4, zorder=4)
    for nx, ny in [(8.88, 2.25), (9.25, 1.68)]:
        ax.add_patch(Circle((nx, ny), 0.14, fc=PALETTE["teal"], ec=PALETTE["navy"], lw=0.7, zorder=5))
    # Singleton
    ax.add_patch(Circle((7.85, 1.12), 0.13, fc=PALETTE["slate"], ec="none", zorder=5))
    ax.text(8.38, 0.80, "118 TN / 290 RW clusters", ha="center", va="center", fontsize=6.6, color=PALETTE["ink"], zorder=4)

    # Right panel: MMoRWaD chamber ground-truth ID validation
    _rbox(ax, 10.12, 0.18, 3.96, 4.00, fc="#FFFFFF", ec=PALETTE["border"], lw=0.9, r=0.14, zorder=1)
    ax.text(12.10, 3.88, "(b) MMoRWaD Chamber Check", ha="center", fontsize=8.8, weight="bold", color=PALETTE["navy"])
    _rbox(ax, 10.42, 2.48, 3.36, 1.02, fc="#FEF2F2", ec="#FCA5A5", lw=0.85, r=0.08, zorder=3)
    ax.text(12.10, 3.16, "Visual Hash / Raw Emb.", ha="center", va="center", fontsize=7.6, weight="bold", color=PALETTE["vermilion"], zorder=4)
    ax.text(12.10, 2.76, "pHash 0.92% prec.\nStatic wall collapses components", ha="center", va="center", fontsize=6.6, color=PALETTE["ink"], zorder=4)

    _arrow(ax, (12.10, 2.42), (12.10, 1.78), color=PALETTE["sage"], lw=1.2)
    _rbox(ax, 10.42, 0.56, 3.36, 1.15, fc="#ECFDF5", ec=PALETTE["sage"], lw=1.0, r=0.08, zorder=3)
    ax.text(12.10, 1.38, "721 Physical Item IDs", ha="center", va="center", fontsize=8.0, weight="bold", color=PALETTE["sage"], zorder=4)
    ax.text(12.10, 0.90, "100% same-item isolation\n0.00% fold exposure", ha="center", va="center", fontsize=6.8, color=PALETTE["ink"], zorder=4)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    fig.savefig(FIGURE_DIR / "fig_audit_arch.svg", bbox_inches="tight")
    return _save(fig, "fig_audit_arch.pdf")


def _fig_group_cv() -> Path:
    """Dedicated visual figure for object-group isolation and cyclic 5-fold cross-validation."""
    fig, ax = plt.subplots(figsize=(7.4, 2.50))
    ax.set(xlim=(0, 12.2), ylim=(0, 3.9))
    ax.axis("off")

    # (a) Left: Group Isolation Visual
    ax.text(0.10, 3.62, "(a) Group Isolation (0% Cross-Fold Exposure)", fontsize=8.5, weight="bold", color=PALETTE["navy"])
    _rbox(ax, 0.10, 0.15, 4.90, 3.22, fc="#FFFFFF", ec="#CBD5E1", lw=0.85, r=0.10)

    # Random split (leaks)
    _rbox(ax, 0.28, 1.85, 4.54, 1.34, fc="#FEF2F2", ec="#FECACA", lw=0.8, r=0.08)
    ax.text(0.44, 3.05, "Image-level random split (leaks views)", fontsize=7.6, weight="bold", color=PALETTE["vermilion"], va="top")
    ax.plot([2.65, 2.65], [1.96, 2.62], color=PALETTE["vermilion"], ls="--", lw=1.2)
    for nx, lbl in [(1.55, "v1"), (2.15, "v2"), (3.18, "v3")]:
        ax.add_patch(Circle((nx, 2.28), 0.15, fc=PALETTE["vermilion"], ec="#7F1D1D", lw=0.7, zorder=4))
        ax.text(nx, 2.28, lbl, ha="center", va="center", fontsize=6.2, color="white", weight="bold", zorder=5)
    ax.plot([1.70, 2.00], [2.28, 2.28], color=PALETTE["vermilion"], lw=1.2, zorder=3)
    ax.plot([2.30, 3.03], [2.28, 2.28], color=PALETTE["vermilion"], lw=1.2, ls=":", zorder=3)
    ax.text(0.88, 2.28, "Train", fontsize=7.3, color="#7F1D1D", ha="center", va="center")
    ax.text(4.02, 2.28, "Test (Leak)", fontsize=7.3, color=PALETTE["vermilion"], weight="bold", ha="center", va="center")

    # Group split (clean)
    _rbox(ax, 0.28, 0.30, 4.54, 1.36, fc="#ECFDF5", ec="#A7F3D0", lw=0.8, r=0.08)
    ax.text(0.44, 1.52, "Group-disjoint split (item kept intact)", fontsize=7.6, weight="bold", color=PALETTE["sage"], va="top")
    _rbox(ax, 0.68, 0.48, 1.66, 0.48, fc="#D1FAE5", ec=PALETTE["sage"], lw=0.9, r=0.08, zorder=3)
    for nx, lbl in [(0.98, "v1"), (1.51, "v2"), (2.04, "v3")]:
        ax.add_patch(Circle((nx, 0.72), 0.14, fc=PALETTE["sage"], ec="#14532D", lw=0.7, zorder=4))
        ax.text(nx, 0.72, lbl, ha="center", va="center", fontsize=6.2, color="white", weight="bold", zorder=5)
    ax.plot([2.65, 2.65], [0.42, 1.08], color=PALETTE["sage"], lw=1.2)
    ax.text(3.75, 0.72, "Unseen Item → Test", fontsize=7.3, color=PALETTE["sage"], weight="bold", ha="center", va="center")

    # (b) Right: Cyclic 5-Fold Matrix
    ax.text(5.26, 3.62, "(b) Cyclic 5-Fold Stratified Group CV", fontsize=8.5, weight="bold", color=PALETTE["navy"])
    _rbox(ax, 5.26, 0.15, 6.84, 3.22, fc="#FFFFFF", ec="#CBD5E1", lw=0.85, r=0.10)

    col_x0, col_w = 6.38, 1.06
    for j in range(5):
        ax.text(col_x0 + j * (col_w + 0.06) + col_w / 2, 3.08, f"Fold $F_{j}$", ha="center", va="center", fontsize=7.6, weight="bold", color=PALETTE["ink"])

    roles = [("Train", "#E2E8F0", PALETTE["ink"]), ("Val", "#FEF3C7", "#92400E"), ("Test", PALETTE["navy"], "white")]
    for k in range(5):
        ry = 2.44 - k * 0.46
        ax.text(5.80, ry + 0.18, f"Split {k}", ha="center", va="center", fontsize=7.5, weight="bold", color=PALETTE["ink"])
        for j in range(5):
            role_idx = 2 if j == k else (1 if j == (k + 1) % 5 else 0)
            lbl, fc_c, tc_c = roles[role_idx]
            rx = col_x0 + j * (col_w + 0.06)
            _rbox(ax, rx, ry, col_w, 0.36, fc=fc_c, ec=fc_c, lw=0.5, r=0.06, zorder=3)
            ax.text(rx + col_w / 2, ry + 0.18, lbl, ha="center", va="center", fontsize=7.2, weight="bold" if role_idx == 2 else "normal", color=tc_c, zorder=4)
    ax.text(8.70, 0.32, "60% Train / 20% Val / 20% Test  |  Every audited image evaluated once",
            ha="center", va="center", fontsize=7.0, color=PALETTE["muted"], style="italic")

    fig.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    fig.savefig(FIGURE_DIR / "fig_group_cv.svg", bbox_inches="tight")
    return _save(fig, "fig_group_cv.pdf")


def _fig_backbone_arch() -> Path:
    """Purely visual comparison of Convolutional Hierarchy vs. Patch-Based Vision Transformers."""
    fig, ax = plt.subplots(figsize=(7.4, 2.95))
    ax.set(xlim=(0, 14.0), ylim=(0, 5.4))
    ax.axis("off")

    # Track A: Convolutional Hierarchy
    _rbox(ax, 0.12, 3.02, 13.76, 2.20, fc="#FFFFFF", ec=PALETTE["border"], lw=0.9, r=0.14, zorder=1)
    ax.text(0.36, 4.92, "(a) Convolutional Hierarchy (MobileNetV4 · ConvNeXt V2)", fontsize=8.8, weight="bold", color=PALETTE["navy"])

    # Input RGB square
    df_tn = pd.read_csv(SPLITS_DIR / "trashnet" / PRIMARY_REGIME["trashnet"] / "fold_0.csv")
    img_in = _crop_square(REPO_ROOT / df_tn.loc[df_tn.label == "metal", "path"].sort_values().iloc[0], 140)
    ax.imshow(img_in, extent=(0.50, 1.55, 3.45, 4.50), aspect="auto", zorder=3)
    ax.add_patch(Rectangle((0.50, 3.45), 1.05, 1.05, fill=False, ec=PALETTE["ink"], lw=0.9, zorder=4))
    ax.text(1.02, 3.22, r"RGB $S\!\times\!S$", ha="center", va="center", fontsize=6.9, color=PALETTE["ink"])

    _arrow(ax, (1.65, 3.98), (2.40, 3.98), color=PALETTE["slate"], lw=1.1)

    # 4 progressive feature map pyramids
    stages = [
        (2.48, 1.15, 0.72, "S/4", "#DBEAFE", PALETTE["navy"]),
        (3.85, 0.92, 0.72, "S/8", "#BFDBFE", PALETTE["navy"]),
        (5.22, 0.70, 0.72, "S/16", "#93C5FD", PALETTE["navy"]),
        (6.58, 0.50, 0.72, "S/32", "#60A5FA", PALETTE["navy"]),
    ]
    for si, (sx, bh, bw, lbl, fc_s, ec_s) in enumerate(stages):
        by = 3.98 - bh / 2
        # depth shadow box
        _rbox(ax, sx + 0.08, by + 0.08, bw, bh, fc="#E2E8F0", ec=PALETTE["slate"], lw=0.5, r=0.05, zorder=2)
        _rbox(ax, sx, by, bw, bh, fc=fc_s, ec=ec_s, lw=0.85, r=0.05, zorder=3)
        ax.text(sx + bw / 2, 3.22, lbl, ha="center", va="center", fontsize=6.8, weight="bold", color=PALETTE["ink"])
        if si < len(stages) - 1:
            _arrow(ax, (sx + bw + 0.10, 3.98), (stages[si + 1][0] - 0.06, 3.98), color=PALETTE["slate"], lw=1.0)

    # Micro-motif callout
    _rbox(ax, 7.72, 3.44, 2.25, 1.08, fc="#FFFBEB", ec=PALETTE["ochre"], lw=0.9, r=0.08, zorder=3)
    ax.text(8.84, 4.18, "Depthwise Conv", ha="center", va="center", fontsize=7.3, weight="bold", color="#92400E", zorder=4)
    ax.text(8.84, 3.74, "UIB / FCMAE + GRN", ha="center", va="center", fontsize=6.8, color=PALETTE["ink"], zorder=4)

    _arrow(ax, (7.38, 3.98), (7.68, 3.98), color=PALETTE["ochre"], lw=1.0)
    _arrow(ax, (10.02, 3.98), (10.65, 3.98), color=PALETTE["navy"], lw=1.1)

    _rbox(ax, 10.70, 3.58, 0.92, 0.80, fc="#F1F5F9", ec=PALETTE["slate"], lw=0.9, r=0.08, zorder=3)
    ax.text(11.16, 3.98, "GAP", ha="center", va="center", fontsize=7.6, weight="bold", color=PALETTE["ink"], zorder=4)
    _arrow(ax, (11.66, 3.98), (12.15, 3.98), color=PALETTE["navy"], lw=1.1)
    _rbox(ax, 12.20, 3.50, 1.38, 0.96, fc=PALETTE["navy"], ec=PALETTE["navy"], lw=0.0, r=0.09, zorder=3)
    ax.text(12.89, 3.98, "Linear\nHead (K)", ha="center", va="center", fontsize=7.3, weight="bold", color="white", zorder=4)

    # Track B: Vision Transformer Architecture + 4 Paradigms
    _rbox(ax, 0.12, 0.14, 13.76, 2.68, fc="#FFFFFF", ec=PALETTE["border"], lw=0.9, r=0.14, zorder=1)
    ax.text(0.36, 2.52, "(b) Patch-Based Vision Transformers (ViT-B/16 · DINOv3 · SigLIP 2 · EVA-02)", fontsize=8.8, weight="bold", color=PALETTE["navy"])

    # Patchified image grid
    ax.imshow(img_in, extent=(0.50, 1.55, 1.15, 2.20), aspect="auto", zorder=3)
    for g in range(1, 4):
        gx = 0.50 + g * (1.05 / 4)
        gy = 1.15 + g * (1.05 / 4)
        ax.plot([gx, gx], [1.15, 2.20], color="white", lw=0.9, zorder=4)
        ax.plot([0.50, 1.55], [gy, gy], color="white", lw=0.9, zorder=4)
    ax.add_patch(Rectangle((0.50, 1.15), 1.05, 1.05, fill=False, ec=PALETTE["vermilion"], lw=0.95, zorder=5))
    ax.text(1.02, 0.92, "Patch Grid", ha="center", va="center", fontsize=6.9, color=PALETTE["ink"])

    _arrow(ax, (1.65, 1.68), (2.35, 1.68), color=PALETTE["navy"], lw=1.1)

    # Token sequence squares
    _rbox(ax, 2.34, 1.22, 1.80, 0.92, fc="#F0FDFA", ec=PALETTE["teal"], lw=0.95, r=0.08, zorder=3)
    ax.text(3.24, 1.86, "Patch Embed", ha="center", va="center", fontsize=7.3, weight="bold", color=PALETTE["teal"], zorder=4)
    tok_colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["sage"], PALETTE["ochre"], PALETTE["vermilion"]]
    for ti, tc in enumerate(tok_colors):
        _rbox(ax, 2.48 + ti * 0.30, 1.34, 0.24, 0.28, fc=tc, ec="none", lw=0, r=0.03, zorder=4)

    _arrow(ax, (4.18, 1.68), (4.72, 1.68), color=PALETTE["navy"], lw=1.1)

    # Pos / RoPE + 12x Transformer Encoder
    _rbox(ax, 4.78, 1.16, 5.24, 1.06, fc="#EFF6FF", ec=PALETTE["navy"], lw=1.0, r=0.10, zorder=3)
    ax.text(7.40, 1.92, "12 Transformer Blocks (MHSA + FFN / SwiGLU)", ha="center", va="center", fontsize=7.2, weight="bold", color=PALETTE["navy"], zorder=4)
    ax.text(7.40, 1.44, "Abs. Pos. / 2D RoPE   ->   MHSA   ->   LayerNorm + Residual", ha="center", va="center", fontsize=6.7, color=PALETTE["ink"], zorder=4)

    _arrow(ax, (10.06, 1.68), (10.65, 1.68), color=PALETTE["navy"], lw=1.1)
    _rbox(ax, 10.70, 1.28, 0.92, 0.80, fc="#F1F5F9", ec=PALETTE["slate"], lw=0.9, r=0.08, zorder=3)
    ax.text(11.16, 1.68, "Pool", ha="center", va="center", fontsize=7.6, weight="bold", color=PALETTE["ink"], zorder=4)
    _arrow(ax, (11.66, 1.68), (12.15, 1.68), color=PALETTE["navy"], lw=1.1)
    _rbox(ax, 12.20, 1.20, 1.38, 0.96, fc=PALETTE["navy"], ec=PALETTE["navy"], lw=0.0, r=0.09, zorder=3)
    ax.text(12.89, 1.68, "Linear\nHead (K)", ha="center", va="center", fontsize=7.3, weight="bold", color="white", zorder=4)

    # 4 ViT pretraining paradigm chips along bottom of Track B
    chips = [
        ("Supervised (ViT-B/16)", PALETTE["teal"], "#F0FDFA"),
        ("Self-Supervised (DINOv3)", PALETTE["sage"], "#ECFDF5"),
        ("Vision-Language (SigLIP 2)", PALETTE["navy"], "#EFF6FF"),
        ("MIM-Distilled (EVA-02)", PALETTE["vermilion"], "#FEF2F2"),
    ]
    for ci, (lbl, col, bg) in enumerate(chips):
        cx = 0.50 + ci * 3.30
        _rbox(ax, cx, 0.30, 3.05, 0.44, fc=bg, ec=col, lw=0.85, r=0.07, zorder=3)
        ax.text(cx + 1.525, 0.52, lbl, ha="center", va="center", fontsize=6.9, weight="bold", color=col, zorder=4)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    fig.savefig(FIGURE_DIR / "fig_backbone_arch.svg", bbox_inches="tight")
    return _save(fig, "fig_backbone_arch.pdf")


def _fig_class_distribution() -> Path:
    """Post-audit class distribution by image count (following deduplication)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.95), layout="constrained")
    bottlenecks = {"trashnet": {"trash"}, "realwaste": {"Miscellaneous Trash", "Textile Trash"}, "mmorwad": {"glass", "composite"}}
    x_specs = {
        "trashnet": (720, [0, 200, 400, 600], "TrashNet (2,527 -> 2,524)"),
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

    ylims = {"trashnet": (84.0, 97.6), "realwaste": (89.0, 97.2), "mmorwad": (64.0, 91.5)}
    yticks = {"trashnet": [85, 89, 93, 97], "realwaste": [90, 92, 94, 96], "mmorwad": [65, 73, 81, 89]}

    # Manually spaced non-overlapping offsets strictly for Pareto-optimal points
    pareto_offsets = {
        "trashnet": {
            "vit_b16_full_ft_r224_s42": (4, -20, "left"),
            "siglip2_base_384_full_ft_r384_s42": (-3, 20, "left"),
            "siglip2_base_512_full_ft_r512_s42": (6, -15, "left"),
            "dinov3_base_full_ft_r256_s42": (8, 3, "left"),
        },
        "realwaste": {
            "vit_b16_full_ft_r224_s42": (4, -13, "left"),
            "siglip2_base_384_full_ft_r384_s42": (6, 7, "left"),
        },
        "mmorwad": {
            "vit_b16_full_ft_r224_s42": (5, -11, "left"),
            "siglip2_base_384_full_ft_r384_s42": (8, -6, "left"),
            "siglip2_base_512_full_ft_r512_s42": (6, 6, "left"),
        },
    }

    for ax, ds in zip(axes, DATASET_ORDER):
        rows = summary[(summary.dataset == ds) & (summary.regime == PRIMARY_REGIME[ds]) & summary.run_name.isin(MODEL_ORDER)]
        pts = []
        for row in rows.itertuples():
            lat = profiles[(row.model_key, int(row.img_size))]["total_end_to_end"]["median_ms"]
            pts.append((lat, float(row.macro_f1_mean), row.run_name))

        # Identify non-dominated Pareto points cleanly
        best = -np.inf
        frontier = []
        pareto_runs = set()
        for lat, score, rname in sorted(pts, key=lambda t: (t[0], -t[1])):
            if score > best + 1e-9:
                frontier.append((lat, score, rname))
                pareto_runs.add(rname)
                best = score

        # Plot dominated points quietly without text clutter
        for lat, score, rname in pts:
            colour, marker = FAMILY_STYLE[_family_of(rname)]
            if rname not in pareto_runs:
                ax.scatter(lat, score, marker=marker, s=34, c=colour, alpha=0.42, edgecolors="white", linewidth=0.4, zorder=3)

        # Draw frontier staircase/polyline and emphasized Pareto points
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
                fontsize=7.2,
                weight="bold" if is_top else "normal",
                color=PALETTE["navy"] if is_top else PALETTE["ink"],
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65, shrinkA=0, shrinkB=4),
                zorder=6,
            )

        ax.set_title(_ds(ds), fontsize=10.2, color=PALETTE["navy"])
        ax.grid(axis="both", alpha=0.5)
        ax.set(xlim=(65, 105), ylim=ylims[ds], xticks=[70, 80, 90, 100], yticks=yticks[ds])
    axes[0].set_ylabel("Mean macro-F1 (%)")
    handles = [Line2D([], [], marker=m, color=c, lw=0, markersize=6, label=f) for f, (c, m) in FAMILY_STYLE.items()]
    handles.append(Line2D([], [], color=PALETTE["navy"], ls="--", lw=1.35, label="Pareto frontier"))
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=7.2, columnspacing=0.9, handletextpad=0.3)
    fig.text(0.54, 0.145, "Median single-image end-to-end latency on RTX 3060 (ms)", ha="center", fontsize=9.0)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.28, wspace=0.22)
    return _save(fig, "fig_pareto.pdf")


def _fig_split_consistency() -> Path:
    """Paired per-fold Macro-F1 differences vs ViT-B/16 baseline across 6 key configs (all 3 dataset winners)."""
    runs = [
        "mobilenetv4_full_ft_r256_s42",
        "convnextv2_base_384_full_ft_r384_s42",
        "dinov3_base_full_ft_r256_s42",
        "siglip2_base_384_full_ft_r384_s42",
        PRIMARY_RUN,
        "siglip2_base_512_full_ft_r512_s42",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 3.15), sharex=True, sharey=True)
    for ax, ds in zip(axes, DATASET_ORDER):
        def fold_f1(run):
            return np.array([100 * m["macro_f1"] for m in _fold_metrics(ds, PRIMARY_REGIME[ds], run)])
        baseline = fold_f1("vit_b16_full_ft_r224_s42")
        ax.axvline(0, c=PALETTE["slate"], lw=0.9, ls="--")
        for i, run in enumerate(runs):
            diff = fold_f1(run) - baseline
            col = FAMILY_STYLE[_family_of(run)][0]
            ax.scatter(diff, i + np.linspace(-0.18, 0.18, 5), s=15, c=col, alpha=0.38, zorder=2)
            ax.errorbar(diff.mean(), i, xerr=diff.std(ddof=1), fmt="D", ms=4.5,
                        color=col, mfc=col, mec="white", mew=0.5, capsize=3, lw=1.25, zorder=3)
        ax.set_title(_ds(ds), fontsize=10.2, color=PALETTE["navy"])
        ax.set(yticks=range(len(runs)), yticklabels=[RUN_SHORT[r] for r in runs], xlim=(-16, 22))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.5)
    axes[0].invert_yaxis()
    fig.supxlabel("Paired macro-F1 difference relative to ViT-B/16@224 baseline (pp)", fontsize=9.0)
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.20, top=0.89, wspace=0.14)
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
    risk.set_title("(b) Selective Risk--Coverage", fontsize=10.0, color=PALETTE["navy"])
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
                    ax.set_title(f"Trash -> {_cls(prediction)}", fontsize=10.0, pad=6, color=PALETTE["navy"])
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
                line1 = f"[{tag}] {_cls(rec.true_label)} -> {_cls(rec.pred_label)}"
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
    df = pd.read_csv(RESULTS_DIR / "cross_dataset" / "summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 3.20), sharex=True, sharey=True)
    for ax, (a, b) in zip(axes, [("realwaste", "trashnet"), ("mmorwad", "trashnet"), ("mmorwad", "realwaste")]):
        ax.axvspan(0, 50, color="#FEF2F2", alpha=0.45, zorder=0)
        for i, m in enumerate(CROSS_MODELS):
            sub = df[df.model_key == m].set_index(["source_dataset", "target_dataset"])
            out = 100 * sub.loc[(a, b), "masked_macro_f1"]
            back = 100 * sub.loc[(b, a), "masked_macro_f1"]
            ax.plot([out, back], [i, i], c="#CBD5E1", lw=2.3, zorder=1)
            ax.scatter(out, i, color=PALETTE["navy"], s=40, zorder=3)
            ax.scatter(back, i, edgecolor=PALETTE["vermilion"], facecolor="white", lw=1.5, s=40, zorder=3)
            if i == 0 or m in ("siglip2_base_384", "dinov3_base"):
                lo_v, hi_v = min(out, back), max(out, back)
                if hi_v - lo_v >= 14:
                    ax.text(max(3, lo_v - 4), i - 0.04, f"{lo_v:.0f}", ha="right", va="center", fontsize=6.4, color=PALETTE["muted"])
                    ax.text(min(97, hi_v + 4), i - 0.04, f"{hi_v:.0f}", ha="left", va="center", fontsize=6.4, weight="bold", color=PALETTE["ink"])
        ax.set_title(f"{_ds(a)} \u2192 {_ds(b)}", fontsize=9.8, color=PALETTE["navy"])
        ax.set(xlim=(-4, 104), xticks=[0, 25, 50, 75, 100], yticks=range(len(CROSS_MODELS)),
               yticklabels=[RUN_SHORT[MODEL_KEY_TO_RUN[m]] for m in CROSS_MODELS])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", alpha=0.5)
    axes[0].invert_yaxis()
    fig.text(0.59, 0.16, "Zero-shot masked macro-F1 (%)", ha="center", fontsize=9.0)
    handles = [
        Line2D([], [], ls="", marker="o", mfc=PALETTE["navy"], mec=PALETTE["navy"], label="Forward (panel title)"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=PALETTE["vermilion"], mew=1.5, label="Reverse (into shaded <50% RVM gap)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.2)
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.31, top=0.88, wspace=0.14)
    return _save(fig, "fig_crossdataset.pdf")


def _fig_resolution_slopes() -> Path:
    """Expanded 2x3 input-resolution sensitivity plot: Row 1 Macro-F1, Row 2 Worst-Class Recall."""
    bm = _summary_df()
    series = [
        ("EVA-02", PALETTE["vermilion"], "o", -4.0, [
            (224, "eva02_base_full_ft_r224_s42"),
            (448, "eva02_base_448_full_ft_r448_s42"),
        ]),
        ("SigLIP 2", PALETTE["navy"], "s", 4.0, [
            (256, "siglip2_base_full_ft_r256_s42"),
            (384, "siglip2_base_384_full_ft_r384_s42"),
            (512, "siglip2_base_512_full_ft_r512_s42"),
        ]),
        ("ConvNeXt V2", PALETTE["ochre"], "^", 0.0, [
            (224, "convnextv2_base_full_ft_r224_s42"),
            (384, "convnextv2_base_384_full_ft_r384_s42"),
        ]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.35, 4.95), sharex=True)
    ylims_f1 = {"trashnet": (91.5, 96.6), "realwaste": (92.5, 96.8), "mmorwad": (74.5, 95.5)}
    ylims_wr = {"trashnet": (71.0, 96.0), "realwaste": (79.0, 95.0), "mmorwad": (42.0, 86.0)}

    for col_i, ds in enumerate(DATASET_ORDER):
        reg = PRIMARY_REGIME[ds]
        ax_f1 = axes[0, col_i]
        ax_wr = axes[1, col_i]
        for label, col, marker, jitter, pts in series:
            xs, y_f1, e_f1, y_wr, e_wr = [], [], [], [], []
            for px, rname in pts:
                r = bm[(bm.dataset == ds) & (bm.regime == reg) & (bm.run_name == rname)].iloc[0]
                xs.append(px + jitter)
                y_f1.append(float(r.macro_f1_mean))
                e_f1.append(float(r.macro_f1_sd))
                y_wr.append(float(r.worst_rec_mean))
                e_wr.append(float(r.worst_rec_sd))
            ax_f1.errorbar(xs, y_f1, yerr=e_f1, fmt=f"-{marker}", color=col, mfc=col, mec="white", mew=0.5,
                           ms=4.8, lw=1.55, capsize=2.8, label=label, zorder=3)
            ax_wr.errorbar(xs, y_wr, yerr=e_wr, fmt=f"-{marker}", color=col, mfc=col, mec="white", mew=0.5,
                           ms=4.8, lw=1.55, capsize=2.8, label=label, zorder=3)

        if ds == "mmorwad":
            ax_f1.text(448, 81.8, "+9.0 pp", fontsize=7.0, weight="bold", color=PALETTE["vermilion"], ha="center")
            ax_f1.text(514, 93.0, "+8.4 pp", fontsize=7.0, weight="bold", color=PALETTE["navy"], ha="right")
            ax_wr.text(448, 56.5, "+14.3 pp", fontsize=7.0, weight="bold", color=PALETTE["vermilion"], ha="center")
            ax_wr.text(514, 79.8, "+10.6 pp", fontsize=7.0, weight="bold", color=PALETTE["navy"], ha="right")
        elif ds == "trashnet":
            ax_wr.text(448, 93.0, "+5.2 pp", fontsize=6.8, weight="bold", color=PALETTE["vermilion"], ha="center")

        ax_f1.set_title(_ds(ds), fontsize=10.2, color=PALETTE["navy"])
        ax_f1.set(xlim=(200, 535), xticks=[224, 384, 448, 512], ylim=ylims_f1[ds])
        ax_wr.set(xlim=(200, 535), xticks=[224, 384, 448, 512], ylim=ylims_wr[ds], xlabel="Input size (px)")
        ax_wr.tick_params(axis="x", labelsize=7.5)
        ax_f1.grid(alpha=0.45)
        ax_wr.grid(alpha=0.45)

    axes[0, 0].set_ylabel("Macro-F1 (%)")
    axes[1, 0].set_ylabel("Worst-class recall (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.015), fontsize=8.8)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.11, wspace=0.23, hspace=0.22)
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
        _fig_pareto,
        _fig_split_consistency,
        lambda: _fig_training_curves("acc"),
        lambda: _fig_training_curves("loss"),
        lambda: _fig_confusions_stacked(LEADER_RUN, "fig_confusions_leaders.pdf", show_model_tag=True),
        lambda: _fig_confusions_stacked({d: PRIMARY_RUN for d in DATASET_ORDER}, "fig_confusions.pdf", show_model_tag=False),
        _fig_reliability,
        _fig_qualitative,
        lambda: _fig_qualitative(extra_routes=True),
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
