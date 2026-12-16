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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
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
        (r"\multicolumn{4}{@{}l}{\emph{Convolutional and hybrid networks (external studies)}} \\"),
        (r"InceptionV3 \cite{alkilinc2025ensemble,single2023realwaste} & Supervised; 5-fold (TN) / 10\% test per class (RW) & 83.00 & 89.19 \\"),
        (r"MobileNetV2 \cite{aral2018trashnet,single2023realwaste} & Supervised; holdout (TN) / 10\% test per class (RW) & 84.00 & 88.15 \\"),
        (r"EfficientNet-B0 \cite{huynh2020sorting,shetty2026model} & Supervised; holdout (TN) / repeated splits (RW) & 90.02 & $91.30\pm1.11$ \\"),
        (r"ResNet50 \cite{meng2020garbage,shetty2026model} & Supervised; holdout (TN) / repeated splits (RW) & 91.40 & $90.04\pm1.22$ \\"),
        (r"ResNet34 \cite{kumsetty2023augmentation} & Supervised with augmentation; holdout split & 93.10 & -- \\"),
        (r"InceptionV4 \cite{aral2018trashnet} & Supervised; holdout split & 94.00 & -- \\"),
        (r"DenseNet121 \cite{bircanoglu2018recyclenet,single2023realwaste} & Supervised; train/val/test (TN) / 10\% test (RW) & 95.00 & 89.19 \\"),
        (r"DenseNet201 + MobileNetV2 \cite{hossen2024reliable} & Supervised dual-CNN fusion; holdout split & 95.00 & -- \\"),
        (r"EfficientNet-B4 \cite{qohhar2026efficientnet} & Supervised; MD5 + pHash duplicate-screened split & -- & 93.26 \\"),
        (r"DenseNet201 + Parallel SE \cite{islam2025solutions} & Supervised channel-attention CNN; holdout split & 95.06 & 93.17 \\"),
        (r"EfficientNetV2 \cite{huang2021portable,younis2024landfill} & Supervised; holdout splits & 94.69 & 96.31 \\"),
        (r"MobileNetV4 \cite{echchidmi2026compact} & Multi-student knowledge distillation; holdout split & 97.09 & -- \\"),
        (r"\midrule"),
        (r"\multicolumn{4}{@{}l}{\emph{Vision Transformers and ensembles (external studies)}} \\"),
        (r"ConvNeXtLarge \cite{alkilinc2025ensemble} & Supervised; 5-fold evaluation & 92.90 & -- \\"),
        (r"Weighted CNN Ensemble \cite{alkilinc2025ensemble} & Supervised ensemble; 5-fold evaluation & 96.00 & -- \\"),
        (r"ViT-B/16 \cite{huang2021portable} & Supervised; holdout split & 96.98 & -- \\"),
        (r"\midrule"),
        (r"\multicolumn{4}{@{}l}{\emph{Frozen vision--language nearest-neighbour baselines (external studies)}} \\"),
        (r"EVA-CLIP-8B \cite{funk2025fewshot} & Frozen 8.2B image $k$-NN; five 70/13/17 splits & $97.36\pm1.10$ & $95.25\pm0.39$ \\"),
        (r"EVA-CLIP-18B \cite{funk2025fewshot} & Frozen 18.3B image $k$-NN; five 70/13/17 splits & $97.74\pm0.70$ & $95.80\pm0.16$ \\"),
        (r"\midrule"),
        (r"\multicolumn{4}{@{}l}{\emph{Controlled WasteSense references (this study; Table~\ref{tab:benchmark}, 85.7--93.5M active parameters)}} \\"),
    ]
    for run, label in [
        ("dinov3_base_full_ft_r256_s42", r"\textbf{DINOv3-Base (256px)}"),
        ("siglip2_base_384_full_ft_r384_s42", r"\textbf{SigLIP 2-Base (384px)}"),
        ("eva02_base_448_full_ft_r448_s42", r"\textbf{EVA-02 Base (448px)}"),
    ]:
        tn = bm[(bm.dataset == "trashnet") & (bm.regime == PRIMARY_REGIME["trashnet"]) & (bm.run_name == run)].iloc[0]
        rw = bm[(bm.dataset == "realwaste") & (bm.regime == PRIMARY_REGIME["realwaste"]) & (bm.run_name == run)].iloc[0]
        rows.append(
            f"{label} & Supervised full FT; 5-fold group-disjoint CV (60/20/20) & "
            f"${tn.acc_mean:.2f}\\pm{tn.acc_sd:.2f}$ & ${rw.acc_mean:.2f}\\pm{rw.acc_sd:.2f}$ \\\\"
        )
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\scriptsize",
        r"\caption{Published classification accuracy (\%) on TrashNet and RealWaste grouped by paradigm. External protocols, split fractions, and duplicate screening vary, so values provide historical context only with no local timings mixed in. Controlled multi-backbone comparisons appear in Table~\ref{tab:benchmark} and hardware timings in Table~\ref{tab:profile}.}\label{tab:literature_context}",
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
    """Compact main-body summary of weakest/residual class performance for each dataset leader and EVA-02@448."""
    pc = pd.read_csv(RESULTS_DIR / "summary" / "per_class_summary.csv")
    tc = pd.read_csv(RESULTS_DIR / "summary" / "top_confusions.csv")
    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Worst-recall class performance and principal confusion destination for each dataset's macro-F1 leader alongside the EVA-02@448 continuity reference. Full 20-class tables appear in Table~\ref{tab:perclass}.}\label{tab:hardest_classes}",
        r"\setlength{\tabcolsep}{4.0pt}\renewcommand{\arraystretch}{1.14}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lllcrrrll@{}}\toprule",
        r"\textbf{Dataset} & \textbf{Model} & \textbf{Weakest Class} & \textbf{Support / Fold} & \textbf{Prec. (\%)} & \textbf{Rec. (\%)} & \textbf{F1 (\%)} & \textbf{OOF Err.} & \textbf{Top Confusion Route} \\\midrule",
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
            err_str = f"{int(w['oof_error_count'])} / {int(w['support_total_oof'])}"
            c = tc[(tc.dataset == ds) & (tc.regime == reg) & (tc.run_name == run) & (tc.true_label == w["class_name"])].sort_values("error_count", ascending=False)
            if len(c) > 0:
                cr = c.iloc[0]
                route = f"$\\rightarrow$ {_cls(str(cr['pred_label']))} ({int(cr['error_count'])}; {float(cr['pct_of_true_class']):.1f}\\%)"
            else:
                route = "--"
            role = f"{RUN_SHORT[run]} ({'Leader' if run == LEADER_RUN[ds] else 'Ref.'})"
            lines.append(
                f"{_ds(ds)} & {role} & {_cls(str(w['class_name']))} & {sup_str} & "
                f"{_ms(w, 'precision_mean', 'precision_sd', 1)} & {_ms(w, 'recall_mean', 'recall_sd', 1)} & "
                f"{_ms(w, 'f1_mean', 'f1_sd', 1)} & {err_str} & {route} \\\\"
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
    """Compact main-body summary of split leakage sensitivity and training-seed vs partition SD."""
    paired = pd.read_csv(RESULTS_DIR / "summary" / "paired_deltas.csv")
    seeds = pd.read_csv(RESULTS_DIR / "summary" / "seed_variance_summary.csv").set_index("dataset")
    bm = _summary_df()

    lines = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]\centering\footnotesize",
        r"\caption{Partition-leakage sensitivity (group minus random splits, 5 paired fold indices) and DINOv3-Base training-seed SD on fixed Fold~0 (seeds 42--44) contrasted with 5-fold partition SD. Resolution contrasts appear in Fig.~\ref{fig:resolution_slopes} and Table~\ref{tab:ablations}.}\label{tab:split_probe}",
        r"\setlength{\tabcolsep}{4.5pt}\renewcommand{\arraystretch}{1.14}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrrr@{}}\toprule",
        r"\textbf{Model} & \textbf{Dataset} & \textbf{$\Delta$ Acc. (pp)} & \textbf{$\Delta$ Macro-F1 (pp)} & \textbf{5-Fold Part. F1 SD} & \textbf{3-Seed F1 SD (Fold 0)} \\\midrule",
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
        part = bm[(bm.dataset == ds) & (bm.run_name == run) & (bm.regime != "random_5fold")].iloc[0]
        seed_col = f"{seeds.loc[ds, 'macro_f1_seed_sd']:.2f}" if run.startswith("dinov3") else "--"
        lines.append(
            f"{RUN_SHORT[run]} & {_ds(ds)} & "
            f"{float(pr['delta_acc_mean']):+.2f} $\\pm$ {float(pr['delta_acc_sd']):.2f} & "
            f"{float(pr['delta_f1_mean']):+.2f} $\\pm$ {float(pr['delta_f1_sd']):.2f} & "
            f"{float(part['macro_f1_sd']):.2f} & {seed_col} \\\\"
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
    """Crisp visual intro teaser: domains & leakage bars -> 4-step protocol -> 10-model Macro-F1 spread."""
    summary = _summary_df()
    splits = json.loads((SPLITS_DIR / "summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.55, 3.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.88, 1.38], wspace=0.36)

    # Panel A: Domains + thumbnails + leakage exposure bar
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set(xlim=(0, 4.2), ylim=(0, 3.2))
    ax_a.axis("off")
    ax_a.set_title("1. Domains & Split Risk", fontsize=9.8, loc="left", color=PALETTE["navy"], pad=6)

    doms = [
        ("trashnet", "trash", "TrashNet", "Studio · 2,524", 0.0737),
        ("realwaste", "Miscellaneous Trash", "RealWaste", "Landfill · 4,752", 0.1143),
        ("mmorwad", "composite", "MMoRWaD", "RVM · 3,300 (721 items)", 0.8991),
    ]
    for i, (ds, cls_n, title, sub_s, leak) in enumerate(doms):
        y = 2.15 - i * 1.02
        df = pd.read_csv(SPLITS_DIR / ds / PRIMARY_REGIME[ds] / "fold_0.csv")
        img_p = REPO_ROOT / df.loc[df.label == cls_n, "path"].sort_values().iloc[0]
        ax_a.imshow(_crop_square(img_p, 160), extent=(0.05, 0.88, y + 0.06, y + 0.89), aspect="auto", zorder=3)
        ax_a.add_patch(Rectangle((0.05, y + 0.06), 0.83, 0.83, fill=False, ec=PALETTE["slate"], lw=0.7, zorder=4))
        ax_a.text(1.00, y + 0.84, title, fontsize=8.4, weight="bold", color=PALETTE["ink"], va="top")
        ax_a.text(1.00, y + 0.56, sub_s, fontsize=7.0, color=PALETTE["muted"], va="top")
        # Compact leak bar
        bx, bw = 1.00, 2.35
        ax_a.add_patch(Rectangle((bx, y + 0.14), bw, 0.22, fc="#FEE2E2", ec="#FCA5A5", lw=0.5, zorder=2))
        ax_a.add_patch(Rectangle((bx, y + 0.14), bw * leak, 0.22, fc=PALETTE["vermilion"], ec="none", zorder=3))
        ax_a.text(bx + bw + 0.08, y + 0.25, f"{100*leak:.1f}% leak", fontsize=6.7, weight="bold", color=PALETTE["vermilion"], va="center")

    # Panel B: Minimal 4-step vertical protocol flow
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set(xlim=(0, 3.0), ylim=(0, 3.2))
    ax_b.axis("off")
    ax_b.set_title("2. Benchmark Protocol", fontsize=9.8, loc="left", color=PALETTE["navy"], pad=6)
    steps = [
        ("Integrity Audit", "SHA-256 · SSCD/DINOv2 · IDs"),
        ("5-Fold Group CV", "60/20/20 · 0% overlap"),
        ("10 Configs (6 Fam.)", "Uniform 20-ep full FT"),
        ("Multi-Axis Eval", "Error · Transfer · Cost"),
    ]
    for i, (t, s) in enumerate(steps):
        y = 2.34 - i * 0.74
        _rbox(ax_b, 0.10, y, 2.80, 0.54, fc=PALETTE["bg_soft"], ec=PALETTE["teal"], lw=0.85, r=0.08)
        ax_b.text(1.50, y + 0.36, t, ha="center", va="center", fontsize=8.0, weight="bold", color=PALETTE["navy"])
        ax_b.text(1.50, y + 0.14, s, ha="center", va="center", fontsize=6.6, color=PALETTE["muted"])
        if i < len(steps) - 1:
            _arrow(ax_b, (1.50, y), (1.50, y - 0.19), color=PALETTE["teal"], lw=1.1)

    # Panel C: Actual data dot-range chart across 10 models per dataset
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.set_title("3. Macro-F1 Across 10 Configs", fontsize=9.8, loc="left", color=PALETTE["navy"], pad=6)
    y_pos = [2, 1, 0]
    for yi, ds in zip(y_pos, DATASET_ORDER):
        sub = summary[(summary.dataset == ds) & (summary.regime == PRIMARY_REGIME[ds]) & summary.run_name.isin(MODEL_ORDER)]
        vals = sub["macro_f1_mean"].values
        ax_c.plot([vals.min(), vals.max()], [yi, yi], color="#CBD5E1", lw=3.0, solid_capstyle="round", zorder=1)
        ax_c.scatter(vals, np.full_like(vals, yi), color=PALETTE["teal"], s=26, alpha=0.85, edgecolors="white", lw=0.5, zorder=3)
        top = sub.loc[sub["macro_f1_mean"].idxmax()]
        low = sub.loc[sub["macro_f1_mean"].idxmin()]
        ax_c.scatter([top.macro_f1_mean], [yi], color=PALETTE["navy"], s=52, marker="D", edgecolors="white", lw=0.7, zorder=4)
        ax_c.scatter([low.macro_f1_mean], [yi], color=PALETTE["vermilion"], s=40, marker="X", edgecolors="white", lw=0.5, zorder=4)
        ax_c.text(top.macro_f1_mean, yi + 0.23, f"{RUN_SHORT[top.run_name]} ({top.macro_f1_mean:.1f}%)",
                  ha="right", va="bottom", fontsize=7.0, weight="bold", color=PALETTE["navy"])
        ax_c.text(low.macro_f1_mean, yi - 0.25, f"{low.macro_f1_mean:.1f}%",
                  ha="center", va="top", fontsize=6.7, color=PALETTE["vermilion"])
    ax_c.set_yticks(y_pos, [_ds(d) for d in DATASET_ORDER])
    ax_c.set(xlim=(63, 99), ylim=(-0.65, 2.65), xlabel="5-fold mean macro-F1 (%)")
    ax_c.tick_params(axis="y", length=0)
    ax_c.spines["left"].set_visible(False)
    ax_c.grid(axis="x", alpha=0.6)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.17)
    fig.savefig(FIGURE_DIR / "fig_teaser.svg", bbox_inches="tight")
    return _save(fig, "fig_teaser.pdf")


def _build_fig_dataset_rep() -> Path:
    """3x3 dataset sample montage with clean non-clipped column/row headings."""
    labels = [
        ("metal", "plastic", "trash"),
        ("Metal", "Plastic", "Miscellaneous Trash"),
        ("metal", "plastic", "composite"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(6.8, 5.35))
    col_titles = ["Metal", "Plastic", "Residual / Composite"]
    for row, (ds, classes) in enumerate(zip(DATASET_ORDER, labels)):
        df = pd.read_csv(SPLITS_DIR / ds / PRIMARY_REGIME[ds] / "fold_0.csv")
        for j, cls in enumerate(classes):
            path = df.loc[df.label == cls, "path"].sort_values().iloc[0]
            axes[row, j].imshow(_crop_square(REPO_ROOT / path, 300))
            axes[row, j].set_xticks([])
            axes[row, j].set_yticks([])
            for sp in axes[row, j].spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.8)
            axes[row, j].set_title(f"{col_titles[j]} ({_cls(cls)})" if row == 0 else _cls(cls),
                                   fontsize=9.2, pad=5, weight="bold" if row == 0 else "normal", color=PALETTE["ink"])
        axes[row, 0].set_ylabel(_ds(ds), fontsize=10.5, weight="bold", color=PALETTE["navy"], labelpad=10)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.92, bottom=0.02, wspace=0.10, hspace=0.26)
    out = FIGURE_DIR / "dataset_rep.jpg"
    fig.savefig(out, dpi=180, bbox_inches="tight", pil_kwargs={"quality": 88, "optimize": True})
    plt.close(fig)
    return out


def _fig_methodology() -> Path:
    """Landscape IEEE engineering schematic replacing separate study_overview & single-backbone architecture figs."""
    fig, ax = plt.subplots(figsize=(7.5, 4.15))
    ax.set(xlim=(0, 12.0), ylim=(0, 6.8))
    ax.axis("off")

    # (a) Top tier: 4-Stage Pipeline with multi-backbone schematic
    ax.text(0.08, 6.62, "(a) End-to-End Leakage-Conscious Multi-Backbone Methodology", fontsize=9.6, weight="bold", color=PALETTE["navy"])

    # Stage 1: Audit
    _rbox(ax, 0.08, 3.85, 2.52, 2.55, fc="#FFFFFF", ec=PALETTE["navy"], lw=0.9, r=0.08)
    _rbox(ax, 0.08, 5.96, 2.52, 0.44, fc=PALETTE["navy"], ec=PALETTE["navy"], lw=0.0, r=0.06, zorder=3)
    ax.text(1.34, 6.18, "1. Integrity Audit", ha="center", va="center", fontsize=8.2, weight="bold", color="white", zorder=4)
    for dy, (lbl, fc_b, ec_b) in enumerate([
        ("SHA-256 & Pixel Check\n10,579 → 10,576", "#F1F5F9", "#94A3B8"),
        ("SSCD ≥ 0.60 & DINOv2 ≥ 0.84\n(TrashNet & RealWaste)", "#EFF6FF", "#93C5FD"),
        ("721 Physical Item IDs\n(MMoRWaD RVM)", "#ECFDF5", "#6EE7B7"),
    ]):
        by = 5.26 - dy * 0.65
        _rbox(ax, 0.22, by, 2.24, 0.54, fc=fc_b, ec=ec_b, lw=0.7, r=0.06, zorder=3)
        ax.text(1.34, by + 0.27, lbl, ha="center", va="center", fontsize=6.5, color=PALETTE["ink"], zorder=4)

    # Stage 2: Splitting & Preprocessing
    _rbox(ax, 2.88, 3.85, 2.42, 2.55, fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, r=0.08)
    _rbox(ax, 2.88, 5.96, 2.42, 0.44, fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.0, r=0.06, zorder=3)
    ax.text(4.09, 6.18, "2. Split & Preprocess", ha="center", va="center", fontsize=8.0, weight="bold", color="white", zorder=4)
    _rbox(ax, 3.02, 5.14, 2.14, 0.68, fc="#F0FDFA", ec="#5EEAD4", lw=0.7, r=0.06, zorder=3)
    ax.text(4.09, 5.48, "Cyclic 5-Fold Group CV\n60 / 20 / 20 · Seed 42\n0.00% Cross-Fold Leak", ha="center", va="center", fontsize=6.6, color=PALETTE["ink"], zorder=4)
    _rbox(ax, 3.02, 4.02, 2.14, 0.96, fc="#F8FAFC", ec="#CBD5E1", lw=0.7, r=0.06, zorder=3)
    ax.text(4.09, 4.50, "Train: RRCrop + Flip + Jitter\nEval: Resize(S/0.875)\n+ CenterCrop(S) · Norm", ha="center", va="center", fontsize=6.4, color=PALETTE["ink"], zorder=4)

    # Stage 3: Unified 6-Family Fine-Tuning
    _rbox(ax, 5.58, 3.85, 3.60, 2.55, fc="#FFFFFF", ec=PALETTE["navy"], lw=1.0, r=0.08)
    _rbox(ax, 5.58, 5.96, 3.60, 0.44, fc=PALETTE["navy"], ec=PALETTE["navy"], lw=0.0, r=0.06, zorder=3)
    ax.text(7.38, 6.18, "3. Controlled Adaptation", ha="center", va="center", fontsize=8.0, weight="bold", color="white", zorder=4)
    fams = [
        ("MobileNetV4 (256)", PALETTE["slate"]),
        ("ConvNeXt V2 (224, 384)", PALETTE["ochre"]),
        ("ViT-B/16 (224)", PALETTE["teal"]),
        ("DINOv3 (256)", PALETTE["sage"]),
        ("SigLIP 2 (256, 384, 512)", PALETTE["navy"]),
        ("EVA-02 (224, 448)", PALETTE["vermilion"]),
    ]
    for fi, (fn, fc_f) in enumerate(fams):
        fy = 5.56 - fi * 0.27
        _rbox(ax, 5.72, fy, 1.88, 0.22, fc="#F8FAFC", ec=fc_f, lw=0.8, r=0.04, zorder=3)
        ax.text(6.66, fy + 0.11, fn, ha="center", va="center", fontsize=6.1, weight="bold", color=fc_f, zorder=4)
        _arrow(ax, (7.61, fy + 0.11), (7.86, 4.92), color="#94A3B8", lw=0.75)
    _rbox(ax, 7.86, 4.62, 1.18, 0.94, fc="#EFF6FF", ec=PALETTE["navy"], lw=0.85, r=0.06, zorder=4)
    ax.text(8.45, 5.09, "Linear Head\n" + r"$\mathbf{W}_c\mathbf{h}+\mathbf{b}_c$" + "\n" + r"$K\in\{6,9,5\}$", ha="center", va="center", fontsize=6.4, weight="bold", color=PALETTE["navy"], zorder=5)
    ax.text(8.45, 4.24, "20 ep Full FT\n2-ep Warmup + Cosine\nSel: Val Macro-F1", ha="center", va="center", fontsize=5.8, color=PALETTE["muted"], zorder=4)

    # Stage 4: Evaluation Axes
    _rbox(ax, 9.46, 3.85, 2.46, 2.55, fc="#FFFFFF", ec=PALETTE["teal"], lw=0.9, r=0.08)
    _rbox(ax, 9.46, 5.96, 2.46, 0.44, fc=PALETTE["teal"], ec=PALETTE["teal"], lw=0.0, r=0.06, zorder=3)
    ax.text(10.69, 6.18, "4. Multi-Axis Evaluation", ha="center", va="center", fontsize=8.2, weight="bold", color="white", zorder=4)
    evals = [
        "150 Primary Group Folds",
        "Error, Calibration & Review",
        "36 Zero-Shot Transfer Pairs",
        "RTX 3060 Stage Latency",
        "Split / Seed / Res. Probes",
    ]
    for ei, ev in enumerate(evals):
        ey = 5.52 - ei * 0.36
        _rbox(ax, 9.60, ey, 2.18, 0.28, fc="#F8FAFC", ec="#CBD5E1", lw=0.6, r=0.05, zorder=3)
        ax.text(10.69, ey + 0.14, ev, ha="center", va="center", fontsize=6.4, color=PALETTE["ink"], zorder=4)

    for x0, x1 in [(2.61, 2.86), (5.31, 5.56), (9.19, 9.44)]:
        _arrow(ax, (x0, 5.15), (x1, 5.15), color=PALETTE["navy"], lw=1.3)

    # Divider
    ax.plot([0.08, 11.92], [3.55, 3.55], color="#E2E8F0", lw=1.0)

    # (b) Bottom-left: Group Isolation Visual
    ax.text(0.08, 3.26, "(b) Group Isolation (0% Object Overlap)", fontsize=9.2, weight="bold", color=PALETTE["navy"])
    _rbox(ax, 0.08, 0.16, 4.75, 2.92, fc="#FFFFFF", ec="#CBD5E1", lw=0.8, r=0.08)

    # Random split (leaks)
    _rbox(ax, 0.24, 1.66, 4.43, 1.26, fc="#FEF2F2", ec="#FECACA", lw=0.75, r=0.07)
    ax.text(0.38, 2.78, "Random split (leaks same object)", fontsize=7.6, weight="bold", color=PALETTE["vermilion"], va="top")
    ax.plot([2.55, 2.55], [1.78, 2.40], color=PALETTE["vermilion"], ls="--", lw=1.1)
    for nx, lbl in [(1.48, "v1"), (2.06, "v2"), (3.04, "v3")]:
        ax.add_patch(Circle((nx, 2.08), 0.14, fc=PALETTE["vermilion"], ec="#7F1D1D", lw=0.7, zorder=4))
        ax.text(nx, 2.08, lbl, ha="center", va="center", fontsize=6.0, color="white", weight="bold", zorder=5)
    ax.plot([1.62, 1.92], [2.08, 2.08], color=PALETTE["vermilion"], lw=1.1, zorder=3)
    ax.plot([2.20, 2.90], [2.08, 2.08], color=PALETTE["vermilion"], lw=1.1, ls=":", zorder=3)
    ax.text(0.85, 2.08, "Train", fontsize=7.0, color="#7F1D1D", ha="center", va="center")
    ax.text(3.88, 2.08, "Test (Leak)", fontsize=7.0, color=PALETTE["vermilion"], weight="bold", ha="center", va="center")

    # Group split (clean)
    _rbox(ax, 0.24, 0.28, 4.43, 1.24, fc="#ECFDF5", ec="#A7F3D0", lw=0.75, r=0.07)
    ax.text(0.38, 1.38, "Group split (component / item kept intact)", fontsize=7.6, weight="bold", color=PALETTE["sage"], va="top")
    _rbox(ax, 0.68, 0.42, 1.56, 0.44, fc="#D1FAE5", ec=PALETTE["sage"], lw=0.85, r=0.07, zorder=3)
    for nx, lbl in [(0.96, "v1"), (1.46, "v2"), (1.96, "v3")]:
        ax.add_patch(Circle((nx, 0.64), 0.13, fc=PALETTE["sage"], ec="#14532D", lw=0.7, zorder=4))
        ax.text(nx, 0.64, lbl, ha="center", va="center", fontsize=6.0, color="white", weight="bold", zorder=5)
    ax.plot([2.55, 2.55], [0.38, 0.96], color=PALETTE["sage"], lw=1.1)
    ax.text(3.62, 0.64, "Unseen Item → Test", fontsize=7.0, color=PALETTE["sage"], weight="bold", ha="center", va="center")

    # (c) Bottom-right: Cyclic 5-Fold Matrix
    ax.text(5.12, 3.26, "(c) Cyclic 5-Fold Stratified Group Cross-Validation", fontsize=9.2, weight="bold", color=PALETTE["navy"])
    _rbox(ax, 5.12, 0.16, 6.80, 2.92, fc="#FFFFFF", ec="#CBD5E1", lw=0.8, r=0.08)

    col_x0, col_w = 6.26, 1.06
    for j in range(5):
        ax.text(col_x0 + j * (col_w + 0.06) + col_w / 2, 2.82, f"Fold $F_{j}$", ha="center", va="center", fontsize=7.5, weight="bold", color=PALETTE["ink"])

    roles = [("Train", "#E2E8F0", PALETTE["ink"]), ("Val", "#FEF3C7", "#92400E"), ("Test", PALETTE["navy"], "white")]
    for k in range(5):
        ry = 2.26 - k * 0.41
        ax.text(5.68, ry + 0.16, f"Split {k}", ha="center", va="center", fontsize=7.3, weight="bold", color=PALETTE["ink"])
        for j in range(5):
            role_idx = 2 if j == k else (1 if j == (k + 1) % 5 else 0)
            lbl, fc_c, tc_c = roles[role_idx]
            rx = col_x0 + j * (col_w + 0.06)
            _rbox(ax, rx, ry, col_w, 0.33, fc=fc_c, ec=fc_c, lw=0.5, r=0.05, zorder=3)
            ax.text(rx + col_w / 2, ry + 0.165, lbl, ha="center", va="center", fontsize=7.0, weight="bold" if role_idx == 2 else "normal", color=tc_c, zorder=4)
    ax.text(8.60, 0.32, "60% Train / 20% Val / 20% Test  |  Every audited image evaluated once",
            ha="center", va="center", fontsize=6.9, color=PALETTE["muted"], style="italic")

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(FIGURE_DIR / "fig_methodology.svg", bbox_inches="tight")
    return _save(fig, "fig_methodology.pdf")


def _fig_class_distribution() -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.95), layout="constrained")
    bottlenecks = {"trashnet": {"trash"}, "realwaste": {"Miscellaneous Trash", "Textile Trash"}, "mmorwad": {"glass", "composite"}}
    for ds, ax in zip(DATASET_ORDER, axes):
        manifest = pd.read_csv(SPLITS_DIR / ds / PRIMARY_REGIME[ds] / "fold_0.csv")
        counts = manifest.label.value_counts()
        for i, (label, n) in enumerate(counts.items()):
            percent = 100.0 * n / len(manifest)
            col = PALETTE["vermilion"] if label in bottlenecks[ds] else PALETTE["teal"]
            ax.barh(i, percent, height=0.55, color=col)
            ax.text(percent + 1.2, i, f"{n:,}", va="center", fontsize=7.8,
                    weight="bold" if label in bottlenecks[ds] else "normal",
                    color=PALETTE["vermilion"] if label in bottlenecks[ds] else PALETTE["ink"])
        ax.set(yticks=range(len(counts)), yticklabels=[_cls(x) for x in counts.index],
               xlim=(0, 92), xticks=[0, 40, 80], ylim=(8.6, -0.8))
        ax.set_title(f"{_ds(ds)} ({len(manifest):,})", fontsize=10.2, color=PALETTE["navy"])
        ax.set_xlabel("Class Share (%)")
        ax.tick_params(axis="y", length=0, labelsize=8)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", alpha=0.5)
    return _save(fig, "fig_class_distribution.pdf")


def _fig_pareto() -> Path:
    """3-panel Macro-F1 vs RTX 3060 median latency with independent tight y-axes and zero label overlap."""
    summary = _summary_df()
    profiles = _profile_lookup()
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 3.25), sharex=True)

    ylims = {"trashnet": (84.0, 97.8), "realwaste": (89.0, 97.2), "mmorwad": (64.0, 91.5)}
    yticks = {"trashnet": [85, 89, 93, 97], "realwaste": [90, 92, 94, 96], "mmorwad": [65, 73, 81, 89]}
    label_specs = {
        "trashnet": {
            "dinov3_base_full_ft_r256_s42": (4, 14, "left"),
            "siglip2_base_384_full_ft_r384_s42": (4, -18, "left"),
            "eva02_base_448_full_ft_r448_s42": (5, -13, "left"),
            "mobilenetv4_full_ft_r256_s42": (6, 4, "left"),
        },
        "realwaste": {
            "siglip2_base_384_full_ft_r384_s42": (5, 7, "left"),
            "dinov3_base_full_ft_r256_s42": (5, 8, "left"),
            "eva02_base_448_full_ft_r448_s42": (6, -10, "left"),
            "mobilenetv4_full_ft_r256_s42": (6, 4, "left"),
        },
        "mmorwad": {
            "siglip2_base_512_full_ft_r512_s42": (6, 6, "left"),
            "siglip2_base_384_full_ft_r384_s42": (6, 11, "left"),
            "eva02_base_448_full_ft_r448_s42": (6, -8, "left"),
            "mobilenetv4_full_ft_r256_s42": (6, 4, "left"),
        },
    }

    for ax, ds in zip(axes, DATASET_ORDER):
        rows = summary[(summary.dataset == ds) & (summary.regime == PRIMARY_REGIME[ds]) & summary.run_name.isin(MODEL_ORDER)]
        points = []
        for row in rows.itertuples():
            latency = profiles[(row.model_key, int(row.img_size))]["total_end_to_end"]["median_ms"]
            score = row.macro_f1_mean
            family = _family_of(row.run_name)
            colour, marker = FAMILY_STYLE[family]
            ax.scatter(latency, score, marker=marker, s=46, c=colour, edgecolors="white", linewidth=0.5, zorder=4)
            points.append((latency, score))
            if row.run_name in label_specs[ds]:
                dx, dy, ha = label_specs[ds][row.run_name]
                is_leader = row.run_name == LEADER_RUN[ds]
                ax.annotate(
                    RUN_SHORT[row.run_name],
                    (latency, score),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    fontsize=7.1,
                    weight="bold" if is_leader else "normal",
                    color=PALETTE["navy"] if is_leader else PALETTE["ink"],
                    arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=0, shrinkB=4),
                    zorder=5,
                )
        best = -np.inf
        frontier = []
        for latency, score in sorted(points):
            if score > best:
                frontier.append((latency, score))
                best = score
        ax.plot(*zip(*frontier), color=PALETTE["slate"], linestyle=":", lw=1.2, zorder=2)
        ax.set_title(_ds(ds), fontsize=10.2, color=PALETTE["navy"])
        ax.grid(axis="both", alpha=0.5)
        ax.set(xlim=(65, 105), ylim=ylims[ds], xticks=[70, 80, 90, 100], yticks=yticks[ds])
    axes[0].set_ylabel("Mean macro-F1 (%)")
    handles = [Line2D([], [], marker=m, color=c, lw=0, markersize=6, label=f) for f, (c, m) in FAMILY_STYLE.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=7.6, columnspacing=1.0, handletextpad=0.3)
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
    fig, axes = plt.subplots(3, 1, figsize=(6.7, 7.65),
                             gridspec_kw={"height_ratios": [6, 9, 5]}, layout="constrained")
    for ax, ds in zip(axes, DATASET_ORDER):
        run = run_map[ds]
        folds = _fold_metrics(ds, PRIMARY_REGIME[ds], run)
        labels = folds[0]["classes"]
        matrix = np.sum([m["confusion_matrix"] for m in folds], axis=0)
        support = matrix.sum(axis=1)
        pct = 100 * matrix / support[:, None]
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        title = f"{_ds(ds)} — {RUN_SHORT[run]}" if show_model_tag else _ds(ds)
        ax.set_title(title, fontsize=10.5, loc="left", color=PALETTE["navy"])
        ax.set_yticks(range(len(labels)), [f"{i+1}  {_cls(c)} ({n:,})" for i, (c, n) in enumerate(zip(labels, support))])
        ax.set_xticks(range(len(labels)), range(1, len(labels) + 1))
        ax.tick_params(length=0, labelsize=8.2)
        for i, j in np.ndindex(matrix.shape):
            if pct[i, j] >= 0.5:
                ax.text(j, i, f"{pct[i, j]:.1f}", ha="center", va="center", fontsize=8.3,
                        color="white" if pct[i, j] >= 55 else PALETTE["ink"],
                        weight="bold" if i == j else "normal")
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
    """Traceable qualitative error/correct image grid with uniform square frames + red/green visual badges."""
    routes = [("trash", "plastic"), ("Miscellaneous Trash", "Plastic"), ("composite", "plastic")]
    datasets = DATASET_ORDER
    filename = "fig_qualitative.pdf"
    if extra_routes:
        datasets = ["trashnet", "trashnet"]
        routes = [("trash", "metal"), ("trash", "paper")]
        filename = "fig_trash_routes.pdf"
    fig, axes = plt.subplots(2, len(routes), figsize=(2.45 * len(routes), 4.75))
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
                sp.set_linewidth(2.2)
            heading = f"Trash -> {_cls(prediction)}" if extra_routes else _ds(ds)
            if j == 0:
                ax.set_title(heading, fontsize=10.5, pad=6, color=PALETTE["navy"])
            badge_text = "ERROR" if is_err else "CORRECT"
            ax.text(0.5, -0.06, f"[{badge_text}] True: {_cls(rec.true_label)}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.3,
                    weight="bold", color=frame_col)
            ax.text(0.5, -0.20, f"Pred: {_cls(rec.pred_label)} ({100 * rec.confidence:.1f}%)",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.2, color=PALETTE["ink"])
            ax.text(0.5, -0.34, f"Fold {rec.fold} · Sample ID {rec.sample_idx}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=PALETTE["muted"])
    fig.subplots_adjust(top=0.92, bottom=0.14, hspace=0.58, wspace=0.18)
    return _save(fig, filename)


def _fig_crossdataset() -> Path:
    df = pd.read_csv(RESULTS_DIR / "cross_dataset" / "summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 3.15), sharex=True, sharey=True)
    for ax, (a, b) in zip(axes, [("realwaste", "trashnet"), ("mmorwad", "trashnet"), ("mmorwad", "realwaste")]):
        for i, m in enumerate(CROSS_MODELS):
            sub = df[df.model_key == m].set_index(["source_dataset", "target_dataset"])
            out = 100 * sub.loc[(a, b), "masked_macro_f1"]
            back = 100 * sub.loc[(b, a), "masked_macro_f1"]
            ax.plot([out, back], [i, i], c="#CBD5E1", lw=2.2, zorder=1)
            ax.scatter(out, i, color=PALETTE["navy"], s=36, zorder=3)
            ax.scatter(back, i, edgecolor=PALETTE["vermilion"], facecolor="white", lw=1.4, s=36, zorder=3)
        ax.set_title(f"{_ds(a)} \u2192 {_ds(b)}", fontsize=9.6, color=PALETTE["navy"])
        ax.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], yticks=range(len(CROSS_MODELS)),
               yticklabels=[RUN_SHORT[MODEL_KEY_TO_RUN[m]] for m in CROSS_MODELS])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", alpha=0.5)
    axes[0].invert_yaxis()
    fig.text(0.59, 0.16, "Zero-shot masked macro-F1 (%)", ha="center", fontsize=9.0)
    handles = [
        Line2D([], [], ls="", marker="o", mfc=PALETTE["navy"], mec=PALETTE["navy"], label="Forward (panel title)"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=PALETTE["vermilion"], mew=1.4, label="Reverse direction"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.31, top=0.88, wspace=0.14)
    return _save(fig, "fig_crossdataset.pdf")


def _fig_resolution_slopes() -> Path:
    """Clean 3-panel input-resolution sensitivity plot across EVA-02, ConvNeXt V2, and SigLIP 2."""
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
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.95))
    ylims = {"trashnet": (91.5, 96.6), "realwaste": (92.5, 96.8), "mmorwad": (74.5, 95.5)}
    for ax, ds in zip(axes, DATASET_ORDER):
        reg = PRIMARY_REGIME[ds]
        for label, col, marker, jitter, pts in series:
            xs, ys, es = [], [], []
            for px, rname in pts:
                r = bm[(bm.dataset == ds) & (bm.regime == reg) & (bm.run_name == rname)].iloc[0]
                xs.append(px + jitter)
                ys.append(float(r.macro_f1_mean))
                es.append(float(r.macro_f1_sd))
            ax.errorbar(xs, ys, yerr=es, fmt=f"-{marker}", color=col, mfc=col, mec="white", mew=0.5,
                        ms=5.0, lw=1.6, capsize=3.0, label=label, zorder=3)
        if ds == "mmorwad":
            ax.text(448, 82.0, "+9.0 pp", fontsize=7.2, weight="bold", color=PALETTE["vermilion"], ha="center")
            ax.text(514, 93.1, "+8.4 pp\n(256→512)", fontsize=6.7, weight="bold", color=PALETTE["navy"], ha="right")
        ax.set_title(_ds(ds), fontsize=10.2, color=PALETTE["navy"])
        ax.set(xlim=(200, 535), xticks=[224, 384, 448, 512], ylim=ylims[ds], xlabel="Input size (px)")
        ax.tick_params(axis="x", labelsize=7.5)
        ax.grid(alpha=0.45)
    axes[0].set_ylabel("Macro-F1 (%, mean ± SD)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=8.6)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.81, bottom=0.20, wspace=0.24)
    return _save(fig, "fig_resolution_slopes.pdf")


def build_figures() -> list[Path]:
    apply_pub_style()
    ensure_dirs()
    written: list[Path] = []
    builders = [
        _fig_teaser,
        _build_fig_dataset_rep,
        _fig_methodology,
        _fig_class_distribution,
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
