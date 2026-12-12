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
    provenance = {"trashnet": (r"GitHub \cite{thung2016trashnet}", "Studio", "visual groups", "trash"),
                  "realwaste": (r"UCI \cite{single2023realwaste}", "Landfill", "visual groups", "Textile Trash"),
                  "mmorwad": (r"Zenodo \cite{kalaitzis2026mmorwad}", "RVM", "721 items", "glass")}
    lines = [r"\begin{table}[!htbp]\centering\footnotesize",
             r"\caption{Dataset provenance and support. Image counts precede and follow the exact-copy audit. The last column gives the smallest class and its total support. The MMoRWaD release is Zenodo 18364275.}\label{tab:datasets}",
             r"\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}lllrll@{}}\toprule",
             r"Dataset & Source & Capture / groups & Classes & Raw / audited & Smallest class \\\midrule"]
    for ds,(src,setting,group,smallest) in provenance.items():
        sp = splits[f"{ds}_{PRIMARY_REGIME[ds]}"]
        counts = audit[ds]["class_counts"]
        fields = [_ds(ds),src,f"{setting}, {group}",str(len(sp["class_test_counts_range"])),
                  f"{audit[ds]['readable_images']:,} / {sp['n_images']:,}",
                  f"{_cls(smallest)} ({counts[smallest]})"]
        lines.append(" & ".join(fields) + r" \\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    out = GENERATED_DIR / "tab_datasets.tex"
    out.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return out


def _build_tab_audit_grouping() -> Path:
    splits = json.loads((SPLITS_DIR / "summary.json").read_text(encoding="utf-8"))
    audit = json.loads((AUDIT_DIR / "summary.json").read_text(encoding="utf-8"))
    lines = [r"\begin{table}[!htbp]\centering\small",
             r"\caption{Repeated images and object exposure. Multi-image groups count components or item IDs with at least two images. Exposure is the mean percentage of test images whose group is represented in training.}\label{tab:audit_grouping}",
             r"\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}lrrrrr@{}}\toprule",
             r" & Exact copies & Multi-image & Images in & \multicolumn{2}{c}{Test exposure (\%)}\\",
             r"\cmidrule(l){5-6}Dataset & removed & groups & these groups & Random & Grouped \\\midrule"]
    for ds in DATASET_ORDER:
        regime = PRIMARY_REGIME[ds]
        fold = pd.read_csv(SPLITS_DIR / ds / regime / "fold_0.csv")
        groups = fold.groupby("group_id").size()
        multi = groups[groups > 1]
        cells = [_ds(ds), str(audit[ds]["exact_pixel_extra_copies"]), str(len(multi)),
                 f"{multi.sum():,}", f"{splits[ds+'_random_5fold']['mean_leaked_test_pct']:.2f}",
                 f"{splits[ds+'_'+regime]['mean_leaked_test_pct']:.2f}"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    out = GENERATED_DIR / "tab_audit_grouping.tex"
    out.write_text("\n".join(lines)+"\n", encoding="utf-8")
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
    lines = [r"\begin{table}[!htbp]\centering\footnotesize",
             r"\caption{Evaluated input size, model identifier and checkpoint revision (first ten hexadecimal digits). Full revisions and environment versions are recorded with each fold.}\label{tab:models}",
             r"\setlength{\tabcolsep}{3pt}\begin{tabular}{@{}lrll@{}}\toprule",
             r"Backbone & Pixels & \texttt{timm} identifier & Revision \\\midrule"]
    for run in MODEL_ORDER:
        record = _fold_json("trashnet",PRIMARY_REGIME["trashnet"],run,0)
        revision = record["environment"]["hf_commit_sha"][:10]
        fields = [_family_of(run),str(record["img_size"]),rf"\texttt{{{_tex_escape(record['timm_id'])}}}",
                  rf"\texttt{{{revision}}}"]
        lines.append(" & ".join(fields)+r" \\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    out = GENERATED_DIR / "tab_models.tex"
    out.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return out


def _build_tab_benchmark() -> Path:
    summary = _summary_df()
    runs = summary[(summary.regime == summary.dataset.map(PRIMARY_REGIME))
                   & summary.run_name.isin(MODEL_ORDER)].set_index(["run_name", "dataset"])
    profiles = _profile_lookup()
    lines = [r"\begin{table}[H]\centering\small",
             r"\caption{Controlled benchmark. Each entry averages five group-disjoint test folds with training seed 42. Acc is accuracy, F1 is macro-F1 and Min is the lowest class recall in each fold (all \%). Bold F1 marks the largest unrounded mean in each dataset. The last column gives median single-image latency in milliseconds for the corresponding architecture and input size on the RTX 3060.}",
             r"\label{tab:benchmark}\setlength{\tabcolsep}{2.8pt}\renewcommand{\arraystretch}{1.15}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lr rrr rrr rrr r@{}}\toprule",
             r" & & \multicolumn{3}{c}{TrashNet} & \multicolumn{3}{c}{RealWaste} & \multicolumn{3}{c}{MMoRWaD} & RTX 3060 \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
             r"Backbone & px & Acc & F1 & Min & Acc & F1 & Min & Acc & F1 & Min & ms \\\midrule"]
    best = runs.groupby(level="dataset").macro_f1_mean.max()
    order = sorted(MODEL_ORDER, key=lambda run: (
        ["MobileNetV4", "ConvNeXt V2", "ViT-B/16", "DINOv3", "EVA-02", "SigLIP 2"].index(_family_of(run)),
        runs.loc[(run, "trashnet"), "img_size"]))
    for run in order:
        row = runs.loc[(run, "trashnet")]
        size = int(row.img_size)
        prof = profiles[(row.model_key, size)]
        fields = [_family_of(run), str(size)]
        for ds in DATASET_ORDER:
            r = runs.loc[(run, ds)]
            score = f"{r.macro_f1_mean:.1f}"
            if r.macro_f1_mean == best[ds]:
                score = rf"\textbf{{{score}}}"
            fields.extend([f"{r.acc_mean:.1f}", score, f"{r.worst_rec_mean:.1f}"])
        fields.append(f"{prof['total_end_to_end']['median_ms']:.1f}")
        lines.append(" & ".join(fields) + r" \\")
    lines += [r"\bottomrule\end{tabular*}\end{table}"]
    out = GENERATED_DIR / "tab_benchmark.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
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


def _build_tab_profile_stages() -> Path:
    prof = _profile_data()["profiles"]
    lines = [r"\begin{table}[!htbp]\centering\footnotesize",
             r"\caption{RTX 3060 Laptop GPU, BF16. Panel A gives batch-one stage medians and total mean, median and tail latency in milliseconds. Panel B gives forward throughput on preloaded GPU tensors and peak allocated memory in MiB.}\label{tab:profile}",
             r"\setlength{\tabcolsep}{3.4pt}\begin{tabular}{@{}lrrrrrrrr@{}}\toprule",
             r"\multicolumn{9}{@{}l}{\textit{A. One in-memory image, 20 warm-up and 100 timed iterations}}\\",
             r"Configuration & Prep & To GPU & Forward & Readback & Mean & Median & p95 & p99 \\\midrule"]
    for r in prof:
        cells = [RUN_SHORT[MODEL_KEY_TO_RUN[r["model_key"]]]]
        cells.extend(f"{r[stage]['median_ms']:.2f}" for stage in
                     ["preprocess","h2d_transfer","forward_inference","prediction_readback"])
        cells.extend(f"{r['total_end_to_end'][metric]:.1f}" for metric in
                     ["mean_ms","median_ms","p95_ms","p99_ms"])
        lines.append(" & ".join(cells)+r" \\")
    lines += [r"\bottomrule\end{tabular}\par\medskip",
              r"\begin{tabular}{@{}lrrrr@{}}\toprule",
              r"\multicolumn{5}{@{}l}{\textit{B. Batch throughput and memory footprint}}\\",
              r"Configuration & Params (M) & Batch 32 (images/s) & Batch 1 (MiB) & Batch 32 (MiB) \\\midrule"]
    for r in prof:
        cells = [RUN_SHORT[MODEL_KEY_TO_RUN[r["model_key"]]],f"{r['params_m']:.2f}",
                 f"{r['throughput_batch_img_s']:.1f}",f"{r['peak_vram_b1_mb']:.1f}",
                 f"{r['peak_vram_batch_mb']:.1f}"]
        lines.append(" & ".join(cells)+r" \\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    out = GENERATED_DIR / "tab_profile.tex"
    out.write_text("\n".join(lines)+"\n",encoding="utf-8")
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
        r"\caption{Sensitivity analyses (mean $\pm$ sample SD). Split regimes are compared by fold index with different test membership. Resolution configurations share test images. Top: duplicate-leakage sensitivity (group-aware minus random splits). Middle: training-seed variability on fixed Fold~0 (DINOv3-Base, seeds 42/43/44) contrasted with 5-fold partition SD. Bottom: input-resolution increases across 5 paired folds with measured throughput ratio.}",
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


def _build_tab_crossdataset() -> Path:
    df = pd.read_csv(RESULTS_DIR / "cross_dataset" / "summary.csv")
    indom = _compute_in_domain_canonical_oof()
    full = [
        "% Auto-generated by scripts/paper/build_assets.py — do not hand-edit.",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Full cross-dataset transfer results (Fold-0 group-CV checkpoints, zero target tuning) for all 36 directed model--dataset pairs: in-domain target canonical macro-F1, masked macro-F1 (and $\Delta$ drop), unmasked macro-F1, and worst shared-class recall (masked).}",
        r"\label{tab:crossfull}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Source $\rightarrow$ Target (Classes)} & \textbf{In-Dom. F1} & \textbf{Masked F1} & \textbf{$\Delta$ (pp)} & \textbf{Unmasked F1} & \textbf{Worst Rec.} \\",
        r"\midrule",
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
            f"{RUN_DISPLAY[MODEL_KEY_TO_RUN[mkey]]} & {_ds(src)} $\\rightarrow$ {_ds(tgt)} ({nc}) & "
            f"{ind:.1f} & {mf1:.1f} & {mf1 - ind:+.1f} & {100.0 * float(r['unmasked_macro_f1']):.1f} & "
            f"{100.0 * float(r['masked_worst_class_recall']):.1f} \\\\"
        )
    full += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out = GENERATED_DIR / "tab_crossdataset_full.tex"
    out.write_text("\n".join(full), encoding="utf-8")
    return out


def _build_tab_supp_folds() -> Path:
    lines = [r"\begin{table}[!htbp]\centering\footnotesize",
             r"\caption{Held-out macro-F1 by fold and five-fold summaries for all configurations (\%). Accuracy and macro-F1 are means $\pm$ sample SD at training seed 42.}\label{tab:supp_folds}",
             r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.03}",
             r"\begin{tabular}{@{}lrrrrrrr@{}}\toprule",
             r"Configuration & Fold 0 & Fold 1 & Fold 2 & Fold 3 & Fold 4 & Accuracy & Macro-F1 \\\midrule"]
    for ds in DATASET_ORDER:
        lines.append(r"\multicolumn{8}{@{}l}{\textbf{" + _ds(ds) + r"}} \\")
        for run in MODEL_ORDER:
            folds = _fold_metrics(ds, PRIMARY_REGIME[ds], run)
            f1 = np.array([100*m["macro_f1"] for m in folds])
            acc = np.array([100*m["accuracy"] for m in folds])
            cells = [RUN_SHORT[run], *(f"{v:.2f}" for v in f1),
                     fr"{acc.mean():.2f} $\pm$ {acc.std(ddof=1):.2f}",
                     fr"{f1.mean():.2f} $\pm$ {f1.std(ddof=1):.2f}"]
            lines.append(" & ".join(cells)+r" \\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    out = GENERATED_DIR / "tab_supp_folds.tex"
    out.write_text("\n".join(lines)+"\n",encoding="utf-8")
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


def _build_tab_split_probe() -> Path:
    run = MODEL_KEY_TO_RUN["dinov3_base"]
    paired = pd.read_csv(RESULTS_DIR / "summary" / "paired_deltas.csv")
    deltas = paired[(paired.comparison_type == "group_minus_random")
                    & paired.lhs.str.endswith("/"+run)].set_index("dataset")
    seeds = pd.read_csv(RESULTS_DIR / "summary" / "seed_variance_summary.csv")
    seeds = seeds[(seeds.model_key == "dinov3_base") & (seeds.fold == 0)].set_index("dataset")
    lines = [r"\begin{table}[!htbp]\centering\small",
             r"\caption{DINOv3 split and seed sensitivity in macro-F1 points. The first column averages differences across five fold indices. The SD columns vary the partition at seed 42 or the training seed on fold 0.}\label{tab:split_probe}",
             r"\begin{tabular}{@{}lrrr@{}}\toprule",
             r"Dataset & Group minus random & Five-fold SD & Three-seed SD \\\midrule"]
    for ds in DATASET_ORDER:
        folds = _fold_metrics(ds, PRIMARY_REGIME[ds], run)
        sd = np.std([100*m["macro_f1"] for m in folds], ddof=1)
        fields = [_ds(ds), f"{deltas.loc[ds,'delta_f1_mean']:+.2f}", f"{sd:.2f}", f"{seeds.loc[ds,'macro_f1_seed_sd']:.2f}"]
        lines.append(" & ".join(fields) + r" \\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    out = GENERATED_DIR / "tab_split_probe.tex"
    out.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return out


def _build_tab_old_vs_new() -> Path:
    # Earlier five-holdout results, from the original manuscript's overall performance table.
    earlier = {"trashnet": ("97.22", "0.59", "95.94", "0.89"),
               "realwaste": ("97.40", "0.89", "97.45", "0.86")}
    summary = _summary_df()
    lines = [r"\begin{table}[!htbp]\centering\small",
             r"\caption{EVA-02 Base at 448 pixels in the two WasteSense studies. Both report five-partition mean $\pm$ sample SD (\%). The earlier study used repeated image-level holdouts and a staged schedule. The current study uses disjoint group folds and immediate fine-tuning.}",
             r"\label{tab:old_vs_new}\begin{tabular}{@{}llrr@{}}\toprule",
             r"Dataset & Study protocol & Accuracy & Macro-F1 \\\midrule"]
    for ds, (acc, acc_sd, f1, f1_sd) in earlier.items():
        row = summary[(summary.dataset == ds) & (summary.regime == PRIMARY_REGIME[ds])
                      & (summary.run_name == PRIMARY_RUN)].iloc[0]
        lines += [fr"{_ds(ds)} & Earlier & {acc} $\pm$ {acc_sd} & {f1} $\pm$ {f1_sd} \\",
                  fr" & Current & {_ms(row,'acc_mean','acc_sd')} & {_ms(row,'macro_f1_mean','macro_f1_sd')} \\",
                  r"\addlinespace"]
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    out = GENERATED_DIR / "tab_old_vs_new.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
        _build_tab_old_vs_new,
        _build_tab_checkpoint_selection,
        _build_tab_perclass,
        _build_tab_topconfusions,
        _build_tab_profile_stages,
        _build_tab_ablations,
        _build_tab_split_probe,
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


def _build_fig_dataset_rep() -> Path:
    labels = [("metal", "plastic", "trash"), ("Metal", "Plastic", "Miscellaneous Trash"),
              ("metal", "plastic", "composite")]
    fig, axes = plt.subplots(3, 3, figsize=(6.5, 4.95))
    for row, (ds, classes) in enumerate(zip(DATASET_ORDER, labels)):
        df = pd.read_csv(SPLITS_DIR / ds / PRIMARY_REGIME[ds] / "fold_0.csv")
        for j, cls in enumerate(classes):
            path = df.loc[df.label == cls, "path"].sort_values().iloc[0]
            with Image.open(REPO_ROOT / path) as photo:
                photo = photo.convert("RGB")
                photo.thumbnail((590,440), Image.Resampling.LANCZOS)
                axes[row,j].imshow(photo)
            axes[row,j].axis("off")
            axes[row,j].set_title(_cls(cls), fontsize=10, pad=3)
        fig.text(.015,.837-.326*row,_ds(ds),fontsize=11,weight="bold",va="center")
    fig.subplots_adjust(left=.195,right=.995,top=.95,bottom=.015,wspace=.02,hspace=.36)
    out = FIGURE_DIR / "dataset_rep.jpg"
    fig.savefig(out,dpi=175,pil_kwargs={"quality":86,"optimize":True})
    plt.close(fig)
    return out


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#f8fbfb",
    ec: str = "#9fb6bc",
    lw: float = 0.9,
    r: float = 0.10,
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
    color: str = "#2a5760",
    lw: float = 1.25,
    rad: float = 0.0,
    ls: str = "-",
    zorder: float = 4,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _crop_square(path: Path, size: int = 220) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        side = min(im.size)
        x0 = (im.width - side) // 2
        y0 = (im.height - side) // 2
        return np.asarray(im.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.Resampling.LANCZOS))


def _fig_teaser() -> Path:
    """Introduction teaser summarizing domains, controlled protocol, and headline findings."""
    fig, ax = plt.subplots(figsize=(7.4, 3.85))
    ax.set(xlim=(0, 12.0), ylim=(0, 6.2))
    ax.axis("off")

    # Column headers (numbered pills)
    col_specs = [
        (0.08, 3.62, "1", "Three Domains & Risks", "#15616a"),
        (4.12, 3.68, "2", "WasteSense Protocol", "#0f4c5c"),
        (8.22, 3.70, "3", "Key Findings (RQ1–RQ5)", "#15616a"),
    ]
    for cx, cw, num, title, col in col_specs:
        _rbox(ax, cx, 5.56, cw, 0.50, fc=col, ec=col, lw=0.0, r=0.10)
        ax.add_patch(Circle((cx + 0.28, 5.81), 0.16, fc="white", ec="none", zorder=3))
        ax.text(cx + 0.28, 5.81, num, ha="center", va="center", fontsize=7.6, weight="bold", color=col, zorder=4)
        ax.text(cx + 0.54, 5.81, title, ha="left", va="center", fontsize=7.6, weight="bold", color="white", zorder=4)

    # Column 1: 3 dataset cards with real thumbnails
    ds_cards = [
        ("trashnet", "trash", "TrashNet (Studio)", "2,524 imgs · 6 classes", "7.4% random leak · 137 Trash"),
        ("realwaste", "Miscellaneous Trash", "RealWaste (Landfill)", "4,752 imgs · 9 classes", "11.4% random leak · cluttered"),
        ("mmorwad", "composite", "MMoRWaD (RVM)", "3,300 imgs · 721 items", "89.9% item leak · small items"),
    ]
    for idx, (ds, cls_name, title, meta, risk) in enumerate(ds_cards):
        y = 3.84 - idx * 1.82
        _rbox(ax, 0.08, y, 3.62, 1.56, fc="#f7fbfb", ec="#b9cdd2", lw=0.85, r=0.10)
        df = pd.read_csv(SPLITS_DIR / ds / PRIMARY_REGIME[ds] / "fold_0.csv")
        sample_path = REPO_ROOT / df.loc[df.label == cls_name, "path"].sort_values().iloc[0]
        img = _crop_square(sample_path, 180)
        ax.imshow(img, extent=(0.18, 1.24, y + 0.25, y + 1.31), aspect="auto", zorder=3)
        ax.add_patch(Rectangle((0.18, y + 0.25), 1.06, 1.06, fill=False, ec="#7d9aa1", lw=0.6, zorder=4))
        ax.text(1.36, y + 1.26, title, fontsize=7.4, weight="bold", color="#183238", va="top")
        ax.text(1.36, y + 0.92, meta, fontsize=6.4, color="#395258", va="top")
        _rbox(ax, 1.36, y + 0.22, 2.22, 0.42, fc="#fef2f2", ec="#e5a3a3", lw=0.6, r=0.07, zorder=3)
        ax.text(2.47, y + 0.43, risk, fontsize=5.3, color="#991b1b", weight="bold", ha="center", va="center", zorder=4)

    # Column 2: Controlled WasteSense Protocol (3 stacked stages)
    proto_steps = [
        (3.84, 1.56, "Three-Stage Integrity Audit",
         "• Exact file & RGB pixel SHA-256\n• pHash + 124 manual pair reviews\n• SSCD ≥ 0.60 ∧ DINOv2 ≥ 0.84\n• MMoRWaD 721 Item IDs → 0% leak",
         "#eaf4f5", "#5a979f"),
        (2.02, 1.56, "Cyclic 5-Fold Group CV",
         "• Groups locked to single folds\n• 60% train / 20% val / 20% test\n• Every audited image tested once\n• Seed 42 fixed (+ 3-seed Fold 0)",
         "#f2f7f8", "#80aeb4"),
        (0.20, 1.56, "6 Families · 10 Configs (150 Runs)",
         "• MobileNetV4, ConvNeXt V2, ViT-B/16\n• DINOv3, SigLIP 2, EVA-02 (224–512px)\n• Uniform 20-ep full FT, unsmoothed CE\n• Matched RTX 3060 BF16 profile",
         "#eaf4f5", "#5a979f"),
    ]
    for y, h, title, body, fc, ec in proto_steps:
        _rbox(ax, 4.12, y, 3.68, h, fc=fc, ec=ec, lw=0.95, r=0.10)
        ax.text(4.26, y + h - 0.16, title, fontsize=7.4, weight="bold", color="#0f4c5c", va="top")
        ax.text(4.26, y + h - 0.45, body, fontsize=6.1, color="#243a40", va="top", linespacing=1.34)
    _arrow(ax, (5.96, 3.84), (5.96, 3.58), color="#15616a", lw=1.2)
    _arrow(ax, (5.96, 2.02), (5.96, 1.76), color="#15616a", lw=1.2)

    # Arrows between Column 1 -> Column 2 -> Column 3
    for ay in [4.62, 2.80, 0.98]:
        _arrow(ax, (3.73, ay), (4.09, ay), color="#356870", lw=1.25)
    for ay in [4.70, 3.38, 2.08, 0.78]:
        _arrow(ax, (7.83, ay), (8.19, ay), color="#356870", lw=1.25)

    # Column 3: 4 empirical finding cards
    findings = [
        (4.15, 1.25, "Model Spread by Setting (RQ4)",
         "TrashNet & RealWaste: top-9 within 1.5 pp F1.\nMMoRWaD: 66.4% → 88.7% F1 (+22.3 pp).",
         "#ecfdf5", "#6bb39b", "#0f5132"),
        (2.83, 1.25, "Residual & Composite Gap (RQ3)",
         "High accuracy masks lowest-class recall:\nTrash 88.3% · Misc. 89.3% · Comp. 67.5%.",
         "#fffbeb", "#e2b25c", "#92400e"),
        (1.51, 1.25, "Resolution & Leakage (RQ1, RQ4)",
         "EVA-02 224→448: +0.19 pp (TN) vs. +9.03 pp\n(MMoRWaD). Group CV removes 7.4–89.9% leak.",
         "#f0f7fa", "#7ba7b8", "#155163"),
        (0.20, 1.25, "Asymmetric Domain Shift (RQ5)",
         "RealWaste→TrashNet reaches 86.0% F1;\nclose-up→MMoRWaD drops to 6.6–52.5% F1.",
         "#fef2f2", "#e29595", "#991b1b"),
    ]
    for y, h, title, body, fc, ec, tc in findings:
        _rbox(ax, 8.22, y, 3.70, h, fc=fc, ec=ec, lw=0.90, r=0.10)
        ax.text(8.35, y + h - 0.16, title, fontsize=7.0, weight="bold", color=tc, va="top")
        ax.text(8.35, y + h - 0.46, body, fontsize=5.9, color="#243a40", va="top", linespacing=1.34)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(FIGURE_DIR / "fig_teaser.svg", bbox_inches="tight")
    return _save(fig, "fig_teaser.pdf")


def _fig_study_overview() -> Path:
    """End-to-end WasteSense methodology pipeline and cyclic 5-fold group-CV diagram."""
    fig, ax = plt.subplots(figsize=(7.4, 4.10))
    ax.set(xlim=(0, 12.0), ylim=(0, 6.65))
    ax.axis("off")

    # Top banner title
    ax.text(0.08, 6.42, "(a) End-to-End Leakage-Conscious Evaluation Pipeline", fontsize=9.2, weight="bold", color="#143238")

    # 4 horizontal stage cards
    stages = [
        (0.08, 2.74, "Stage 1 · Integrity Audit",
         "10,579 raw images\n• File & pixel SHA-256\n  (3 TrashNet fixes)\n• pHash + 124 reviews\n• SSCD ≥ 0.60 ∧ DINOv2\n  ≥ 0.84; 721 Item IDs\n→ 10,576 audited imgs",
         "#eaf4f5", "#4c8c94"),
        (3.12, 2.74, "Stage 2 · Group Splitting",
         "Disjoint group assignment\n• Connected components\n  (TrashNet, RealWaste)\n• Physical Item IDs\n  (MMoRWaD)\n• 0.00% group overlap\n• Frozen seed-42 folds",
         "#f2f8f8", "#6da2a9"),
        (6.16, 2.74, "Stage 3 · Matched Training",
         "10 configs · 6 families\n• 150 primary group runs\n• 20-ep immediate full FT\n• AdamW, 2-ep warm-up,\n  cosine decay, BF16\n• Unsmoothed CE loss\n• Val Macro-F1 select",
         "#eaf4f5", "#4c8c94"),
        (9.20, 2.74, "Stage 4 · Multi-Axis Eval",
         "Same-fold diagnostics\n• Macro-F1 & min recall\n• OOF ECE & risk–cov.\n• 60-item A/B review\n• 4-stage RTX 3060\n• Split, seed, resolution\n  & cross-dataset probes",
         "#f2f8f8", "#6da2a9"),
    ]
    for x, w, title, body, fc, ec in stages:
        _rbox(ax, x, 3.68, w, 2.52, fc=fc, ec=ec, lw=0.95, r=0.12)
        _rbox(ax, x, 5.74, w, 0.46, fc="#15616a", ec="#15616a", lw=0.0, r=0.10, zorder=3)
        ax.text(x + w / 2, 5.97, title, ha="center", va="center", fontsize=7.6, weight="bold", color="white", zorder=4)
        ax.text(x + 0.14, 5.58, body, ha="left", va="top", fontsize=6.6, color="#1f3439", linespacing=1.34, zorder=4)

    for x0, x1 in [(2.84, 3.10), (5.88, 6.14), (8.92, 9.18)]:
        _arrow(ax, (x0, 4.94), (x1, 4.94), color="#15616a", lw=1.35)

    # Divider line
    ax.plot([0.08, 11.94], [3.38, 3.38], color="#cdd9dc", lw=0.9)

    # Bottom-left: Group Isolation Visual
    ax.text(0.08, 3.12, "(b) Group Isolation Principle (0% Overlap)", fontsize=8.8, weight="bold", color="#143238")
    _rbox(ax, 0.08, 0.16, 4.65, 2.78, fc="#f9fbfb", ec="#b9cdd2", lw=0.85, r=0.10)

    # Left mini-box: Random split (leaks)
    _rbox(ax, 0.24, 1.58, 4.33, 1.20, fc="#fef2f2", ec="#e4a5a5", lw=0.75, r=0.08)
    ax.text(0.36, 2.66, "Random Image Split (Leaked)", fontsize=6.9, weight="bold", color="#991b1b", va="top")
    ax.text(0.36, 2.38, "Views of one object split across Train & Test\n(7.4% TrashNet · 11.4% RealWaste · 89.9% MMoRWaD)", fontsize=5.6, color="#5c2323", va="top", linespacing=1.24)
    # Visual nodes crossing boundary
    ax.plot([2.52, 2.52], [1.66, 1.98], color="#b91c1c", ls="--", lw=0.9)
    for nx, ny, lbl in [(1.52, 1.82, "v1"), (2.10, 1.82, "v2"), (2.92, 1.82, "v3")]:
        ax.add_patch(Circle((nx, ny), 0.13, fc="#ef4444", ec="#7f1d1d", lw=0.7, zorder=4))
        ax.text(nx, ny, lbl, ha="center", va="center", fontsize=5.8, color="white", weight="bold", zorder=5)
    ax.plot([1.65, 1.97], [1.82, 1.82], color="#991b1b", lw=1.0, zorder=3)
    ax.plot([2.23, 2.79], [1.82, 1.82], color="#991b1b", lw=1.0, ls=":", zorder=3)
    ax.text(0.96, 1.82, "Train", fontsize=6.0, color="#7f1d1d", ha="center", va="center")
    ax.text(3.72, 1.82, "Test (Leak!)", fontsize=6.0, color="#991b1b", weight="bold", ha="center", va="center")

    # Right/bottom mini-box: Group-disjoint split (clean)
    _rbox(ax, 0.24, 0.28, 4.33, 1.18, fc="#ecfdf5", ec="#78bba3", lw=0.75, r=0.08)
    ax.text(0.36, 1.35, "Group-Disjoint Split (0.00% Leak)", fontsize=6.9, weight="bold", color="#0f5132", va="top")
    ax.text(0.36, 1.08, "Entire similarity component or physical item ID\nlocked inside a single fold", fontsize=5.6, color="#194d36", va="top", linespacing=1.22)
    _rbox(ax, 0.78, 0.36, 1.48, 0.36, fc="#d1fae5", ec="#0f766e", lw=0.8, r=0.08, zorder=3)
    for nx, lbl in [(1.04, "v1"), (1.52, "v2"), (2.00, "v3")]:
        ax.add_patch(Circle((nx, 0.54), 0.11, fc="#0f766e", ec="#064e3b", lw=0.7, zorder=4))
        ax.text(nx, 0.54, lbl, ha="center", va="center", fontsize=5.6, color="white", weight="bold", zorder=5)
    ax.plot([2.50, 2.50], [0.36, 0.72], color="#0f766e", ls="-", lw=1.0)
    ax.text(3.48, 0.54, "Unseen Group → Test", fontsize=6.0, color="#0f5132", weight="bold", ha="center", va="center")

    # Bottom-right: Cyclic 5-fold rotation matrix
    ax.text(5.05, 3.12, "(c) Cyclic 5-Fold Stratified Group CV (60% Train / 20% Val / 20% Test)", fontsize=8.8, weight="bold", color="#143238")
    _rbox(ax, 5.05, 0.16, 6.89, 2.78, fc="#f9fbfb", ec="#b9cdd2", lw=0.85, r=0.10)

    # Column headers F0..F4
    col_x0 = 6.18
    col_w = 1.06
    for j in range(5):
        ax.text(col_x0 + j * (col_w + 0.06) + col_w / 2, 2.72, f"Fold $F_{j}$", ha="center", va="center", fontsize=7.3, weight="bold", color="#1f3439")

    roles = [("Train", "#d7e6e8", "#1f3439"), ("Val", "#f8dfa8", "#613f07"), ("Test", "#15616a", "white")]
    for k in range(5):
        ry = 2.18 - k * 0.40
        ax.text(5.60, ry + 0.15, f"Split {k}", ha="center", va="center", fontsize=7.2, weight="bold", color="#203236")
        for j in range(5):
            role_idx = 2 if j == k else (1 if j == (k + 1) % 5 else 0)
            lbl, fc, tc = roles[role_idx]
            rx = col_x0 + j * (col_w + 0.06)
            _rbox(ax, rx, ry, col_w, 0.32, fc=fc, ec="#8aa5ab" if role_idx == 0 else fc, lw=0.5, r=0.06, zorder=3)
            ax.text(rx + col_w / 2, ry + 0.16, lbl, ha="center", va="center", fontsize=6.9, weight="bold" if role_idx == 2 else "normal", color=tc, zorder=4)

    ax.text(8.49, 0.34, "Every audited image is tested & validated once across identical folds (all 10 configs).",
            ha="center", va="center", fontsize=5.8, color="#334c52", style="italic")

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(FIGURE_DIR / "fig_study_overview.svg", bbox_inches="tight")
    return _save(fig, "fig_study_overview.pdf")


def _fig_class_distribution() -> Path:
    fig, axes = plt.subplots(1,3,figsize=(7.2,2.95),layout="constrained")
    for ds, ax in zip(DATASET_ORDER,axes):
        manifest = pd.read_csv(SPLITS_DIR / ds / PRIMARY_REGIME[ds] / "fold_0.csv")
        counts = manifest.label.value_counts()
        for i,(label,n) in enumerate(counts.items()):
            percent = 100*n/len(manifest)
            ax.barh(i,percent,height=.53,color="#317780")
            ax.text(percent+1,i,f"{n:,}",va="center",fontsize=8)
        ax.set(yticks=range(len(counts)),yticklabels=[_cls(x) for x in counts.index],
               xlim=(0,90),xticks=[0,40,80],ylim=(8.6,-.8))
        ax.set_title(_ds(ds),fontsize=10.5)
        ax.set_xlabel("Share (%)")
        ax.tick_params(axis="y",length=0,labelsize=8)
        ax.spines["left"].set_visible(False)
    return _save(fig,"fig_class_distribution.pdf")


def _fig_architecture() -> Path:
    """Landscape vector schematic of the reference EVA-02 Base (448px) encoder and 6-family benchmark interface."""
    fig, ax = plt.subplots(figsize=(7.4, 4.35))
    ax.set(xlim=(0, 12.0), ylim=(0, 7.05))
    ax.axis("off")

    # Section (a) header
    ax.text(0.08, 6.84, "(a) Reference EVA-02 Base (448px) Classification Pipeline", fontsize=9.0, weight="bold", color="#143238")

    # 1. Input image with 14x14 patch lattice
    _rbox(ax, 0.08, 4.35, 1.98, 2.30, fc="#f8fbfb", ec="#9fb6bc", lw=0.85, r=0.10)
    ax.text(1.07, 6.50, "Input & Crop", ha="center", va="top", fontsize=7.6, weight="bold", color="#0f4c5c")
    manifest = pd.read_csv(AUDIT_DIR / "trashnet" / "images.csv")
    sample = REPO_ROOT / manifest.loc[manifest.label == "metal", "path"].iloc[0]
    img = _crop_square(sample, 240)
    ix0, ix1, iy0, iy1 = 0.44, 1.70, 5.04, 6.30
    ax.imshow(img, extent=(ix0, ix1, iy0, iy1), aspect="auto", zorder=3)
    for t in np.linspace(0, ix1 - ix0, 9):
        ax.plot([ix0 + t, ix0 + t], [iy0, iy1], color="white", lw=0.45, alpha=0.85, zorder=4)
        ax.plot([ix0, ix1], [iy0 + t, iy0 + t], color="white", lw=0.45, alpha=0.85, zorder=4)
    ax.add_patch(Rectangle((ix0, iy0), ix1 - ix0, iy1 - iy0, fill=False, ec="#15616a", lw=0.8, zorder=5))
    ax.text(1.07, 4.92, "Resize(512)→Crop(448)\n0.875 ratio · CLIP norm\n448×448×3 RGB", ha="center", va="top", fontsize=6.1, color="#2b4248", linespacing=1.22)

    # 2. Patch Projection & Token Sequence
    _rbox(ax, 2.34, 4.35, 2.15, 2.30, fc="#edf5f6", ec="#5d969e", lw=0.90, r=0.10)
    ax.text(3.415, 6.50, "Patch Embedding", ha="center", va="top", fontsize=7.6, weight="bold", color="#0f4c5c")
    _rbox(ax, 2.48, 5.66, 1.87, 0.56, fc="white", ec="#7eaeb5", lw=0.7, r=0.07, zorder=3)
    ax.text(3.415, 5.94, "14×14 Conv Proj\n588 → 768 dims", ha="center", va="center", fontsize=6.4, color="#1f3439", zorder=4)
    _rbox(ax, 2.48, 4.90, 1.87, 0.58, fc="#d7eaec", ec="#4c8c94", lw=0.7, r=0.07, zorder=3)
    ax.text(3.415, 5.19, "[CLS] + 1,024 Patches\n+ Learned Abs. Pos.", ha="center", va="center", fontsize=6.3, weight="bold", color="#0f4c5c", zorder=4)
    ax.text(3.415, 4.74, "Sequence: 1,025 × 768", ha="center", va="top", fontsize=6.2, color="#2b4248")

    # 3. 12x Transformer Encoder (main stack)
    _rbox(ax, 4.77, 4.35, 2.58, 2.30, fc="#e2f0f2", ec="#15616a", lw=1.15, r=0.10)
    ax.text(6.06, 6.50, "EVA-02 Encoder (×12)", ha="center", va="top", fontsize=7.8, weight="bold", color="#0f4c5c")
    # Stacked mini-blocks visual
    for b_idx, b_lbl in enumerate(["Block 1", "Block 2", "...", "Block 12"]):
        bx = 4.93 + b_idx * 0.58
        is_dots = b_lbl == "..."
        if is_dots:
            ax.text(bx + 0.24, 5.68, "···", ha="center", va="center", fontsize=11, weight="bold", color="#15616a", zorder=4)
        else:
            _rbox(ax, bx, 5.20, 0.50, 0.96, fc="#15616a" if b_idx == 3 else "#317780", ec="#0f4c5c", lw=0.6, r=0.06, zorder=3)
            ax.text(bx + 0.25, 5.68, b_lbl.replace(" ", "\n"), ha="center", va="center", fontsize=5.8, color="white", weight="bold", zorder=4)
    ax.text(6.06, 5.02, "12 Pre-LN Transformer Blocks\n12 heads (d_k = 64) · 2D RoPE\nSwiGLU MLP · 86.35M params",
            ha="center", va="top", fontsize=6.2, color="#1f3439", linespacing=1.26)

    # 4. Spatial Pooling & LayerNorm
    _rbox(ax, 7.63, 4.35, 1.88, 2.30, fc="#edf5f6", ec="#5d969e", lw=0.90, r=0.10)
    ax.text(8.57, 6.50, "Pooling & Norm", ha="center", va="top", fontsize=7.6, weight="bold", color="#0f4c5c")
    _rbox(ax, 7.77, 5.56, 1.60, 0.66, fc="white", ec="#7eaeb5", lw=0.7, r=0.07, zorder=3)
    ax.text(8.57, 5.89, "Global Mean Pool\n1,024 patch tokens\n(excl. [CLS])", ha="center", va="center", fontsize=6.1, color="#1f3439", zorder=4)
    _rbox(ax, 7.77, 4.92, 1.60, 0.44, fc="#d7eaec", ec="#4c8c94", lw=0.7, r=0.07, zorder=3)
    ax.text(8.57, 5.14, "LayerNorm (768-d)", ha="center", va="center", fontsize=6.3, weight="bold", color="#0f4c5c", zorder=4)
    ax.text(8.57, 4.74, "Image repr. h ∈ R⁷⁶⁸", ha="center", va="top", fontsize=6.1, color="#2b4248")

    # 5. Task-Specific Linear Head & Output
    _rbox(ax, 9.79, 4.35, 2.13, 2.30, fc="#f8fbfb", ec="#15616a", lw=1.0, r=0.10)
    ax.text(10.855, 6.50, "Dataset Head", ha="center", va="top", fontsize=7.6, weight="bold", color="#0f4c5c")
    _rbox(ax, 9.93, 5.72, 1.85, 0.50, fc="#15616a", ec="#15616a", lw=0.6, r=0.07, zorder=3)
    ax.text(10.855, 5.97, "Linear (768 → K)\n+ Softmax Probabilities", ha="center", va="center", fontsize=5.8, color="white", weight="bold", zorder=4)
    _rbox(ax, 9.93, 4.54, 1.85, 1.02, fc="#ecfdf5", ec="#78bba3", lw=0.65, r=0.07, zorder=3)
    ax.text(10.855, 5.05, "TrashNet: K = 6\nRealWaste: K = 9\nMMoRWaD: K = 5\n(Independent heads)",
            ha="center", va="center", fontsize=6.1, color="#0f5132", linespacing=1.28, zorder=4)

    # Top-tier flow arrows
    for x0, x1 in [(2.08, 2.32), (4.51, 4.75), (7.37, 7.61), (9.53, 9.77)]:
        _arrow(ax, (x0, 5.55), (x1, 5.55), color="#15616a", lw=1.35)

    # Section (b): Zoom-in Transformer Block detail
    _rbox(ax, 0.08, 2.15, 11.84, 1.86, fc="#f6fafa", ec="#6ea3aa", lw=0.95, ls="--", r=0.10)
    ax.text(0.24, 3.86, "(b) Internal Pre-LN Transformer Block (Repeated ×12)", fontsize=8.0, weight="bold", color="#0f4c5c", va="top")
    # Dashed connector from Encoder box down to zoom box
    ax.plot([5.10, 4.40], [4.35, 4.01], color="#6ea3aa", ls=":", lw=0.95)
    ax.plot([7.02, 7.72], [4.35, 4.01], color="#6ea3aa", ls=":", lw=0.95)

    # Inside block diagram: T_in -> LN -> MHA+2D RoPE -> (+) -> LN -> SwiGLU+SubLN -> (+) -> T_out
    by = 2.66
    bh = 0.68
    nodes = [
        (0.28, 1.25, "Tokens\n1,025×768", "#e2eeee", "#4c8c94", "#143238"),
        (1.86, 1.00, "LayerNorm\n(Pre-LN)", "#fef3c7", "#d97706", "#78350f"),
        (3.18, 2.18, "Multi-Head Self-Attention\n12 heads · $d_k$=64 · 2D RoPE", "#d8ecf0", "#15616a", "#0f4c5c"),
        (6.46, 1.00, "LayerNorm\n(Pre-LN)", "#fef3c7", "#d97706", "#78350f"),
        (7.78, 2.14, "SwiGLU Feed-Forward\nwith Intermediate Sub-LN", "#e2f3ea", "#0f766e", "#064e3b"),
        (10.82, 0.94, "Output\n1,025×768", "#e2eeee", "#4c8c94", "#143238"),
    ]
    for nx, nw, ntxt, nfc, nec, ntc in nodes:
        _rbox(ax, nx, by, nw, bh, fc=nfc, ec=nec, lw=0.85, r=0.08, zorder=3)
        ax.text(nx + nw / 2, by + bh / 2, ntxt, ha="center", va="center", fontsize=5.8, weight="bold", color=ntc, zorder=4)

    # Residual addition circles (+)
    add1_x, add2_x = 5.88, 10.36
    mid_y = by + bh / 2
    for ax_c in (add1_x, add2_x):
        ax.add_patch(Circle((ax_c, mid_y), 0.17, fc="white", ec="#15616a", lw=1.1, zorder=4))
        ax.text(ax_c, mid_y, "+", ha="center", va="center", fontsize=10, weight="bold", color="#15616a", zorder=5)

    # Horizontal arrows inside block
    for p0, p1 in [
        ((1.54, mid_y), (1.84, mid_y)),
        ((2.88, mid_y), (3.16, mid_y)),
        ((5.38, mid_y), (5.70, mid_y)),
        ((6.06, mid_y), (6.44, mid_y)),
        ((7.48, mid_y), (7.76, mid_y)),
        ((9.94, mid_y), (10.18, mid_y)),
        ((10.54, mid_y), (10.80, mid_y)),
    ]:
        _arrow(ax, p0, p1, color="#25545c", lw=1.15)

    # Residual skip connections (clean orthogonal arcs below boxes)
    skip_y = 2.34
    ax.plot([1.68, 1.68, add1_x, add1_x], [mid_y, skip_y, skip_y, mid_y - 0.17], color="#4c8c94", lw=1.0, zorder=3)
    ax.plot([6.24, 6.24, add2_x, add2_x], [mid_y, skip_y, skip_y, mid_y - 0.17], color="#4c8c94", lw=1.0, zorder=3)
    ax.text(3.78, 2.22, "Residual skip", ha="center", va="center", fontsize=5.8, color="#3a6a72", style="italic")
    ax.text(8.30, 2.22, "Residual skip", ha="center", va="center", fontsize=5.8, color="#3a6a72", style="italic")

    # Section (c): Multi-Backbone Benchmark Strip (6 families sharing same interface)
    ax.text(0.08, 1.88, "(c) Controlled Multi-Backbone Benchmark Interface (6 Pretrained Families · 10 Configurations · Identical Splits & Heads)",
            fontsize=8.2, weight="bold", color="#143238")
    fams = [
        ("MobileNetV4-Conv-M", "Compact CNN · 256px\n8.4M · ImageNet", "#f1f5f9", "#64748b"),
        ("ConvNeXt V2-Base", "FCMAE CNN · 224/384px\n87.7M · IN-22K→1K", "#fef9eb", "#b45309"),
        ("ViT-B/16", "Standard ViT · 224px\n85.8M · AugReg 21K", "#f5f3ff", "#6d28d9"),
        ("DINOv3-Base", "Self-Sup. ViT · 256px\n85.7M · LVD-1689M", "#ecfdf5", "#047857"),
        ("SigLIP 2-Base", "VLM ViT · 256/384/512\n92.9–93.5M · WebLI", "#eff6ff", "#1d4ed8"),
        ("EVA-02 Base (Ref.)", "MIM ViT · 224/448px\n85.8–86.4M · EVA-CLIP", "#e2f0f2", "#15616a"),
    ]
    fw = 1.87
    gap = 0.12
    for idx, (fname, fsub, ffc, fec) in enumerate(fams):
        fx = 0.08 + idx * (fw + gap)
        _rbox(ax, fx, 0.24, fw, 1.44, fc=ffc, ec=fec, lw=1.15 if idx == 5 else 0.85, r=0.09)
        ax.text(fx + fw / 2, 1.48, fname, ha="center", va="top", fontsize=6.1, weight="bold", color=fec)
        ax.text(fx + fw / 2, 1.06, fsub, ha="center", va="top", fontsize=5.5, color="#243a40", linespacing=1.32)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(FIGURE_DIR / "fig_architecture.svg", bbox_inches="tight")
    return _save(fig, "fig_architecture.pdf")


def _fig_pareto() -> Path:
    summary = _summary_df()
    profiles = _profile_lookup()
    fig, axes = plt.subplots(1,3,figsize=(7.2,3.1),sharex=True,sharey=True)
    for ax, ds in zip(axes, DATASET_ORDER):
        rows = summary[(summary.dataset == ds) & (summary.regime == PRIMARY_REGIME[ds])
                       & summary.run_name.isin(MODEL_ORDER)]
        points = []
        for row in rows.itertuples():
            latency = profiles[(row.model_key,int(row.img_size))]["total_end_to_end"]["median_ms"]
            score = row.macro_f1_mean
            family = _family_of(row.run_name)
            colour, marker = FAMILY_STYLE[family]
            ax.scatter(latency, score, marker=marker, s=32, c=colour, edgecolors="white",linewidth=.35,zorder=3)
            points.append((latency,score))
        best = -np.inf
        frontier = []
        for latency, score in sorted(points):
            if score > best:
                frontier.append((latency, score))
                best = score
        ax.plot(*zip(*frontier), color="#687b80", linestyle=":", lw=1.25)
        ax.set_title(_ds(ds),fontsize=10.5)
        ax.grid(axis="y",alpha=.55)
        ax.set(xlim=(65,104),ylim=(63,99),xticks=[70,80,90,100],yticks=[65,75,85,95])
    axes[0].set_ylabel("Mean macro-F1 (%)")
    handles = [Line2D([],[],marker=m,color=c,lw=0,label=f) for f,(c,m) in FAMILY_STYLE.items()]
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,fontsize=8,columnspacing=1.3)
    fig.text(.54,.235,"Median single-image latency (ms)",ha="center",fontsize=9)
    fig.subplots_adjust(left=.095,right=.985,top=.88,bottom=.39,wspace=.12)
    return _save(fig,"fig_pareto.pdf")


def _fig_split_consistency() -> Path:
    runs = ["mobilenetv4_full_ft_r256_s42", "convnextv2_base_384_full_ft_r384_s42",
            "dinov3_base_full_ft_r256_s42", PRIMARY_RUN, "siglip2_base_512_full_ft_r512_s42"]
    fig, axes = plt.subplots(1,3,figsize=(7.15,2.9),sharex=True,sharey=True)
    for ax,ds in zip(axes,DATASET_ORDER):
        def fold_f1(run):
            return np.array([100*m["macro_f1"] for m in _fold_metrics(ds, PRIMARY_REGIME[ds], run)])
        baseline = fold_f1("vit_b16_full_ft_r224_s42")
        ax.axvline(0,c="#6f8186",lw=.9)
        for i,run in enumerate(runs):
            diff = fold_f1(run)-baseline
            ax.scatter(diff,i+np.linspace(-.17,.17,5),s=14,c="#a6c3c7",zorder=2)
            ax.errorbar(diff.mean(),i,xerr=diff.std(ddof=1),fmt="D",ms=4,
                        color="#153e48",capsize=3,lw=1.2,zorder=3)
        ax.set_title(_ds(ds),fontsize=10)
        ax.set(yticks=range(len(runs)),yticklabels=[RUN_SHORT[r] for r in runs])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",alpha=.5)
    axes[0].invert_yaxis()
    fig.supxlabel("Macro-F1 difference from ViT-B/16 at 224 px (percentage points)",fontsize=9)
    fig.subplots_adjust(left=.19,right=.985,bottom=.23,top=.89,wspace=.14)
    return _save(fig,"fig_split_consistency.pdf")


def _fig_training_curves(metric_kind: str) -> Path | None:
    """Figs. 7 & 8: 5-fold mean ± sample SD shaded curves for accuracy and unsmoothed common CE loss (#62)."""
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

        ax.plot(ep, tr_m, color="#0072B2", lw=1.8, label="Train (eval mode)")
        ax.fill_between(ep, tr_m - tr_sd, tr_m + tr_sd, color="#0072B2", alpha=0.18)
        ax.plot(ep, va_m, color="#D55E00", lw=1.8, label="Validation")
        ax.fill_between(ep, va_m - va_sd, va_m + va_sd, color="#D55E00", alpha=0.18)
        ax.axvline(2.0, color="#64748B", lw=1.0, ls="--")

        ax.set_xlim(1, 20)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Epoch")
        ax.set_title(_ds(ds))
        ax.grid(alpha=0.28)

    if metric_kind == "acc":
        axes[0].set_ylabel("Accuracy (%)")
        out_name = "fig_accuracy_curves.pdf"
    else:
        axes[0].set_ylabel("Cross-entropy")
        out_name = "fig_loss_curves.pdf"

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=9.2)

    plt.subplots_adjust(wspace=0.28, top=0.74, bottom=0.20)
    return _save(fig, out_name)



def _fig_confusions() -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(6.65, 7.65),
                             gridspec_kw={"height_ratios": [6, 9, 5]}, layout="constrained")
    for ax, ds in zip(axes, DATASET_ORDER):
        folds = _fold_metrics(ds, PRIMARY_REGIME[ds], PRIMARY_RUN)
        labels = folds[0]["classes"]
        matrix = np.sum([m["confusion_matrix"] for m in folds], axis=0)
        support = matrix.sum(axis=1)
        pct = 100 * matrix / support[:, None]
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_title(_ds(ds), fontsize=10.5, loc="left")
        ax.set_yticks(range(len(labels)), [f"{i+1}  {_cls(c)} ({n:,})"
                                           for i, (c, n) in enumerate(zip(labels, support))])
        ax.set_xticks(range(len(labels)), range(1, len(labels)+1))
        ax.tick_params(length=0, labelsize=8)
        for i, j in np.ndindex(matrix.shape):
            if pct[i, j] >= .5:
                ax.text(j, i, f"{pct[i,j]:.1f}", ha="center", va="center", fontsize=8.5,
                        color="white" if pct[i,j] >= 55 else "#18323d")
    return _save(fig, "fig_confusions.pdf")


def _fig_reliability() -> Path:
    data = json.loads((RESULTS_DIR / "summary" / "calibration_and_risk_coverage.json").read_text(encoding="utf-8"))
    fig, (reliability, risk) = plt.subplots(1, 2, figsize=(7.15, 3.1))
    reliability.plot([0, 100], [0, 100], color="#85949b", ls="--", lw=1)
    for ds, colour, marker in zip(DATASET_ORDER, ["#206d78", "#bc5d2b", "#54477d"], ["o", "s", "^"]):
        entry = data[f"{ds}/{PRIMARY_REGIME[ds]}/{PRIMARY_RUN}"]
        bins = [b for b in entry["reliability_bins"] if b["count"]]
        x = [100*b["avg_conf"] for b in bins]
        y = [100*b["accuracy"] for b in bins]
        sizes = [12+50*np.sqrt(b["count"]/entry["n_oof"]) for b in bins]
        reliability.plot(x, y, color=colour, lw=.9)
        reliability.scatter(x, y, color=colour, s=sizes, marker=marker)
        curve = entry["risk_coverage"]
        risk.plot([100*r["coverage"] for r in curve], [100*r["risk_error_rate"] for r in curve],
                  marker=marker, ms=3.5, color=colour, label=_ds(ds))
    reliability.set(xlim=(0, 102), ylim=(0, 104), xlabel="Mean confidence (%)",
                    ylabel="Observed accuracy (%)", title="Reliability")
    risk.set(xlabel="Predictions retained (%)", ylabel="Error among retained (%)",
             title="Selective prediction", ylim=(0, None))
    for ax in (reliability, risk):
        ax.grid(axis="y", alpha=.45)
    handles, labels = risk.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.09, right=.98, top=.87, bottom=.32, wspace=.40)
    return _save(fig, "fig_reliability.pdf")


def _fig_qualitative(extra_routes: bool = False) -> Path:
    routes = [("trash","plastic"),("Miscellaneous Trash","Plastic"),("composite","plastic")]
    datasets = DATASET_ORDER
    filename = "fig_qualitative.pdf"
    if extra_routes:
        datasets = ["trashnet", "trashnet"]
        routes = [("trash", "metal"), ("trash", "paper")]
        filename = "fig_trash_routes.pdf"
    fig, axes = plt.subplots(2, len(routes), figsize=(2.38*len(routes),4.6))
    for col,(ds,(truth,prediction)) in enumerate(zip(datasets,routes)):
        folder = RESULTS_DIR / ds / PRIMARY_REGIME[ds] / PRIMARY_RUN
        records = pd.concat([pd.read_csv(folder / f"fold_{f}" / "test_predictions.csv").assign(fold=f)
                             for f in range(5)],ignore_index=True)
        ranked = records.sort_values(["confidence","sample_idx"],ascending=[False,True])
        error = ranked[(ranked.true_label==truth) & (ranked.pred_label==prediction)].iloc[0]
        control = ranked[(ranked.fold==error.fold) & (ranked.true_label==prediction)
                         & (ranked.pred_label==prediction)].iloc[0]
        for j, rec in enumerate([error, control]):
            ax = axes[j,col]
            with Image.open(REPO_ROOT / rec.path) as im:
                im = im.convert("RGB")
                im.thumbnail((600,440), Image.Resampling.LANCZOS)
                ax.imshow(im)
            ax.axis("off")
            heading = f"Trash to {_cls(prediction)}" if extra_routes else _ds(ds)
            ax.set_title(heading if j==0 else "",fontsize=11,pad=4)
            status = "Error" if j==0 else "Correct"
            ax.text(.5,-.07,f"{status} \u00b7 True {_cls(rec.true_label)}",transform=ax.transAxes,
                    ha="center",va="top",fontsize=9,weight="bold")
            ax.text(.5,-.25,f"Pred. {_cls(rec.pred_label)} ({100*rec.confidence:.1f}%)",
                    transform=ax.transAxes,ha="center",va="top",fontsize=9)
            ax.text(.5,-.43,f"Fold {rec.fold} \u00b7 ID {rec.sample_idx}",transform=ax.transAxes,
                    ha="center",va="top",fontsize=8,color="#40545a")
    fig.subplots_adjust(top=.90,bottom=.19,hspace=.94,wspace=.16)
    return _save(fig, filename)


def _fig_crossdataset() -> Path:
    df = pd.read_csv(RESULTS_DIR / "cross_dataset" / "summary.csv")
    fig, axes = plt.subplots(1,3,figsize=(7.2,3.1),sharex=True,sharey=True)
    for ax,(a,b) in zip(axes,[("realwaste","trashnet"),("mmorwad","trashnet"),("mmorwad","realwaste")]):
        for i,m in enumerate(CROSS_MODELS):
            sub = df[df.model_key==m].set_index(["source_dataset","target_dataset"])
            out = 100*sub.loc[(a,b),"masked_macro_f1"]
            back = 100*sub.loc[(b,a),"masked_macro_f1"]
            ax.plot([out,back],[i,i],c="#aecccf",lw=2)
            ax.scatter(out,i,color="#16656a",s=30,zorder=3)
            ax.scatter(back,i,edgecolor="#253b4a",facecolor="white",s=30,zorder=3)
        ax.set_title(f"{_ds(a)} \u2192 {_ds(b)}",fontsize=9)
        ax.set(xlim=(0,100),xticks=[0,25,50,75,100],yticks=range(len(CROSS_MODELS)),
               yticklabels=[RUN_SHORT[MODEL_KEY_TO_RUN[m]] for m in CROSS_MODELS])
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x",alpha=.45)
    axes[0].invert_yaxis()
    fig.text(.59,.205,"Masked macro-F1 (%)",ha="center",fontsize=9)
    handles = [Line2D([],[],ls="",marker="o",mfc=c,mec=e,label=l) for c,e,l in
               [("#16656a","#16656a","Direction in panel title"),("white","#253b4a","Reverse direction")]]
    fig.legend(handles=handles,loc="lower center",ncol=2,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.19,right=.98,bottom=.38,top=.88,wspace=.15)
    return _save(fig,"fig_crossdataset.pdf")


def build_figures() -> list[Path]:
    apply_pub_style()
    ensure_dirs()
    written: list[Path] = []
    builders = [
        _fig_teaser,
        _build_fig_dataset_rep,
        _fig_study_overview,
        _fig_class_distribution,
        _fig_architecture,
        _fig_pareto,
        _fig_split_consistency,
        lambda: _fig_training_curves("acc"),
        lambda: _fig_training_curves("loss"),
        _fig_confusions,
        _fig_reliability,
        _fig_qualitative,
        lambda: _fig_qualitative(extra_routes=True),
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
