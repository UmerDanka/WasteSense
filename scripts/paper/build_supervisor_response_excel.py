"""Build a clean, concise Excel workbook summarizing all 26 supervisor review comments.

Reads all 26 comments directly from ``Paper/Supervisor Review.docx`` and exports
``Paper/Supervisor_Comments_Response_Matrix.xlsx`` with two sheets:
- ``Overview``: high-level status counts and manuscript-area breakdown.
- ``Supervisor_Comments``: compact 6-column table (Comment ID, Section & Component,
  Original Supervisor Comment, Status, How Addressed, Revised Paper Location).
"""

from __future__ import annotations

import math
import zipfile
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


REPO_ROOT = Path(__file__).resolve().parents[2]
DOCX_PATH = REPO_ROOT / "Paper" / "Supervisor Review.docx"
OUTPUT_XLSX = REPO_ROOT / "Paper" / "Supervisor_Comments_Response_Matrix.xlsx"

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

NAVY = "1B365D"
SLATE = "334155"
SUBHEADER_BG = "E8EEF5"
ZEBRA_BG = "F8FAFC"
WHITE = "FFFFFF"
GREEN_BG = "DCFCE7"
GREEN_FG = "166534"
AMBER_BG = "FEF3C7"
AMBER_FG = "92400E"
BORDER_HEX = "CBD5E1"


def extract_docx_comments(docx_path: Path) -> list[dict[str, str]]:
    """Extract all comments and document anchors from Supervisor Review.docx."""
    with zipfile.ZipFile(docx_path) as zf:
        comments_xml = ET.fromstring(zf.read("word/comments.xml"))
        doc_xml = ET.fromstring(zf.read("word/document.xml"))

    doc_texts: dict[str, list[str]] = {}
    active_ids: set[str] = set()
    for elem in doc_xml.iter():
        if elem.tag == f"{W_NS}commentRangeStart":
            cid = elem.attrib.get(f"{W_NS}id", "")
            active_ids.add(cid)
            doc_texts.setdefault(cid, [])
        elif elem.tag == f"{W_NS}commentRangeEnd":
            cid = elem.attrib.get(f"{W_NS}id", "")
            active_ids.discard(cid)
        elif elem.tag == f"{W_NS}t" and elem.text:
            for cid in active_ids:
                doc_texts[cid].append(elem.text)

    records: list[dict[str, str]] = []
    for comm in comments_xml.findall(f"{W_NS}comment"):
        cid = comm.attrib.get(f"{W_NS}id", "")
        comment_text = "".join(t.text for t in comm.iter(f"{W_NS}t") if t.text).strip()
        anchor = "".join(doc_texts.get(cid, [])).strip()
        records.append({"id": cid, "anchor": anchor, "comment": comment_text})
    return records


RESOLUTIONS: dict[str, dict[str, str]] = {
    "0": {
        "sec_comp": "Title — Study Framing",
        "status": "Fully Addressed",
        "summary": (
            "Adopted a clear, direct title aligned with supervisor scope across all 3 datasets: "
            "'WasteSense: Benchmarking Pretrained Vision Backbones for Waste Image "
            "Classification Across Three Datasets'."
        ),
        "paper_loc": "Title page",
    },
    "1": {
        "sec_comp": "Abstract — Uncertainty & Claims",
        "status": "Fully Addressed",
        "summary": (
            "Framed random-split leakage and residual recall deficits, defined 5-fold mean +- "
            "sample SD at fixed seed 42, kept Trash/Composite failure counts prominent (16/137 "
            "missed Trash on EVA-02@448), and separated RTX 3060 timings from external EVA-CLIP accuracy."
        ),
        "paper_loc": "Abstract",
    },
    "3": {
        "sec_comp": "Sec. I — Intro, Routing & RQs",
        "status": "Fully Addressed",
        "summary": (
            "Added optical-sorter routing stakes (Plastic vs. Trash contamination/loss), paired "
            "it with a clean sorting-system visual (Fig. 1), defined the 4-part benchmark "
            "contribution, trimmed excess intro citations, and closed with 5 answerable RQs."
        ),
        "paper_loc": "Sec. I, Fig. 1",
    },
    "4": {
        "sec_comp": "Sec. I — Paper Organisation",
        "status": "Fully Addressed",
        "summary": (
            "Added a concise 'Paper organisation' paragraph at the end of Section I "
            "summarizing Sections II through VI."
        ),
        "paper_loc": "Sec. I (end)",
    },
    "6": {
        "sec_comp": "Sec. II — Literature Gap",
        "status": "Fully Addressed",
        "summary": (
            "Anchored the research gap directly against Qohhar et al. [5] (duplicate screening), "
            "Alsadhan [33] / Alkilinc et al. [3] (ViT & 5-fold CV), and Funk et al. [4], [43] "
            "(frozen 8B/18B EVA-CLIP), detailing exact controlled comparisons in Sec. II-F."
        ),
        "paper_loc": "Sec. II-B to II-F",
    },
    "12": {
        "sec_comp": "Sec. II-D — Dataset Table (Table I)",
        "status": "Fully Addressed",
        "summary": (
            "Expanded Table I with source/DOI provenance, capture setting & grouping basis, "
            "class counts, raw vs. audited totals (10,579 -> 10,576), fold test sizes, and "
            "smallest-class support (Trash 137, Textile Trash 318, Glass 155)."
        ),
        "paper_loc": "Sec. II-D, Table I",
    },
    "13": {
        "sec_comp": "Sec. II-D — Sample Montage (Fig. 2)",
        "status": "Fully Addressed",
        "summary": (
            "Upgraded Fig. 2 to a tight 3x5 domain montage (studio, landfill, RVM) covering "
            "Glass, Metal, Paper/Cardboard, Plastic, and Residual/Composite with crisp readable "
            "labels and compressed JPEG export (~2.95 MB total PDF)."
        ),
        "paper_loc": "Sec. II-D, Fig. 2",
    },
    "19": {
        "sec_comp": "Sec. II-F — Literature Table (Table II)",
        "status": "Fully Addressed",
        "summary": (
            "Rebuilt Table II around methodology rather than unaligned accuracies: Model & "
            "Adaptation, Datasets & Partition Design, Duplicate Handling, and Evaluated-Model "
            "Timing, marking missing items explicitly as 'Unreported'."
        ),
        "paper_loc": "Sec. II-F, Table II",
    },
    "21": {
        "sec_comp": "Sec. III — Methodology & Protocols",
        "status": "Fully Addressed",
        "summary": (
            "Implemented 3-stage duplicate audit & group CV (Tables III-IV, Figs. 4-6), "
            "3-seed Fold-0 vs. 5-fold variance separation (Table XI), exact transforms without "
            "initial square resize (Sec. III-C), timm commit SHAs & unsmoothed CE loss (Table V, "
            "Eq. 4), and per-stage RTX 3060 profiling (Sec. III-F, Table X). Schedule & 5-/9-class "
            "head nuances are scoped transparently in Sec. V-D."
        ),
        "paper_loc": "Sec. III-A to III-G, Tables III-V, X-XI",
    },
    "23": {
        "sec_comp": "Sec. III-B — Split Integrity Audit",
        "status": "Fully Addressed",
        "summary": (
            "Resolved 3 TrashNet exact-copy conflicts, reviewed 110 within-dataset + 14 cross-"
            "dataset pairs, isolated SSCD>=0.60 & DINOv2>=0.84 components on TrashNet/RealWaste, "
            "validated 721 physical item IDs on MMoRWaD (0.00% overlap), and stated remaining "
            "undetected-cluster bounds in Sec. V-B."
        ),
        "paper_loc": "Sec. III-B, Tables III-IV, Figs. 4, 6",
    },
    "24": {
        "sec_comp": "Sec. III-B — Audited Class Counts (Fig. 5)",
        "status": "Fully Addressed",
        "summary": (
            "Placed Fig. 5 right after the integrity audit showing actual audited image counts "
            "(2,524 TrashNet from 2,527 raw; 4,752 RealWaste; 3,300 MMoRWaD) with residual/"
            "composite bottleneck classes highlighted in red; moved totals/fold sizes to Table I."
        ),
        "paper_loc": "Sec. III-B, Fig. 5, Table I",
    },
    "29": {
        "sec_comp": "Sec. III — Vector Methodology & Arch. Figs.",
        "status": "Fully Addressed",
        "summary": (
            "Replaced the dense single figure with clean vector diagrams (PDF + SVG): crisp "
            "5-step overview (Fig. 3), dual-embedding audit flow (Fig. 4), dedicated group-CV "
            "schematic (Fig. 6), and pure visual CNN vs. ViT diagram (Fig. 7)."
        ),
        "paper_loc": "Sec. III, Figs. 3, 4, 6, 7",
    },
    "50": {
        "sec_comp": "Sec. IV-A — Literature vs. Benchmark Tables",
        "status": "Fully Addressed",
        "summary": (
            "Separated historical published accuracies (Table VI, no local timings) from our "
            "controlled 10-model benchmark on identical folds (Table VII) and RTX 3060 timings "
            "(Table X), plus direct historical vs. revised protocol contrast (Table S7)."
        ),
        "paper_loc": "Sec. IV-A, Tables VI, VII, X, S7",
    },
    "53": {
        "sec_comp": "Sec. IV-B — Weakest-Class Promotion",
        "status": "Fully Addressed",
        "summary": (
            "Added fold-wise Min Rec. to Table VII and promoted weakest-class recall, F1, fold "
            "support (27-28 TrashNet, 99 RealWaste, 40-42 MMoRWaD), and top confusion route into "
            "streamlined 6-column Table VIII (full 20-class stats in Table S4)."
        ),
        "paper_loc": "Sec. IV-B, Tables VII, VIII, S4",
    },
    "55": {
        "sec_comp": "Sec. IV-A/D — Matched Baselines & Profiling",
        "status": "Explicitly Scoped",
        "summary": (
            "Trained compact CNN (MobileNetV4), modernized CNN (ConvNeXt V2), conventional ViT "
            "(ViT-B/16), DINOv3, SigLIP 2, and EVA-02 on identical audited folds (Table VII) and "
            "profiled matching architectures/resolutions/transforms on RTX 3060 (Table X, Figs. 13-14). "
            "Scoped boundary: profiler used 6-class heads rather than timing saved 5-/9-class checkpoints."
        ),
        "paper_loc": "Sec. III-F, IV-A/D, V-D, Tables VII, X, Figs. 13-14",
    },
    "56": {
        "sec_comp": "Sec. III-C — Training & Checkpoint Rule",
        "status": "Fully Addressed",
        "summary": (
            "Replaced the earlier 2-stage setup with uniform 20-epoch immediate full fine-tuning "
            "(global epoch 1-20), documented deterministic Val Macro-F1 / Val Loss / earliest-epoch "
            "selection (Algorithm 1, Table S2), and updated curve interpretations accordingly."
        ),
        "paper_loc": "Sec. III-C, Alg. 1, Table S2",
    },
    "57": {
        "sec_comp": "Sec. IV-B — Metrics, Qualitative & Calibration",
        "status": "Fully Addressed",
        "summary": (
            "Focused Tables VII-VIII on Accuracy, Macro-F1, and Min Recall (kappa/MCC moved to "
            "Table S3), built a 3x4 traceable qualitative panel from saved OOF predictions with "
            "fold & sample IDs (Fig. 10), and added pooled reliability + AURC curves (Fig. 11)."
        ),
        "paper_loc": "Sec. IV-B, Figs. 10-11, Table S3",
    },
    "58": {
        "sec_comp": "Sec. IV-A — Paired Fold Differences (Fig. 8)",
        "status": "Fully Addressed",
        "summary": (
            "Built Fig. 8 plotting paired fold-by-fold macro-F1 differences vs. ViT-B/16@224 on "
            "identical test folds, retaining all 5 individual fold markers and labeling 5-fold "
            "mean +- sample SD (complete fold scores in Table S1)."
        ),
        "paper_loc": "Sec. IV-A, Fig. 8, Table S1",
    },
    "62": {
        "sec_comp": "Sec. III-C & Supp. — Loss & Curve Readability",
        "status": "Fully Addressed",
        "summary": (
            "Logged deterministic evaluation-mode training and validation cross-entropy losses "
            "under uniform unsmoothed CE (epsilon=0, Eq. 4), retained the 2-epoch warmup marker, "
            "and clearly labeled +-1 sample SD bands across Figs. S1-S2."
        ),
        "paper_loc": "Sec. III-C, Figs. S1, S2",
    },
    "65": {
        "sec_comp": "Sec. III-C & V-D — Schedule Ablation",
        "status": "Explicitly Scoped",
        "summary": (
            "Replaced the ad-hoc staged schedule with uniform 20-epoch immediate fine-tuning "
            "(Table S7 contrasts earlier vs. revised protocols). Budget-matched frozen-head and "
            "staged warm-up arms on the group-CV splits remain open and are scoped in Sec. V-D."
        ),
        "paper_loc": "Sec. III-C, Sec. V-D, Table S7",
    },
    "66": {
        "sec_comp": "Sec. IV-C — Zero-Shot Cross-Dataset Transfer",
        "status": "Fully Addressed",
        "summary": (
            "Executed 36 directed zero-shot transfers across Fold-0 checkpoints of 6 models "
            "over all 6 dataset pairs (5 shared TrashNet<->RealWaste classes; 4 canonical classes "
            "for MMoRWaD), reporting masked/unmasked macro-F1 and per-class recalls."
        ),
        "paper_loc": "Sec. III-E, IV-C, Table IX, S8, Fig. 12",
    },
    "70": {
        "sec_comp": "Sec. IV-B — Confusion Matrices & Routes",
        "status": "Fully Addressed",
        "summary": (
            "Built crisply aligned vertically stacked confusion matrices with class supports and "
            "grid borders (Fig. 9 for leaders, Fig. S3 for EVA-02@448) plus Table S5 ranking "
            "top-5 directed off-diagonal error routes with denominators."
        ),
        "paper_loc": "Sec. IV-B, Fig. 9, Fig. S3, Table S5",
    },
    "78": {
        "sec_comp": "Sec. IV-B & V-C — Human Error Audit",
        "status": "Fully Addressed",
        "summary": (
            "Framed domain explanations strictly as hypotheses and conducted a blinded 2-annotator "
            "audit of 60 high-confidence/frequent EVA-02@448 errors (43.3% agreement, kappa=0.19) "
            "separating label issues, mixed materials, visual ambiguity, and clear errors."
        ),
        "paper_loc": "Sec. III-G, IV-B, V-B-C",
    },
    "80": {
        "sec_comp": "Sec. IV-B — Traceable Image Grid (Fig. 10)",
        "status": "Fully Addressed",
        "summary": (
            "Expanded Fig. 10 into a crisp 3x4 vector-labeled panel (6 high-confidence errors "
            "paired with 6 matched same-fold correct controls) showing confidence, fold ID, sample "
            "ID, and 4-sided red/green borders directly from saved OOF predictions."
        ),
        "paper_loc": "Sec. IV-B, Fig. 10, Table S5",
    },
    "82": {
        "sec_comp": "Sec. IV-D/E — Pareto & Sensitivity Exhibits",
        "status": "Fully Addressed",
        "summary": (
            "Added stage/batch breakdown Fig. 13, Pareto-focused Fig. 14 (macro-F1 vs. RTX 3060 "
            "median latency labeling frontier configs only), 3-panel zero-dash Table XI (leakage, "
            "3-seed variance, resolution upgrades), and 2x3 Macro-F1 & Min-Recall resolution Fig. 15."
        ),
        "paper_loc": "Sec. IV-D-E, Table XI, S6, Figs. 13-15",
    },
    "89": {
        "sec_comp": "Sec. VI — Conclusions & Reproducibility",
        "status": "Fully Addressed",
        "summary": (
            "Scoped Section VI strictly to audited datasets, group-CV protocols, and measured "
            "hardware; expanded Data Availability with the public GitHub URL, split manifests, "
            "timm revisions, OOF predictions, profiling records, and generator scripts."
        ),
        "paper_loc": "Sec. VI, Data Availability",
    },
}


def estimate_row_height(texts: list[str], col_widths: list[float], min_height: float = 28.0) -> float:
    max_lines = 1
    for txt, width in zip(texts, col_widths):
        if not txt:
            continue
        effective_chars = max(12, int(width * 0.90))
        lines = 0
        for paragraph in str(txt).splitlines() or [""]:
            lines += max(1, math.ceil(len(paragraph) / effective_chars))
        max_lines = max(max_lines, lines)
    return max(min_height, max_lines * 14.5 + 8.0)


def apply_thin_borders(ws: Any, min_row: int, max_row: int, max_col: int) -> None:
    side = Side(style="thin", color=BORDER_HEX)
    border = Border(left=side, right=side, top=side, bottom=side)
    for row in ws.iter_rows(min_row=min_row, max_row=max_row, min_col=1, max_col=max_col):
        for cell in row:
            cell.border = border


def build_workbook() -> Path:
    comments = extract_docx_comments(DOCX_PATH)
    extracted_ids = [c["id"] for c in comments]
    missing_ids = set(extracted_ids) ^ set(RESOLUTIONS.keys())
    if missing_ids:
        raise ValueError(f"Mismatch between docx comments and resolution map: {missing_ids}")

    wb = Workbook()

    # Sheet 1: Concise Overview
    ws_over = wb.active
    ws_over.title = "Overview"
    ws_over.views.sheetView[0].showGridLines = True

    ws_over["A1"] = "WasteSense — Supervisor Review Response Matrix"
    ws_over["A1"].font = Font(name="Calibri", size=15, bold=True, color=WHITE)
    ws_over["A1"].fill = PatternFill("solid", fgColor=NAVY)
    ws_over["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_over.merge_cells("A1:E1")
    ws_over.row_dimensions[1].height = 32

    ws_over["A2"] = f"Source: Paper/Supervisor Review.docx  |  Updated: {date.today().isoformat()}"
    ws_over["A2"].font = Font(name="Calibri", size=10, italic=True, color=SLATE)
    ws_over["A2"].fill = PatternFill("solid", fgColor=SUBHEADER_BG)
    ws_over["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_over.merge_cells("A2:E2")
    ws_over.row_dimensions[2].height = 20

    n_total = len(comments)
    n_full = sum(1 for c in comments if RESOLUTIONS[c["id"]]["status"] == "Fully Addressed")
    n_partial = n_total - n_full

    kpi_rows = [
        ("Review Metric", "Value", "Summary"),
        ("Total Supervisor Comments", n_total, "All Word margin comments extracted from Supervisor Review.docx"),
        ("Fully Addressed", n_full, "Complete methodological, analytical, visual, or textual resolution"),
        ("Explicitly Scoped", n_partial, "Open sub-items #55 (5-/9-class checkpoint timing) & #65 (frozen/staged ablation)"),
        ("Revised Study Scope", "10 configs / 6 families", "10,576 audited images, 3 datasets, 5-fold group CV + 36 zero-shot pairs"),
    ]
    for idx, (m, v, s) in enumerate(kpi_rows, start=4):
        ws_over.merge_cells(start_row=idx, start_column=3, end_row=idx, end_column=5)
        for col_i, val in [(1, m), (2, v), (3, s)]:
            cell = ws_over.cell(row=idx, column=col_i, value=val)
            cell.alignment = Alignment(vertical="center", wrap_text=True, horizontal="center" if col_i == 2 and idx > 4 else "left")
            if idx == 4:
                cell.font = Font(name="Calibri", size=10.5, bold=True, color=WHITE)
                cell.fill = PatternFill("solid", fgColor=NAVY)
            else:
                cell.font = Font(name="Calibri", size=10.5, bold=(col_i == 1), color="0F172A")
                if idx % 2 == 1:
                    cell.fill = PatternFill("solid", fgColor=ZEBRA_BG)
                if col_i == 2 and idx == 6:
                    cell.fill = PatternFill("solid", fgColor=GREEN_BG)
                    cell.font = Font(name="Calibri", size=10.5, bold=True, color=GREEN_FG)
                elif col_i == 2 and idx == 7:
                    cell.fill = PatternFill("solid", fgColor=AMBER_BG)
                    cell.font = Font(name="Calibri", size=10.5, bold=True, color=AMBER_FG)
        if idx == 4:
            for c_extra in (4, 5):
                ws_over.cell(row=idx, column=c_extra).fill = PatternFill("solid", fgColor=NAVY)
        ws_over.row_dimensions[idx].height = 24 if idx == 4 else 25

    apply_thin_borders(ws_over, 4, 8, 5)

    # Area breakdown table
    theme_start = 10
    ws_over.cell(row=theme_start, column=1, value="Coverage by Manuscript Area").font = Font(
        name="Calibri", size=11.5, bold=True, color=NAVY
    )
    ws_over.row_dimensions[theme_start].height = 22

    headers_theme = ["Manuscript Area", "Comment IDs", "Total", "Fully Addressed", "Explicitly Scoped"]
    area_groups = [
        ("Title, Abstract & Introduction", ["0", "1", "3", "4"]),
        ("Literature Review & Datasets", ["6", "12", "13", "19"]),
        ("Audit, Splits & Methodology", ["21", "23", "24", "29", "56", "62", "65"]),
        ("Results, Errors, Transfer & Cost", ["50", "53", "55", "57", "58", "66", "70", "80", "82"]),
        ("Discussion & Conclusions", ["78", "89"]),
    ]
    for col_i, h in enumerate(headers_theme, start=1):
        c = ws_over.cell(row=theme_start + 1, column=col_i, value=h)
        c.font = Font(name="Calibri", size=10.5, bold=True, color=WHITE)
        c.fill = PatternFill("solid", fgColor=NAVY)
        c.alignment = Alignment(horizontal="center" if col_i >= 3 else "left", vertical="center")
    ws_over.row_dimensions[theme_start + 1].height = 24

    for offset, (area_name, ids) in enumerate(area_groups, start=2):
        r = theme_start + offset
        full_c = sum(1 for i in ids if RESOLUTIONS[i]["status"] == "Fully Addressed")
        part_c = len(ids) - full_c
        for col_i, v in enumerate([area_name, ", ".join(f"#{i}" for i in ids), len(ids), full_c, part_c], start=1):
            c = ws_over.cell(row=r, column=col_i, value=v)
            c.font = Font(name="Calibri", size=10.5, color="0F172A", bold=(col_i == 1))
            c.alignment = Alignment(horizontal="center" if col_i >= 3 else "left", vertical="center")
            if offset % 2 == 1:
                c.fill = PatternFill("solid", fgColor=ZEBRA_BG)
        ws_over.row_dimensions[r].height = 22
    apply_thin_borders(ws_over, theme_start + 1, theme_start + 1 + len(area_groups), 5)

    for col_i, w in enumerate([34, 28, 16, 18, 22], start=1):
        ws_over.column_dimensions[get_column_letter(col_i)].width = w

    # Sheet 2: Streamlined 6-Column Supervisor Comments Table
    ws = wb.create_sheet(title="Supervisor_Comments")
    ws.views.sheetView[0].showGridLines = True
    ws.freeze_panes = "A2"

    col_headers = [
        "Comment ID",
        "Section & Component",
        "Original Supervisor Comment",
        "Status",
        "How Addressed",
        "Revised Paper Location",
    ]
    col_widths = [11, 28, 54, 19, 56, 26]

    for col_i, (h, w) in enumerate(zip(col_headers, col_widths), start=1):
        c = ws.cell(row=1, column=col_i, value=h)
        c.font = Font(name="Calibri", size=11, bold=True, color=WHITE)
        c.fill = PatternFill("solid", fgColor=NAVY)
        c.alignment = Alignment(horizontal="center" if col_i in (1, 4) else "left", vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(col_i)].width = w
    ws.row_dimensions[1].height = 28

    for row_idx, rec in enumerate(comments, start=2):
        cid = rec["id"]
        meta = RESOLUTIONS[cid]
        row_values = [
            f"#{cid}",
            meta["sec_comp"],
            rec["comment"],
            meta["status"],
            meta["summary"],
            meta["paper_loc"],
        ]
        is_full = meta["status"] == "Fully Addressed"
        for col_i, val in enumerate(row_values, start=1):
            c = ws.cell(row=row_idx, column=col_i, value=val)
            c.alignment = Alignment(
                horizontal="center" if col_i in (1, 4) else "left",
                vertical="top",
                wrap_text=True,
            )
            if col_i == 4:
                c.fill = PatternFill("solid", fgColor=GREEN_BG if is_full else AMBER_BG)
                c.font = Font(name="Calibri", size=10, bold=True, color=GREEN_FG if is_full else AMBER_FG)
            else:
                if row_idx % 2 == 1:
                    c.fill = PatternFill("solid", fgColor=ZEBRA_BG)
                c.font = Font(name="Calibri", size=10, bold=(col_i in (1, 2)), color="0F172A")
        ws.row_dimensions[row_idx].height = estimate_row_height(row_values, col_widths, min_height=32.0)

    apply_thin_borders(ws, 1, len(comments) + 1, len(col_headers))
    ws.auto_filter.ref = f"A1:F{len(comments) + 1}"

    for sheet in (ws_over, ws):
        sheet.page_setup.orientation = sheet.ORIENTATION_LANDSCAPE
        sheet.page_setup.paperSize = sheet.PAPERSIZE_A4
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0

    OUTPUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUTPUT_XLSX)
    return OUTPUT_XLSX


if __name__ == "__main__":
    out_path = build_workbook()
    print(f"Wrote supervisor response workbook: {out_path}")
