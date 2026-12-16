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
        "sec_comp": "Title — Scope & Clarity",
        "status": "Fully Addressed",
        "summary": (
            "Adopted 'WasteSense: Benchmarking Pretrained Vision Backbones for Waste Image "
            "Classification Across Three Datasets'. What we did differently & why: Used 'Pretrained "
            "Vision Backbones' instead of 'a Pretrained Vision Transformer' because we expanded from "
            "one ViT to ten configs across six CNN and Transformer families."
        ),
        "paper_loc": "Title page",
    },
    "1": {
        "sec_comp": "Abstract — Uncertainty & Framing",
        "status": "Fully Addressed",
        "summary": (
            "Added sorting stakes, stated clearly that errors are mean +- sample SD across 5 group "
            "splits with fixed seed 42, kept weak Trash/Composite recall prominent (16/137 missed "
            "Trash on EVA-02@448), and separated RTX 3060 timings from external EVA-CLIP accuracy."
        ),
        "paper_loc": "Abstract",
    },
    "3": {
        "sec_comp": "Sec. I — Routing, System Diagram & RQs",
        "status": "Fully Addressed",
        "summary": (
            "Explained asymmetric contamination vs. lost-recovery sorting risk, added a simple "
            "optical sorting schematic (Fig. 1), trimmed intro citations, stated our exact "
            "4-part contribution, and closed Section I with five clear research questions (RQ1-RQ5)."
        ),
        "paper_loc": "Sec. I, Fig. 1",
    },
    "4": {
        "sec_comp": "Sec. I — Paper Organisation",
        "status": "Fully Addressed",
        "summary": (
            "Added a concise 'Paper organisation' paragraph at the end of Section I outlining "
            "Sections II through VI."
        ),
        "paper_loc": "Sec. I (end)",
    },
    "6": {
        "sec_comp": "Sec. II — Literature Gap",
        "status": "Fully Addressed",
        "summary": (
            "Framed our exact research gap directly against Qohhar et al. [5] (duplicate audit), "
            "Alsadhan [31] / Alkilinc et al. [3] (variance separation), and Funk et al. [4], [37] "
            "(compact fine-tuned ViTs vs. 8B/18B EVA-CLIP under matched latency)."
        ),
        "paper_loc": "Sec. II-A to II-C",
    },
    "12": {
        "sec_comp": "Sec. II-C — Dataset Table (Table I)",
        "status": "Fully Addressed",
        "summary": (
            "Added dataset sources/versions, capture settings, raw vs. audited totals (10,579 -> "
            "10,576), fold sizes, and smallest-class counts. What we did differently & why: Replaced "
            "Household Garbage with MMoRWaD (721 physical item IDs) so we could validate duplicate-"
            "grouping rules against real ground-truth object IDs."
        ),
        "paper_loc": "Sec. II-C, Table I",
    },
    "13": {
        "sec_comp": "Sec. II-C — Sample Montage (Fig. 2)",
        "status": "Fully Addressed",
        "summary": (
            "Built a tight 3x5 domain montage (studio, landfill, RVM chamber) with larger class "
            "labels and JPEG compression, cutting total PDF size to ~3.1 MB."
        ),
        "paper_loc": "Sec. II-C, Fig. 2",
    },
    "19": {
        "sec_comp": "Sec. II-C — Literature Table (Table II)",
        "status": "Fully Addressed",
        "summary": (
            "Rebuilt Table II around methodology (Model & Adaptation, Datasets & Split Design, "
            "Duplicate Handling, Evaluated Timing) instead of mixed accuracies, marking missing "
            "details as 'Unreported'."
        ),
        "paper_loc": "Sec. II-C, Table II",
    },
    "21": {
        "sec_comp": "Sec. III — Methods & Protocols",
        "status": "Fully Addressed",
        "summary": (
            "Implemented full image integrity auditing and group CV (Tables III-IV), 3-seed vs. "
            "5-fold variance tests (Table XI), exact transform order (Sec. III-C), timm commit SHAs "
            "and uniform unsmoothed CE loss (Table V, Eq. 4), and per-stage RTX 3060 latency (Table X). "
            "Pragmatic boundaries (#55, #65) are documented in Sec. V-D."
        ),
        "paper_loc": "Sec. III-A to III-G, Tables III-V, X-XI",
    },
    "23": {
        "sec_comp": "Sec. III-B — Duplicate & Item-ID Audit",
        "status": "Fully Addressed",
        "summary": (
            "Resolved 3 TrashNet exact-copy label conflicts, manually reviewed 124 pairs, grouped "
            "TrashNet/RealWaste via SSCD>=0.60 & DINOv2>=0.84, validated MMoRWaD's 721 item IDs "
            "(0.00% leak), and noted unverified TrashNet/RealWaste limits in Sec. V-B."
        ),
        "paper_loc": "Sec. III-B, Tables III-IV, Figs. 4, 6",
    },
    "24": {
        "sec_comp": "Sec. III-B — Audited Class Counts (Fig. 5)",
        "status": "Fully Addressed",
        "summary": (
            "Moved split counts to Table I and placed Fig. 5 right after the audit to show actual "
            "post-audit class counts (2,524 TrashNet from 2,527 raw; 4,752 RealWaste; 3,300 MMoRWaD) "
            "with weak residual classes highlighted."
        ),
        "paper_loc": "Sec. III-B, Fig. 5, Table I",
    },
    "29": {
        "sec_comp": "Sec. III — Clean Vector Diagrams",
        "status": "Fully Addressed",
        "summary": (
            "Replaced dense text boxes with crisp vector figures (PDF + SVG): 5-stage workflow "
            "(Fig. 3), dual-embedding audit graph (Fig. 4), object-disjoint group CV (Fig. 6), and "
            "CNN vs. ViT structures (Fig. 7)."
        ),
        "paper_loc": "Sec. III, Figs. 3, 4, 6, 7",
    },
    "50": {
        "sec_comp": "Sec. IV-A — Separate Published vs. Controlled Tables",
        "status": "Fully Addressed",
        "summary": (
            "Separated historical published accuracies (Table VI, split protocols clarified) from our "
            "controlled 10-model benchmark (Table VII) and matched RTX 3060 timings (Table X). As "
            "noted in #12, MMoRWaD replaced Household Garbage."
        ),
        "paper_loc": "Sec. IV-A, Tables VI, VII, X, S7",
    },
    "53": {
        "sec_comp": "Sec. IV-B — Weakest-Class Promotion",
        "status": "Fully Addressed",
        "summary": (
            "Added fold-wise Min Recall to Table VII and promoted weakest-class recall, F1, fold "
            "support (27-28 TrashNet, 99 RealWaste, 40-42 MMoRWaD), and top confusion route into "
            "concise 6-column Table VIII."
        ),
        "paper_loc": "Sec. IV-B, Tables VII, VIII, S4",
    },
    "55": {
        "sec_comp": "Sec. IV-A/D — Matched Baselines & Profiling",
        "status": "Explicitly Scoped",
        "summary": (
            "Done: Trained 10 matched models (compact CNN, modernized CNN, ViT, DINOv3, SigLIP 2, "
            "EVA-02) on identical audited folds (Table VII) and profiled matching architectures, "
            "resolutions, and transforms on RTX 3060 (Table X, Figs. 13-14). What we did differently "
            "& why: Used a uniform 6-class linear head during profiling instead of separately timing "
            "saved 5-class (MMoRWaD) and 9-class (RealWaste) checkpoints, because changing 5-9 output "
            "logits changes GPU runtime by <0.01 ms while keeping timing uniform; conveyor hardware "
            "was also unavailable. Stated clearly in Sec. III-F & V-D."
        ),
        "paper_loc": "Sec. III-F, IV-A/D, V-D, Tables VII, X",
    },
    "56": {
        "sec_comp": "Sec. III-C — Training Schedule & Selection",
        "status": "Fully Addressed",
        "summary": (
            "Replaced the old 2-stage setup with standard 20-epoch immediate full fine-tuning (global "
            "epochs 1-20), documented deterministic Val Macro-F1 / Val Loss selection (Alg. 1, "
            "Table S2), and contrasted old vs. revised protocols in Table S7."
        ),
        "paper_loc": "Sec. III-C, Alg. 1, Tables S2, S7",
    },
    "57": {
        "sec_comp": "Sec. IV-B — Metrics, Traceable Audit & Calibration",
        "status": "Fully Addressed",
        "summary": (
            "Moved kappa/MCC to Table S3, built a 3x4 traceable OOF prediction grid with fold/sample "
            "IDs covering primary and secondary error routes (Fig. 10), and added pooled reliability "
            "and AURC risk-coverage curves (Fig. 11)."
        ),
        "paper_loc": "Sec. IV-B, Figs. 10-11, Table S3",
    },
    "58": {
        "sec_comp": "Sec. IV-A — Paired Fold Differences (Fig. 8)",
        "status": "Fully Addressed",
        "summary": (
            "Built Fig. 8 showing paired fold-by-fold macro-F1 differences vs. ViT-B/16@224 on "
            "identical folds using dataset-specific scales, keeping all 5 fold dots visible and "
            "labeling mean +- sample SD."
        ),
        "paper_loc": "Sec. IV-A, Fig. 8, Table S1",
    },
    "62": {
        "sec_comp": "Sec. III-C & Supp. — Unified Evaluation Loss Curves",
        "status": "Fully Addressed",
        "summary": (
            "Re-logged training and validation curves under uniform unsmoothed CE loss (epsilon=0, "
            "Eq. 4), enlarged axis labels, and clearly marked +-1 sample SD bands. What we did "
            "differently & why: Marked epoch 2 (end of linear warmup) instead of epoch 5 because "
            "we switched from the old 2-stage schedule to immediate 20-epoch full fine-tuning."
        ),
        "paper_loc": "Sec. III-C, Figs. S1, S2",
    },
    "65": {
        "sec_comp": "Sec. III-C & V-D — Schedule Ablation",
        "status": "Explicitly Scoped",
        "summary": (
            "Done: Replaced the ad-hoc 2-stage schedule with standard 20-epoch immediate full "
            "fine-tuning across all 150 runs (Table S7 contrasts old vs. revised results). What we "
            "did differently & why: Instead of spending compute on a 3-arm ablation around the "
            "dropped 2-stage design, we invested GPU budget into 6 model families, random vs. "
            "group-split leakage, 3-seed variance, and 224/256 -> 384/448/512 resolution scaling. "
            "This omitted arm is stated clearly in Sec. III-C & V-D."
        ),
        "paper_loc": "Sec. III-C, Sec. V-D, Table S7",
    },
    "66": {
        "sec_comp": "Sec. IV-C — Zero-Shot Cross-Dataset Transfer",
        "status": "Fully Addressed",
        "summary": (
            "Added 36 zero-shot cross-dataset transfers across Fold-0 checkpoints of 6 models and all "
            "6 dataset pairs (5 shared TrashNet<->RealWaste classes; 4 macro-classes for MMoRWaD), "
            "reporting masked/unmasked macro-F1 and per-class recall."
        ),
        "paper_loc": "Sec. III-E, IV-C, Table IX, S8, Fig. 12",
    },
    "70": {
        "sec_comp": "Sec. IV-B — Stacked Confusion Matrices & Routes",
        "status": "Fully Addressed",
        "summary": (
            "Stacked confusion matrices vertically with true class supports (Fig. 9 for leaders, "
            "Fig. S3 for EVA-02@448) and added Table S5 ranking the top 5 off-diagonal error pairs "
            "per dataset."
        ),
        "paper_loc": "Sec. IV-B, Fig. 9, Fig. S3, Table S5",
    },
    "78": {
        "sec_comp": "Sec. IV-B & V-C — Blinded Two-Annotator Audit",
        "status": "Fully Addressed",
        "summary": (
            "Kept domain explanations tentative and had two annotators blindly review 60 top "
            "EVA-02@448 errors (43.3% agreement, kappa=0.19) across label issues, mixed materials, "
            "visual ambiguity, and clear prediction errors."
        ),
        "paper_loc": "Sec. III-G, IV-B, V-B-C",
    },
    "80": {
        "sec_comp": "Sec. IV-B — Traceable Image Grid (Fig. 10)",
        "status": "Fully Addressed",
        "summary": (
            "Rebuilt Fig. 10 as a large 3x4 vector-labeled panel directly from saved EVA-02@448 "
            "predictions (6 high-confidence errors + 6 matched same-fold controls with true/predicted "
            "labels, confidence, fold ID, and sample ID)."
        ),
        "paper_loc": "Sec. IV-B, Fig. 10, Table S5",
    },
    "82": {
        "sec_comp": "Sec. IV-D/E — Pareto & Sensitivity Exhibits",
        "status": "Fully Addressed",
        "summary": (
            "Added stage/batch latency plot (Fig. 13), uncluttered Pareto frontier plot (Fig. 14), "
            "duplicate-audit table (Table III), and compact 3-panel ablation table & resolution "
            "plots (Table XI, Table S6, Fig. 15)."
        ),
        "paper_loc": "Sec. IV-D-E, Table XI, S6, Figs. 13-15",
    },
    "89": {
        "sec_comp": "Sec. VI — Conclusions & Reproducibility",
        "status": "Fully Addressed",
        "summary": (
            "Narrowed conclusions strictly to audited datasets, group splits, and RTX 3060 "
            "measurements; updated Data Availability with GitHub URL, split CSVs, timm SHAs, "
            "predictions, profiling JSONs, and figure scripts."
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
        ("Explicitly Scoped", n_partial, "Clear 'What we did differently & why' notes for #55 (6-class head profiling) & #65 (unified 20-ep schedule)"),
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
        "How Addressed (and Any Difference & Why)",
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
