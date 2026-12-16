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
            "Classification Across Three Datasets'. Difference & why: Changed 'a Pretrained "
            "Vision Transformer' to 'Pretrained Vision Backbones' because the revised study tests "
            "10 configs across 6 model families."
        ),
        "paper_loc": "Title page",
    },
    "1": {
        "sec_comp": "Abstract — Uncertainty & Framing",
        "status": "Fully Addressed",
        "summary": (
            "Added sorting risks, defined 5-fold mean +- SD with seed 42 fixed, highlighted Trash "
            "misses (16/137 on EVA-02@448), and kept RTX 3060 speeds separate from external EVA-CLIP "
            "scores."
        ),
        "paper_loc": "Abstract",
    },
    "3": {
        "sec_comp": "Sec. I — Routing, System Diagram & RQs",
        "status": "Fully Addressed",
        "summary": (
            "Explained sorting contamination risk, added a simple optical sorter diagram (Fig. 1), "
            "cut extra intro citations, listed our 4 contributions, and ended Section I with 5 "
            "research questions (RQ1-RQ5)."
        ),
        "paper_loc": "Sec. I, Fig. 1",
    },
    "4": {
        "sec_comp": "Sec. I — Paper Organisation",
        "status": "Fully Addressed",
        "summary": (
            "Added a short 'Paper organisation' paragraph at the end of Section I summarizing "
            "Sections II-VI."
        ),
        "paper_loc": "Sec. I (end)",
    },
    "6": {
        "sec_comp": "Sec. II — Literature Gap",
        "status": "Fully Addressed",
        "summary": (
            "Defined our exact gap against Qohhar et al. [5] (duplicate audit), Alsadhan [31] / "
            "Alkilinc et al. [3] (variance split), and Funk et al. [4], [37] (compact ViTs vs. "
            "billion-scale EVA-CLIP)."
        ),
        "paper_loc": "Sec. II-A to II-C",
    },
    "12": {
        "sec_comp": "Sec. II-C — Dataset Table (Table I)",
        "status": "Fully Addressed",
        "summary": (
            "Added dataset sources, image counts before/after deduplication (10,579 -> 10,576), fold "
            "sizes, and smallest-class counts. Difference & why: Replaced Household Garbage with "
            "MMoRWaD because MMoRWaD includes 721 physical object IDs to test duplicate grouping."
        ),
        "paper_loc": "Sec. II-C, Table I",
    },
    "13": {
        "sec_comp": "Sec. II-C — Sample Montage (Fig. 2)",
        "status": "Fully Addressed",
        "summary": (
            "Created a clean 3x5 gallery (studio, landfill, RVM chamber) with bigger class labels "
            "and JPEG compression, keeping total PDF size at ~3.1 MB."
        ),
        "paper_loc": "Sec. II-C, Fig. 2",
    },
    "19": {
        "sec_comp": "Sec. II-C — Literature Table (Table II)",
        "status": "Fully Addressed",
        "summary": (
            "Rebuilt Table II around Model & Adaptation, Datasets & Split Design, Duplicate Handling, "
            "and Evaluated Timing, marking missing items as 'Unreported'."
        ),
        "paper_loc": "Sec. II-C, Table II",
    },
    "21": {
        "sec_comp": "Sec. III — Methods & Protocols",
        "status": "Fully Addressed",
        "summary": (
            "Completed full duplicate/item-ID audit (Tables III-IV), 3-seed vs. 5-fold variance "
            "check (Table XI), exact transform order (Sec. III-C), timm commit SHAs and uniform "
            "CE loss (Table V, Eq. 4), and per-stage RTX 3060 timings (Table X). Omitted sub-items "
            "(#55, #65) are explained in Sec. V-D."
        ),
        "paper_loc": "Sec. III-A to III-G, Tables III-V, X-XI",
    },
    "23": {
        "sec_comp": "Sec. III-B — Duplicate & Item-ID Audit",
        "status": "Fully Addressed",
        "summary": (
            "Resolved 3 TrashNet exact duplicates, reviewed 124 image pairs by hand, grouped "
            "TrashNet/RealWaste via SSCD>=0.60 & DINOv2>=0.84, grouped MMoRWaD by its 721 item IDs "
            "(0% overlap), and noted unverified limits in Sec. V-B."
        ),
        "paper_loc": "Sec. III-B, Tables III-IV, Figs. 4, 6",
    },
    "24": {
        "sec_comp": "Sec. III-B — Audited Class Counts (Fig. 5)",
        "status": "Fully Addressed",
        "summary": (
            "Moved split counts to Table I and placed Fig. 5 right after the audit to show actual "
            "post-audit class sizes with weak residual classes highlighted."
        ),
        "paper_loc": "Sec. III-B, Fig. 5, Table I",
    },
    "29": {
        "sec_comp": "Sec. III — Clean Vector Diagrams",
        "status": "Fully Addressed",
        "summary": (
            "Replaced dense text diagrams with clean vector figures (PDF + SVG): 5-step workflow "
            "(Fig. 3), audit graph (Fig. 4), group CV (Fig. 6), and CNN vs. ViT diagrams (Fig. 7)."
        ),
        "paper_loc": "Sec. III, Figs. 3, 4, 6, 7",
    },
    "50": {
        "sec_comp": "Sec. IV-A — Separate Published vs. Controlled Tables",
        "status": "Fully Addressed",
        "summary": (
            "Separated prior papers (Table VI, split protocols clarified) from our controlled "
            "10-model benchmark (Table VII) and RTX 3060 timings (Table X). MMoRWaD replaced "
            "Household Garbage as noted in #12."
        ),
        "paper_loc": "Sec. IV-A, Tables VI, VII, X, S7",
    },
    "53": {
        "sec_comp": "Sec. IV-B — Weakest-Class Promotion",
        "status": "Fully Addressed",
        "summary": (
            "Added fold-wise Min Recall to Table VII and promoted weakest-class recall, F1, fold "
            "counts (27-28 TrashNet, 99 RealWaste, 40-42 MMoRWaD), and top errors into Table VIII."
        ),
        "paper_loc": "Sec. IV-B, Tables VII, VIII, S4",
    },
    "55": {
        "sec_comp": "Sec. IV-A/D — Matched Baselines & Profiling",
        "status": "Explicitly Scoped",
        "summary": (
            "Done: Trained 10 matched CNN and ViT models on the same audited splits (Table VII), "
            "kept literature results separate (Table VI), and timed all 10 architectures on RTX 3060 "
            "(Table X). Difference & why: Timed fresh 6-class model copies instead of loading each "
            "saved 5-class/9-class checkpoint file (only the final layer size differs, so latency is "
            "identical), and no physical conveyor hardware was available (noted in Sec. III-F & V-D)."
        ),
        "paper_loc": "Sec. III-F, IV-A/D, V-D, Tables VII, X",
    },
    "56": {
        "sec_comp": "Sec. III-C — Training Schedule & Selection",
        "status": "Fully Addressed",
        "summary": (
            "Replaced the old 2-stage training with standard 20-epoch full fine-tuning (epochs 1-20), "
            "defined exact Val Macro-F1 / Val Loss tie-breaking (Alg. 1, Table S2), and compared old "
            "vs. revised runs in Table S7."
        ),
        "paper_loc": "Sec. III-C, Alg. 1, Tables S2, S7",
    },
    "57": {
        "sec_comp": "Sec. IV-B — Metrics, Traceable Audit & Calibration",
        "status": "Fully Addressed",
        "summary": (
            "Moved kappa/MCC to Table S3, built Fig. 10 from saved OOF predictions with fold/sample "
            "IDs, and added pooled reliability and selective risk curves (Fig. 11)."
        ),
        "paper_loc": "Sec. IV-B, Figs. 10-11, Table S3",
    },
    "58": {
        "sec_comp": "Sec. IV-A — Paired Fold Differences (Fig. 8)",
        "status": "Fully Addressed",
        "summary": (
            "Built Fig. 8 showing paired fold differences vs. ViT-B/16@224 across dataset-specific "
            "scales, keeping all 5 fold dots and mean +- SD labels visible."
        ),
        "paper_loc": "Sec. IV-A, Fig. 8, Table S1",
    },
    "62": {
        "sec_comp": "Sec. III-C & Supp. — Unified Evaluation Loss Curves",
        "status": "Fully Addressed",
        "summary": (
            "Logged training and validation curves with identical unsmoothed CE loss (Eq. 4), larger "
            "labels, and +-1 SD bands. Difference & why: Marked epoch 2 (warmup end) instead of epoch "
            "5 because the old 2-stage schedule was dropped."
        ),
        "paper_loc": "Sec. III-C, Figs. S1, S2",
    },
    "65": {
        "sec_comp": "Sec. III-C & V-D — Schedule Ablation",
        "status": "Explicitly Scoped",
        "summary": (
            "Done: Replaced the old 2-stage schedule with standard 20-epoch full fine-tuning across "
            "all 10 models (Table S7 compares old vs. new). Not done & why: Skipped a 3-arm ablation "
            "(frozen-head vs. 2-stage vs. immediate) because we dropped the 2-stage design and used "
            "our GPU budget on 6 model families, leakage tests, 3-seed variance, and resolution "
            "scaling instead (noted in Sec. III-C & V-D)."
        ),
        "paper_loc": "Sec. III-C, Sec. V-D, Table S7",
    },
    "66": {
        "sec_comp": "Sec. IV-C — Zero-Shot Cross-Dataset Transfer",
        "status": "Fully Addressed",
        "summary": (
            "Ran all 36 directed zero-shot dataset transfers (6 models x 6 dataset pairs) without "
            "target tuning, reporting masked/unmasked macro-F1 and class recalls."
        ),
        "paper_loc": "Sec. III-E, IV-C, Table IX, S8, Fig. 12",
    },
    "70": {
        "sec_comp": "Sec. IV-B — Stacked Confusion Matrices & Routes",
        "status": "Fully Addressed",
        "summary": (
            "Stacked confusion matrices vertically with true class counts (Fig. 9, Fig. S3) and added "
            "Table S5 listing top 5 error pairs per dataset."
        ),
        "paper_loc": "Sec. IV-B, Fig. 9, Fig. S3, Table S5",
    },
    "78": {
        "sec_comp": "Sec. IV-B & V-C — Blinded Two-Annotator Audit",
        "status": "Fully Addressed",
        "summary": (
            "Framed dataset explanations carefully as hypotheses and had two annotators blindly label "
            "60 top EVA-02@448 errors (43.3% agreement, kappa=0.19)."
        ),
        "paper_loc": "Sec. III-G, IV-B, V-B-C",
    },
    "80": {
        "sec_comp": "Sec. IV-B — Traceable Image Grid (Fig. 10)",
        "status": "Fully Addressed",
        "summary": (
            "Rebuilt Fig. 10 as a large 3x4 vector-labeled panel directly from saved EVA-02@448 "
            "predictions with true/predicted labels, confidence, fold ID, and sample ID."
        ),
        "paper_loc": "Sec. IV-B, Fig. 10, Table S5",
    },
    "82": {
        "sec_comp": "Sec. IV-D/E — Pareto & Sensitivity Exhibits",
        "status": "Fully Addressed",
        "summary": (
            "Added latency breakdown (Fig. 13), clean Pareto plot (Fig. 14), duplicate-audit table "
            "(Table III), and 3-panel ablation table & resolution slopes (Table XI, Table S6, Fig. 15)."
        ),
        "paper_loc": "Sec. IV-D-E, Table XI, S6, Figs. 13-15",
    },
    "89": {
        "sec_comp": "Sec. VI — Conclusions & Reproducibility",
        "status": "Fully Addressed",
        "summary": (
            "Limited conclusions strictly to tested datasets and hardware; listed public GitHub URL, "
            "split files, timm SHAs, predictions, timings, and figure scripts in Data Availability."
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
        ("Explicitly Scoped", n_partial, "#55 (6-class profiling copy & no conveyor hardware) and #65 (no 2-stage ablation)"),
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
        "How We Handled It",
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
