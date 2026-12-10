"""Two-annotator error review tool and inter-annotator agreement calculator (#57, #78, #80).

Fixes Audit B10:
- Supports explicit ``--dataset``, ``--regime``, and ``--run-name`` filtering
- Deduplicates by ``(dataset, regime, run_name, fold, sample_idx, path)``
- Preserves full traceability fields (``regime``, ``run_name``, ``fold``, ``sample_idx``)
  with proper RFC-4180 CSV quoting in exported annotations
- Safely merges Annotator A and Annotator B on unique sample keys without Cartesian products.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = [
    ("visual_ambiguity", "Visual Ambiguity"),
    ("mixed_materials", "Mixed Materials"),
    ("possible_label_issue", "Possible Label Issue"),
    ("clear_prediction_error", "Clear Prediction Error"),
]


def img_to_data_uri(img_path: Path) -> str:
    data = img_path.read_bytes()
    ext = img_path.suffix.lower().lstrip(".")
    mime = "jpeg" if ext in {"jpg", "jpeg"} else ext
    return f"data:image/{mime};base64,{base64.b64encode(data).decode('ascii')}"


def cmd_build(
    candidates_csv: Path,
    out_html: Path,
    limit: int,
    dataset_filter: str | None,
    regime_filter: str | None,
    run_name_filter: str | None,
    preserve_order: bool = False,
) -> None:
    df = pd.read_csv(candidates_csv)
    if dataset_filter:
        df = df[df["dataset"] == dataset_filter]
    if regime_filter:
        df = df[df["regime"] == regime_filter]
    if run_name_filter:
        df = df[df["run_name"] == run_name_filter]
    # preserve_order: input is an already-defined sample (e.g. error_review_sample60.csv);
    # do NOT re-sort globally by confidence, which would skew the sample.
    if not preserve_order:
        df = df.sort_values("confidence", ascending=False)
    df = df.drop_duplicates(subset=["dataset", "regime", "run_name", "fold", "sample_idx", "path"])
    df = df.head(limit).reset_index(drop=True)

    cards = []
    for idx, r in df.iterrows():
        img_file = REPO_ROOT / str(r["path"])
        uri = img_to_data_uri(img_file) if img_file.exists() else ""
        opts = "".join(
            f'<label><input type="radio" name="cat_{idx}" value="{val}"> {lbl}</label>'
            for val, lbl in CATEGORIES
        )
        cards.append(f"""
        <div class="card" data-idx="{idx}" data-dataset="{html.escape(str(r['dataset']))}"
             data-regime="{html.escape(str(r['regime']))}" data-run="{html.escape(str(r['run_name']))}"
             data-fold="{int(r['fold'])}" data-sidx="{int(r['sample_idx'])}"
             data-path="{html.escape(str(r['path']))}" data-true="{html.escape(str(r['true_label']))}"
             data-pred="{html.escape(str(r['pred_label']))}" data-conf="{float(r['confidence']):.4f}">
          <div class="meta"><b>#{idx+1}</b> | {html.escape(str(r['dataset']))} (fold {int(r['fold'])}, id {int(r['sample_idx'])})<br>
            True: <span class="t">{html.escape(str(r['true_label']))}</span>
            &rarr; Pred: <span class="p">{html.escape(str(r['pred_label']))}</span> ({100*float(r['confidence']):.1f}%)</div>
          <img src="{uri}" alt="{html.escape(str(r['path']))}">
          <div class="opts">{opts}</div>
          <input class="note" type="text" placeholder="Optional note...">
        </div>""")

    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>WasteSense 2-Annotator Error Review (#78)</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 20px; background: #f7f7f9; }}
.bar {{ position: sticky; top: 0; background: #fff; padding: 12px; border-bottom: 1px solid #ddd; display: flex; gap: 12px; align-items: center; z-index: 10; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 14px; margin-top: 16px; }}
.card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 10px; }}
.card img {{ width: 100%; height: 220px; object-fit: contain; background: #111; border-radius: 4px; margin: 6px 0; }}
.meta {{ font-size: 13px; }}
.t {{ color: #0b6e4f; font-weight: 700; }} .p {{ color: #b91c1c; font-weight: 700; }}
.opts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 4px; font-size: 12px; margin: 6px 0; }}
.note {{ width: 96%; padding: 4px; font-size: 12px; }}
button {{ padding: 8px 14px; font-weight: 600; cursor: pointer; }}
</style></head><body>
<div class="bar">
  <strong>WasteSense Error Review ({len(df)} items)</strong>
  <span style="font-size:12px">Pick ONE category per item, independently (guide: <code>docs/error_review_annotation_guide.md</code>). Order: 1) label clearly contradicted &rarr; <b>Possible Label Issue</b> &nbsp; 2) multiple materials visible, prediction matches secondary one &rarr; <b>Mixed Materials</b> &nbsp; 3) both labels plausible / no distinguishing evidence (sharp image counts too) &rarr; <b>Visual Ambiguity</b> &nbsp; 4) true label clearly supported, prediction clearly wrong &rarr; <b>Clear Prediction Error</b>. Confidence is not evidence.</span>
  <input id="annotator" placeholder="Annotator ID (e.g. A1_Umer)" style="padding:6px;">
  <button onclick="exportCSV()">Download Annotations CSV</button>
  <span id="status">0 / {len(df)} labeled</span>
</div>
<div class="grid">{''.join(cards)}</div>
<script>
document.addEventListener('change', () => {{
  const total = document.querySelectorAll('.card').length;
  const done = document.querySelectorAll('.card input[type=radio]:checked').length;
  document.getElementById('status').textContent = done + ' / ' + total + ' labeled';
}});
function csvCell(v) {{
  return '"' + String(v ?? '').replace(/"/g, '""') + '"';
}}
function exportCSV() {{
  const ann = document.getElementById('annotator').value.trim() || 'annotator';
  const header = ['annotator','dataset','regime','run_name','fold','sample_idx','path','true_label','pred_label','confidence','category','note'];
  const rows = [header.map(csvCell).join(',')];
  document.querySelectorAll('.card').forEach(c => {{
    const checked = c.querySelector('input[type=radio]:checked');
    const note = c.querySelector('.note').value;
    rows.push([
      ann, c.dataset.dataset, c.dataset.regime, c.dataset.run, c.dataset.fold, c.dataset.sidx,
      c.dataset.path, c.dataset.true, c.dataset.pred, c.dataset.conf, checked ? checked.value : '', note
    ].map(csvCell).join(','));
  }});
  const blob = new Blob([rows.join('\\n')], {{type: 'text/csv'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'error_review_' + ann + '.csv'; a.click();
}}
</script></body></html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    print(f"Built 2-annotator review form ({len(df)} errors) -> {out_html}")


def cmd_score(path_a: Path, path_b: Path, out_json: Path | None) -> None:
    keys = ["dataset", "regime", "run_name", "fold", "sample_idx", "path", "true_label", "pred_label"]
    a = pd.read_csv(path_a).drop_duplicates(subset=keys)
    b = pd.read_csv(path_b).drop_duplicates(subset=keys)
    merged = a.merge(b, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    merged = merged.dropna(subset=["category_a", "category_b"])
    kappa = float(cohen_kappa_score(merged["category_a"], merged["category_b"]))
    agree = float((merged["category_a"] == merged["category_b"]).mean())
    result = {
        "n_paired": int(len(merged)),
        "exact_agreement": round(agree, 4),
        "cohen_kappa": round(kappa, 4),
        "annotator_a_counts": merged["category_a"].value_counts().to_dict(),
        "annotator_b_counts": merged["category_b"].value_counts().to_dict(),
    }
    print(json.dumps(result, indent=2))
    if out_json:
        out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-annotator error review generator and Cohen's kappa scorer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build")
    p_b.add_argument("--candidates", type=Path, required=True)
    p_b.add_argument("--out", type=Path, required=True)
    p_b.add_argument("--limit", type=int, default=60)
    p_b.add_argument("--dataset", default=None)
    p_b.add_argument("--regime", default=None)
    p_b.add_argument("--run-name", default=None)
    p_b.add_argument("--preserve-order", action="store_true",
                     help="Keep input sample order/dataset balance instead of global confidence sort")

    p_s = sub.add_parser("score")
    p_s.add_argument("--annotator-a", type=Path, required=True)
    p_s.add_argument("--annotator-b", type=Path, required=True)
    p_s.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "build":
        cmd_build(args.candidates, args.out, args.limit, args.dataset, args.regime, args.run_name,
                  preserve_order=args.preserve_order)
    else:
        cmd_score(args.annotator_a, args.annotator_b, args.out)


if __name__ == "__main__":
    main()
