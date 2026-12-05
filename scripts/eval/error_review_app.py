"""Two-annotator error review tool and inter-annotator agreement calculator (#78).

Usage:
1. Build a self-contained HTML review form for a target run's highest-confidence errors:
   .venv\\Scripts\\python.exe scripts/eval/error_review_app.py build \\
       --candidates results/summary/error_review_candidates.csv \\
       --out results/summary/error_review_form.html --limit 60

2. Both Annotator 1 and Annotator 2 open the HTML form locally in a browser, tag each
   error into Prof. Jhanjhi's four categories (visual_ambiguity, mixed_materials,
   possible_label_issue, clear_prediction_error), and export their CSVs.

3. Compute Cohen's kappa and category breakdown:
   .venv\\Scripts\\python.exe scripts/eval/error_review_app.py score \\
       --annotator-a annotator1.csv --annotator-b annotator2.csv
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


def cmd_build(candidates_csv: Path, out_html: Path, limit: int, dataset_filter: str | None) -> None:
    df = pd.read_csv(candidates_csv)
    if dataset_filter:
        df = df[df["dataset"] == dataset_filter]
    df = df.sort_values("confidence", ascending=False).head(limit).reset_index(drop=True)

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
             data-path="{html.escape(str(r['path']))}" data-true="{html.escape(str(r['true_label']))}"
             data-pred="{html.escape(str(r['pred_label']))}" data-conf="{float(r['confidence']):.4f}">
          <div class="meta"><b>#{idx+1}</b> | {html.escape(str(r['dataset']))} | True: <span class="t">{html.escape(str(r['true_label']))}</span>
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
function exportCSV() {{
  const ann = document.getElementById('annotator').value.trim() || 'annotator';
  const rows = [['annotator','dataset','path','true_label','pred_label','confidence','category','note']];
  document.querySelectorAll('.card').forEach(c => {{
    const checked = c.querySelector('input[type=radio]:checked');
    const note = c.querySelector('.note').value.replace(/"/g, '""');
    rows.push([ann, c.dataset.dataset, c.dataset.path, c.dataset.true, c.dataset.pred, c.dataset.conf, checked ? checked.value : '', '"' + note + '"']);
  }});
  const blob = new Blob([rows.map(r => r.join(',')).join('\\n')], {{type: 'text/csv'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'error_review_' + ann + '.csv'; a.click();
}}
</script></body></html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    print(f"Built 2-annotator review form ({len(df)} errors) -> {out_html}")


def cmd_score(path_a: Path, path_b: Path, out_json: Path | None) -> None:
    a = pd.read_csv(path_a)
    b = pd.read_csv(path_b)
    merged = a.merge(b, on=["dataset", "path", "true_label", "pred_label"], suffixes=("_a", "_b"))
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

    p_s = sub.add_parser("score")
    p_s.add_argument("--annotator-a", type=Path, required=True)
    p_s.add_argument("--annotator-b", type=Path, required=True)
    p_s.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "build":
        cmd_build(args.candidates, args.out, args.limit, args.dataset)
    else:
        cmd_score(args.annotator_a, args.annotator_b, args.out)


if __name__ == "__main__":
    main()
