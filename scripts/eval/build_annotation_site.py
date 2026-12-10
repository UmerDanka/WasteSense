"""Build a standalone, linkable 2-annotator error-review site (#57, #78).

Reads results/summary/error_review_sample60.csv, copies the 60 sample images
(resized/compressed) into a self-contained static folder, and writes a simple
index.html + README. The output folder is meant to be published SEPARATELY
(e.g. a temporary GitHub Pages repo) and deleted after annotations are
returned -- it must never be committed to this repo (see .gitignore).
Sample images remain the property of their source datasets (TrashNet/MIT,
RealWaste/CC BY 4.0, MMoRWaD/CC BY 4.0; see attribution in the site README).
"""
from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLE = REPO_ROOT / "results" / "summary" / "error_review_sample60.csv"
MAX_DIM = 640
JPEG_QUALITY = 75

GUIDE_HTML = """
<section style="background:#fff;border:2px solid #2563eb;border-radius:10px;padding:16px 20px;margin:14px auto;max-width:980px;font-size:15px;line-height:1.55">
<h2 style="margin-top:0">👋 How to label (4 steps, ~30 minutes)</h2>
<ol>
<li><b>Work alone.</b> Don't discuss answers with anyone else doing this task.</li>
<li>Type <b>your name</b> in the box at the top (e.g. <code>A1_YourName</code>).</li>
<li>For each photo, pick <b>exactly one</b> option below. Don't leave any blank.</li>
<li>When all 60 are done, click <b>Download Annotations CSV</b> and send that file back.</li>
</ol>
<h3>Which option? (first one that fits wins)</h3>
<table style="width:100%;border-collapse:collapse;font-size:14px">
<tr><td style="padding:6px;border:1px solid #ddd"><b>Possible Label Issue</b></td><td style="padding:6px;border:1px solid #ddd">The photo clearly shows something different from the dataset label — the model's answer looks right.</td></tr>
<tr><td style="padding:6px;border:1px solid #ddd"><b>Mixed Materials</b></td><td style="padding:6px;border:1px solid #ddd">The item visibly has several materials (e.g. plastic-coated paper) and the model picked one of the other materials.</td></tr>
<tr><td style="padding:6px;border:1px solid #ddd"><b>Visual Ambiguity</b></td><td style="padding:6px;border:1px solid #ddd">Both labels could be right from the photo, or you genuinely can't tell which material it is. <b>Sharp/clear photo ≠ not ambiguous</b> — e.g. clear glass vs clear plastic looks identical.</td></tr>
<tr><td style="padding:6px;border:1px solid #ddd"><b>Clear Prediction Error</b></td><td style="padding:6px;border:1px solid #ddd">The dataset label is clearly correct from the photo and the model's answer is clearly wrong.</td></tr>
</table>
<p><b>Example:</b> an item that looks like plastic but is labelled "trash". "Trash" means <i>dirty/damaged/unidentifiable leftover stuff</i>, not a material. Crushed dirty plastic debris → <b>Visual Ambiguity</b>. A clean intact plastic bottle → <b>Possible Label Issue</b>. Plastic-coated paper cup → <b>Mixed Materials</b>.</p>
<p><b>Ignore the confidence %</b> shown on each card — these photos are chosen because the model was confidently wrong. The % is not evidence.</p>
</section>
"""

README = """# WasteSense Error Review — TEMPORARY (delete after annotations are returned)

You only need this one page: open `index.html` (or the GitHub Pages link) and follow the short guide at the top.

1. Work alone — don't discuss with the other annotator.
2. Enter your name at the top.
3. Pick exactly one category per photo. "I can't tell" = **Visual Ambiguity** (even if the photo is sharp).
4. Download the CSV and send it back.

Categories in order: Possible Label Issue (label clearly contradicted) → Mixed Materials
(several materials visible, model picked a secondary one) → Visual Ambiguity (both labels
plausible / can't tell) → Clear Prediction Error (label clearly right, model clearly wrong).
Ignore the confidence % — not evidence.

## Attribution & licences (sample images, 60 cropped research samples)
- TrashNet — MIT Licence (Thung & Yang)
- RealWaste — CC BY 4.0
- MMoRWaD — CC BY 4.0
Source project: https://github.com/WhoCares258/WasteSense — this temporary site
exists only to collect two independent annotations, then it is deleted.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    ap.add_argument("--out", type=Path, required=True, help="output folder (keep OUTSIDE this repo)")
    args = ap.parse_args()

    rows = list(csv.DictReader(args.sample.open(newline="", encoding="utf-8")))
    if len(rows) != 60:
        raise SystemExit(f"expected 60 sample rows, got {len(rows)}")
    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    cards = []
    for idx, r in enumerate(rows):
        src = REPO_ROOT / r["path"]
        if not src.exists():
            raise SystemExit(f"missing image: {src}")
        dst_name = f"{idx + 1:03d}.jpg"
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((MAX_DIM, MAX_DIM))
            im.save(img_dir / dst_name, quality=JPEG_QUALITY, optimize=True)
        opts = "".join(
            f'<label><input type="radio" name="cat_{idx}" value="{v}"> {lbl}</label>'
            for v, lbl in [("visual_ambiguity", "Visual Ambiguity"), ("mixed_materials", "Mixed Materials"),
                           ("possible_label_issue", "Possible Label Issue"),
                           ("clear_prediction_error", "Clear Prediction Error")]
        )
        cards.append(f"""
        <div class="card" data-dataset="{html.escape(r['dataset'])}" data-regime="{html.escape(r['regime'])}"
             data-run="{html.escape(r['run_name'])}" data-fold="{int(r['fold'])}" data-sidx="{int(r['sample_idx'])}"
             data-path="{html.escape(r['path'])}" data-true="{html.escape(r['true_label'])}"
             data-pred="{html.escape(r['pred_label'])}" data-conf="{float(r['confidence']):.4f}">
          <div class="meta"><b>#{idx + 1} / 60</b> | {html.escape(r['dataset'])}<br>
            True: <span class="t">{html.escape(r['true_label'])}</span> &rarr; Pred: <span class="p">{html.escape(r['pred_label'])}</span> ({100 * float(r['confidence']):.1f}%)</div>
          <img src="images/{dst_name}" alt="review image {idx + 1}" loading="lazy">
          <div class="opts">{opts}</div>
          <input class="note" type="text" placeholder="Optional note (e.g. cropped, transparent, both plausible)...">
        </div>""")

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WasteSense Error Review — please label 60 photos</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 0; background: #f7f7f9; }}
.bar {{ position: sticky; top: 0; background: #fff; padding: 12px; border-bottom: 1px solid #ddd; z-index: 5; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 14px; margin: 16px; }}
.card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 10px; }}
.card img {{ width: 100%; height: 240px; object-fit: contain; background: #111; border-radius: 4px; margin: 6px 0; }}
.meta {{ font-size: 13px; }} .t {{ color: #0b6e4f; font-weight: 700; }} .p {{ color: #b91c1c; font-weight: 700; }}
.opts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 4px; font-size: 12px; margin: 6px 0; }}
.note {{ width: 96%; padding: 4px; font-size: 12px; }}
button {{ padding: 8px 14px; font-weight: 600; cursor: pointer; }}
footer {{ text-align: center; color: #666; font-size: 12px; padding: 20px; }}
</style></head><body>
<div class="bar"><strong>WasteSense Error Review (60 photos)</strong>
<input id="annotator" placeholder="Your name, e.g. B1_Ali" style="padding:6px;">
<button onclick="exportCSV()">Download Annotations CSV</button>
<span id="status">0 / 60 labelled</span></div>
{GUIDE_HTML}
<div class="grid">{''.join(cards)}</div>
<footer>Temporary annotation page for a university research project. Photos: TrashNet (MIT), RealWaste &amp; MMoRWaD (CC BY 4.0). This page is deleted after labelling.</footer>
<script>
document.addEventListener('change', () => {{
  const done = document.querySelectorAll('.card input[type=radio]:checked').length;
  document.getElementById('status').textContent = done + ' / 60 labelled' + (done === 60 ? ' — done! Click Download above 🎉' : '');
}});
function csvCell(v) {{ return '"' + String(v ?? '').replace(/"/g, '""') + '"'; }}
function exportCSV() {{
  const ann = document.getElementById('annotator').value.trim() || 'annotator';
  const header = ['annotator','dataset','regime','run_name','fold','sample_idx','path','true_label','pred_label','confidence','category','note'];
  const rows = [header.map(csvCell).join(',')];
  document.querySelectorAll('.card').forEach(c => {{
    const checked = c.querySelector('input[type=radio]:checked');
    const note = c.querySelector('.note').value;
    rows.push([ann, c.dataset.dataset, c.dataset.regime, c.dataset.run, c.dataset.fold, c.dataset.sidx,
      c.dataset.path, c.dataset.true, c.dataset.pred, c.dataset.conf, checked ? checked.value : '', note].map(csvCell).join(','));
  }});
  const blob = new Blob([rows.join('\\n')], {{type: 'text/csv'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = 'error_review_' + ann + '.csv'; a.click();
}}
</script></body></html>"""
    (args.out / "index.html").write_text(page, encoding="utf-8")
    (args.out / "README.md").write_text(README, encoding="utf-8")
    total = sum(p.stat().st_size for p in img_dir.glob("*.jpg"))
    print(f"Wrote {args.out}/index.html + {len(rows)} images ({total / 1e6:.1f} MB) + README.md")


if __name__ == "__main__":
    main()
