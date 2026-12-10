"""Select the defined 60-error sample for the 2-annotator review (#57, #78).

From the primary model (EVA-02@448, primary group-CV, seed 42) out-of-fold
errors in each dataset, take 20 per dataset:
  1. the 10 highest-confidence errors overall, then
  2. 10 more round-robin over the 5 most frequent true->pred confusion
     pairs (highest-confidence error first within a pair each round),
deduplicating by (fold, sample_idx) and back-filling by confidence.
Deterministic: ties broken by confidence desc, then fold/sample_idx asc.
Selection source is recorded per row. See docs/error_review_annotation_guide.md.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN = "eva02_base_448_full_ft_r448_s42"
REGIMES = {
    "trashnet": "group_sscd060_dino084_5fold",
    "realwaste": "group_sscd060_dino084_5fold",
    "mmorwad": "group_item_5fold",
}
PER_DATASET = 20
TOP_CONF = 10
TOP_PAIRS = 5


def lazy_key(r: dict) -> tuple:
    return (-float(r["confidence"]), int(r["fold"]), int(r["sample_idx"]))


def main() -> None:
    out_rows: list[dict] = []
    rule = {
        "run_name": RUN,
        "per_dataset": PER_DATASET,
        "highest_confidence_per_dataset": TOP_CONF,
        "frequent_pairs_per_dataset": TOP_PAIRS,
        "rule": "top-confidence errors + round-robin over most frequent "
                "true->pred pairs (highest confidence first), deduped, "
                "back-filled by confidence; tie-break fold/sample_idx",
    }
    for dataset, regime in REGIMES.items():
        errs: list[dict] = []
        for fold in range(5):
            pred_csv = REPO_ROOT / "results" / dataset / regime / RUN / f"fold_{fold}" / "test_predictions.csv"
            for r in csv.DictReader(pred_csv.open(newline="", encoding="utf-8")):
                if r["true_label"] == r["pred_label"]:
                    continue
                errs.append({
                    "dataset": dataset, "regime": regime, "run_name": RUN,
                    "fold": fold, "sample_idx": int(r["sample_idx"]), "path": r["path"],
                    "true_label": r["true_label"], "pred_label": r["pred_label"],
                    "confidence": float(r["confidence"]),
                })
        pair_counts = Counter((r["true_label"], r["pred_label"]) for r in errs)
        top_pairs = [p for p, _ in sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_PAIRS]]
        by_pair = {p: sorted((r for r in errs if (r["true_label"], r["pred_label"]) == p), key=lazy_key)
                   for p in top_pairs}

        picked: list[dict] = []
        seen: set[tuple[int, int]] = set()

        def take(r: dict, source: str) -> None:
            key = (r["fold"], r["sample_idx"])
            if key not in seen and len(picked) < PER_DATASET:
                seen.add(key)
                picked.append({**r, "selection_source": source})

        for r in sorted(errs, key=lazy_key)[:TOP_CONF]:
            take(r, "highest_confidence")
        # Round-robin over frequent pairs until the dataset quota is filled.
        depth = 0
        while len(picked) < PER_DATASET:
            progressed = False
            for p in top_pairs:
                if depth < len(by_pair[p]):
                    progressed = True
                    take(by_pair[p][depth], f"frequent_pair:{p[0]}->{p[1]}")
                    if len(picked) >= PER_DATASET:
                        break
            depth += 1
            if not progressed:
                break
        for r in sorted(errs, key=lazy_key):  # back-fill by confidence if short
            if len(picked) >= PER_DATASET:
                break
            take(r, "fill_highest_confidence")
        if len(picked) != PER_DATASET:
            raise SystemExit(f"{dataset}: picked {len(picked)} != {PER_DATASET}")
        out_rows.extend(picked)
        print(f"{dataset}: {len(picked)} errors, pairs={Counter((r['true_label'], r['pred_label']) for r in picked).most_common()}")

    out_csv = REPO_ROOT / "results" / "summary" / "error_review_sample60.csv"
    fields = ["dataset", "regime", "run_name", "fold", "sample_idx", "path",
              "true_label", "pred_label", "confidence", "selection_source"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    out_json = REPO_ROOT / "results" / "summary" / "error_review_sample60.json"
    out_json.write_text(json.dumps({"rule": rule, "n": len(out_rows)}, indent=2), encoding="utf-8")
    print(f"Wrote {len(out_rows)} rows -> {out_csv} (+ .json rule)")


if __name__ == "__main__":
    main()
