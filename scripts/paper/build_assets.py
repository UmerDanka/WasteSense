"""Generate LaTeX table fragments and publication figures for WasteSense.

Reads structured outputs from ``audit/`` and ``results/`` and writes:
- ``Paper/generated/tab_*.tex`` for inclusion via ``\\input{generated/...}``
- ``Paper/Figure/*.pdf`` vector figures

This Phase 0 scaffold verifies paths and reports available inputs; table and
figure generators will be populated as Phase 1-3 outputs land.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = REPO_ROOT / "audit"
RESULTS_DIR = REPO_ROOT / "results"
GENERATED_DIR = REPO_ROOT / "Paper" / "generated"
FIGURE_DIR = REPO_ROOT / "Paper" / "Figure"


def ensure_dirs() -> None:
    """Ensure paper output directories exist."""
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def inspect_inputs() -> dict[str, object]:
    """Inspect available audit summaries and experiment result files."""
    audit_summaries = sorted(
        str(p.relative_to(REPO_ROOT))
        for p in AUDIT_DIR.rglob("*.json")
    ) if AUDIT_DIR.exists() else []

    result_files = sorted(
        str(p.relative_to(REPO_ROOT))
        for p in RESULTS_DIR.rglob("*.json")
    ) if RESULTS_DIR.exists() else []

    existing_tabs = sorted(
        str(p.relative_to(REPO_ROOT))
        for p in GENERATED_DIR.glob("tab_*.tex")
    ) if GENERATED_DIR.exists() else []

    return {
        "repo_root": str(REPO_ROOT),
        "paper_tex_exists": (REPO_ROOT / "Paper" / "WasteSense.tex").exists(),
        "generated_dir": str(GENERATED_DIR),
        "figure_dir": str(FIGURE_DIR),
        "audit_json_count": len(audit_summaries),
        "audit_jsons": audit_summaries,
        "result_json_count": len(result_files),
        "generated_tables": existing_tabs,
    }


def build_tables() -> list[Path]:
    """Generate LaTeX table fragments into ``Paper/generated/``."""
    ensure_dirs()
    written: list[Path] = []
    # Phase 1-3 table builders will populate tab_datasets.tex, tab_audit.tex,
    # tab_benchmark.tex, tab_ablations.tex, and tab_per_class.tex here.
    return written


def build_figures() -> list[Path]:
    """Generate publication vector figures into ``Paper/Figure/``."""
    ensure_dirs()
    written: list[Path] = []
    # Phase 1-3 figure builders will output crisp PDF figures here.
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build LaTeX tables and figures for WasteSense."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify directories and report available audit/results inputs.",
    )
    parser.add_argument(
        "--tables",
        action="store_true",
        help="Generate LaTeX table fragments into Paper/generated/.",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Generate publication vector figures into Paper/Figure/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()

    if args.check or (not args.tables and not args.figures):
        summary = inspect_inputs()
        print(json.dumps(summary, indent=2))

    if args.tables:
        tables = build_tables()
        print(f"Generated {len(tables)} table(s) in {GENERATED_DIR}")

    if args.figures:
        figures = build_figures()
        print(f"Generated {len(figures)} figure(s) in {FIGURE_DIR}")


if __name__ == "__main__":
    main()
