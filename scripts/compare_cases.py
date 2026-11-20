"""Draw the two benchmark figures from cost_breakdown JSON files.

Replaces ``psc_cost_comparison.ipynb``.  Example::

    python scripts/compare_cases.py "PharmaSCPy/Case Study Comparison" --out figures/large
    python scripts/compare_cases.py results/legacy_reproduction --prefix cost_breakdown_large_ --out figures/new
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharmascpy.plotting import cost_table, plot_cost_breakdown, plot_total_cost  # noqa: E402
from pharmascpy.results import load_legacy_cost_breakdown  # noqa: E402

DEFAULT_ORDER = [
    ("fixed_centralized", "Fixed\n(centralized)"),
    ("fixed_dist", "Fixed-\ndistributed"),
    ("mobile", "Mobile-\ndistributed"),
]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("folder", help="folder containing the cost_breakdown JSON files")
    p.add_argument("--prefix", default="cost_breakdown_")
    p.add_argument("--out", default="figures")
    p.add_argument("--dpi", type=int, default=150)
    args = p.parse_args()

    folder = Path(args.folder)
    data = {}
    for key, label in DEFAULT_ORDER:
        path = folder / f"{args.prefix}{key}.json"
        if path.exists():
            data[label] = load_legacy_cost_breakdown(path)
    if not data:
        print(f"no {args.prefix}*.json files in {folder}")
        return 1

    table = cost_table(data)
    totals = table.sum(axis=0) / 1e6
    print(table.round(0).to_string())
    print()
    for label, t in totals.items():
        print(f"{label.replace(chr(10), ' '):>24s}: ${t:7.2f} M")
    labels = list(totals.index)
    for i in range(len(labels) - 1):
        a, b = totals.iloc[i], totals.iloc[i + 1]
        print(
            f"{labels[i].replace(chr(10), ' ')} -> {labels[i + 1].replace(chr(10), ' ')}: {-(a - b) / a * 100:+.1f}%"
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_total_cost(data).savefig(
        out / "total_operational_cost.png", dpi=args.dpi, bbox_inches="tight"
    )
    plot_cost_breakdown(data).savefig(
        out / "cost_breakdown_by_category.png", dpi=args.dpi, bbox_inches="tight"
    )
    print(f"\nfigures written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
