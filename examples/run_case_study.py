"""End-to-end example: scenarios from data, three designs, comparison figures.

Run from the repository root::

    python examples/run_case_study.py [--size small|large] [--solver highs|gurobi]

Takes a few minutes for the large case with HiGHS.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pharmascpy import (  # noqa: E402
    SolverSettings,
    load_case,
    scenarios_from_history,
    solve,
)
from pharmascpy.plotting import (  # noqa: E402
    plot_cost_breakdown,
    plot_module_locations,
    plot_network,
    plot_scenario_summary,
    plot_total_cost,
    plot_variance_error,
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=["small", "large"], default="small")
    p.add_argument("--solver", default="highs")
    p.add_argument("--out", default="results/example")
    args = p.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    # 1. Scenarios from the historical demand series (cached from Medicare Part D).
    series = pd.read_csv(ROOT / "cases" / "demand_series_acetaminophen_codeine_2013_2023.csv")
    scen, mc, rec = scenarios_from_history(series["Total_30day_Fills"].to_numpy())
    print(f"recommended K = {rec.k}")
    print(scen.to_frame())
    plot_variance_error(rec, mc).savefig(out / "scenario_count.png", dpi=150)
    plot_scenario_summary(scen).savefig(out / "scenarios.png", dpi=150)

    # 2. Three designs.
    gap = 0.01 if args.size == "small" else 0.03
    settings = SolverSettings(args.solver, time_limit=1500, mip_gap=gap)
    central = load_case(ROOT / "cases" / f"{args.size}_centralized.yaml")
    dist = load_case(ROOT / "cases" / f"{args.size}_distributed.yaml")
    runs = {
        "Fixed\n(centralized)": solve(central, scen, "fixed", settings=settings),
        "Fixed-\ndistributed": solve(dist, scen, "fixed", settings=settings),
        "Mobile-\ndistributed": solve(dist, scen, "mobile", settings=settings),
    }
    for label, r in runs.items():
        print("\n" + label.replace("\n", " "))
        print(r.summary())
        r.save(out / label.replace("\n", "_").replace(" ", "_").lower())

    # 3. Figures.
    plot_total_cost(runs).savefig(out / "total_operational_cost.png", dpi=150, bbox_inches="tight")
    plot_cost_breakdown(runs).savefig(
        out / "cost_breakdown_by_category.png", dpi=150, bbox_inches="tight"
    )
    mobile = runs["Mobile-\ndistributed"]
    plot_module_locations(mobile).savefig(
        out / "module_locations.png", dpi=150, bbox_inches="tight"
    )
    plot_network(dist, mobile, period=dist.periods).savefig(
        out / "network_last_period.png", dpi=150, bbox_inches="tight"
    )
    print(f"\nall outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
