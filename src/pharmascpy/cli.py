"""Command-line entry point: ``pharmascpy validate|solve|scenarios``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pharmascpy.case import Strategy
from pharmascpy.io import load_case, load_scenarios, save_scenarios
from pharmascpy.model import Formulation
from pharmascpy.scenarios import ScenarioSet, scenarios_from_history
from pharmascpy.solve import SolverSettings, solve


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pharmascpy", description="Pharmaceutical supply-chain design under uncertainty."
    )
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("validate", help="check a case file and report every problem")
    v.add_argument("case")

    s = sub.add_parser("solve", help="solve a case under a strategy and write results")
    s.add_argument("case")
    s.add_argument(
        "--scenarios", help="scenario set file (YAML/JSON); default: one nominal scenario"
    )
    s.add_argument("--strategy", choices=[x.value for x in Strategy], default="fixed")
    s.add_argument("--formulation", choices=[x.value for x in Formulation], default="linear")
    s.add_argument("--solver", default="highs")
    s.add_argument("--time-limit", type=float)
    s.add_argument("--mip-gap", type=float)
    s.add_argument("--threads", type=int)
    s.add_argument("--tee", action="store_true", help="stream the solver log")
    s.add_argument("--out", help="directory for summary.json and the result tables")
    s.add_argument("--legacy-json", help="also write a cost_breakdown JSON to this path")
    s.add_argument("--legacy-label", help="'case' field for the legacy JSON")

    g = sub.add_parser("scenarios", help="build a scenario set from a yearly demand series CSV")
    g.add_argument("series", help="CSV with one row per year")
    g.add_argument("--column", default="Total_30day_Fills")
    g.add_argument(
        "--no-legacy-factors",
        action="store_true",
        help="demand multipliers only, no capacity/cost factors",
    )
    g.add_argument(
        "--k", type=int, help="number of scenarios (default: recommend by variance error)"
    )
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--samples", type=int, default=10_000)
    g.add_argument("--out", required=True, help="output scenario file (YAML/JSON)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "validate":
        case = load_case(args.case)
        print(
            f"{case.name}: OK ({len(case.network.nodes)} nodes, {len(case.network.edges)} edges, {case.periods} periods)"
        )
        return 0

    if args.command == "solve":
        case = load_case(args.case)
        scen = load_scenarios(args.scenarios) if args.scenarios else ScenarioSet.deterministic()
        settings = SolverSettings(
            args.solver, args.time_limit, args.mip_gap, args.threads, args.tee
        )
        result = solve(case, scen, args.strategy, args.formulation, settings)
        print(result.summary())
        if args.out:
            print(f"results written to {result.save(args.out)}")
        if args.legacy_json:
            print(
                f"legacy JSON written to {result.to_legacy_json(args.legacy_json, args.legacy_label)}"
            )
        return 0

    if args.command == "scenarios":
        import pandas as pd

        series = pd.read_csv(args.series)
        scen, mc, rec = scenarios_from_history(
            series[args.column].to_numpy(),
            k=args.k,
            seed=args.seed,
            n_samples=args.samples,
            legacy_factors=not args.no_legacy_factors,
        )
        if rec is not None:
            print(rec.table.to_string(index=False))
            print(f"recommended k = {rec.k}")
        print(scen.to_frame().to_string())
        print(f"scenario set written to {save_scenarios(scen, Path(args.out))}")
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
