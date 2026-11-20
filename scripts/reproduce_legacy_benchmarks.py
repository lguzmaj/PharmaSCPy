"""Re-solve the six original notebook configurations and compare with their JSON baselines.

Usage (from the repository root)::

    python scripts/reproduce_legacy_benchmarks.py [--solver gurobi|highs] [--formulation linear|bilinear]
                                                  [--only small_centralized,...] [--out results/legacy_reproduction]

Writes, per configuration, a ``cost_breakdown_<label>.json`` in the legacy
schema plus the full result tables, and prints a comparison table at the end.
The notebooks stopped at a relative MIP gap (3 % large, 1 % small), so totals
are expected to agree within that tolerance rather than exactly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharmascpy.io import load_case, load_scenarios  # noqa: E402
from pharmascpy.solve import SolverSettings, solve  # noqa: E402

RUNS = [
    # label, case file, strategy, legacy folder, legacy json, gap used by the notebook
    (
        "small_fixed_centralized",
        "small_centralized",
        "fixed",
        "Small Case Study",
        "cost_breakdown_fixed_centralized.json",
        0.01,
    ),
    (
        "small_fixed_dist",
        "small_distributed",
        "fixed",
        "Small Case Study",
        "cost_breakdown_fixed_dist.json",
        0.01,
    ),
    (
        "small_mobile",
        "small_distributed",
        "mobile",
        "Small Case Study",
        "cost_breakdown_mobile.json",
        0.01,
    ),
    (
        "large_fixed_centralized",
        "large_centralized",
        "fixed",
        "Case Study Comparison",
        "cost_breakdown_fixed_centralized.json",
        0.03,
    ),
    (
        "large_fixed_dist",
        "large_distributed",
        "fixed",
        "Case Study Comparison",
        "cost_breakdown_fixed_dist.json",
        0.03,
    ),
    (
        "large_mobile",
        "large_distributed",
        "mobile",
        "Case Study Comparison",
        "cost_breakdown_mobile.json",
        0.03,
    ),
]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--solver", default="gurobi")
    p.add_argument("--formulation", default="linear")
    p.add_argument("--time-limit", type=float, default=1500)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--only", help="comma-separated labels to run")
    p.add_argument("--out", default="results/legacy_reproduction")
    p.add_argument("--tee", action="store_true")
    args = p.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    scen = load_scenarios(ROOT / "cases" / "scenarios_acetaminophen_codeine_k5.yaml")
    only = set(args.only.split(",")) if args.only else None

    rows = []
    for label, case_name, strategy, folder, json_name, gap in RUNS:
        if only and label not in only:
            continue
        case = load_case(ROOT / "cases" / f"{case_name}.yaml")
        baseline = json.loads((ROOT / "PharmaSCPy" / folder / json_name).read_text())
        settings = SolverSettings(
            args.solver, time_limit=args.time_limit, mip_gap=gap, threads=args.threads, tee=args.tee
        )
        print(
            f"\n=== {label}: {case_name} / {strategy} / {args.formulation} / {args.solver} (gap {gap:.0%}) ===",
            flush=True,
        )
        t0 = time.time()
        res = solve(case, scen, strategy, args.formulation, settings)
        res.save(out_dir / label)
        res.to_legacy_json(out_dir / f"cost_breakdown_{label}.json", baseline["case"])
        print(res.summary(), flush=True)
        diff = (res.total_expected - baseline["total_expected"]) / baseline["total_expected"] * 100
        rows.append(
            {
                "label": label,
                "termination": res.outcome.termination,
                "gap": res.outcome.gap,
                "time_s": time.time() - t0,
                "new_total": res.total_expected,
                "legacy_total": baseline["total_expected"],
                "diff_pct": diff,
                "new_activation": res.activation_cost,
                "legacy_activation": baseline["activation_cost"],
                "new_active": len(res.active_nodes),
            }
        )
        print(
            f"--> total {res.total_expected:,.0f} vs legacy {baseline['total_expected']:,.0f}  ({diff:+.2f}%)  in {time.time() - t0:.0f}s",
            flush=True,
        )

    print("\n\n==================== SUMMARY ====================")
    print(
        f"{'label':<26}{'term':<14}{'gap':>7}{'time s':>8}{'new total':>16}{'legacy total':>16}{'diff %':>8}{'act new/old':>14}"
    )
    for r in rows:
        gap = f"{r['gap'] * 100:.2f}%" if r["gap"] is not None else "n/a"
        print(
            f"{r['label']:<26}{r['termination']:<14}{gap:>7}{r['time_s']:>8.0f}{r['new_total']:>16,.0f}"
            f"{r['legacy_total']:>16,.0f}{r['diff_pct']:>8.2f}{r['new_activation'] / 1e6:>7.1f}/{r['legacy_activation'] / 1e6:<6.1f}"
        )
    (out_dir / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
