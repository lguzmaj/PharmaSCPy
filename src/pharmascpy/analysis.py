"""Multi-solve studies built on top of :func:`pharmascpy.solve.solve`."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pandas as pd

from pharmascpy.case import CaseStudy, Strategy
from pharmascpy.model import Formulation
from pharmascpy.results import SolveResult
from pharmascpy.scenarios import MonteCarloDemand, ScenarioSet, discretize_sigma_bounds
from pharmascpy.solve import NoSolutionError, SolverSettings, solve


def scenario_reduction_sweep(
    case: CaseStudy,
    mc: MonteCarloDemand,
    strategy: Strategy | str = Strategy.MOBILE,
    ks: Sequence[int] = (5, 4, 3, 2, 1),
    settings: SolverSettings | None = None,
    formulation: Formulation | str = Formulation.LINEAR,
    legacy_factors: bool = True,
    on_result: Callable[[int, SolveResult | None], None] | None = None,
) -> pd.DataFrame:
    """Re-solve the case with ``k`` scenarios for every ``k`` in ``ks``.

    Returns one row per ``k`` with the objective, the objective without the
    activation charge, active-node count, total shortage, expected number of
    relocations and solve time.  Rows for failed solves carry ``NaN`` values.
    """
    rows = []
    for k in ks:
        scen: ScenarioSet = discretize_sigma_bounds(mc.samples, mc.baseline, int(k))
        if legacy_factors:
            scen = scen.with_legacy_operational_factors()
        try:
            res: SolveResult | None = solve(case, scen, strategy, formulation, settings)
        except NoSolutionError as exc:
            res = None
            rows.append({"k": k, "status": str(exc), "total_cost": float("nan")})
        if res is not None:
            rows.append(
                {
                    "k": k,
                    "status": res.outcome.termination,
                    "total_cost": res.total_expected,
                    "cost_without_activation": res.expected_operational,
                    "num_active": len(res.active_nodes),
                    "active_nodes": ",".join(res.active_nodes),
                    "total_shortage_kg": res.total_shortage,
                    "total_production_kg": float(
                        res.production.loc[
                            res.production["echelon"] == "tableting", "quantity_kg"
                        ].sum()
                    ),
                    "expected_moves": res.expected_moves,
                    "gap": res.outcome.gap,
                    "solve_time_s": res.outcome.wall_time,
                }
            )
        if on_result is not None:
            on_result(int(k), res)
    df = pd.DataFrame(rows)
    if "cost_without_activation" in df and len(df):
        ref = df["cost_without_activation"].dropna()
        if len(ref):
            df["cost_change_vs_first_pct"] = (
                (df["cost_without_activation"] - ref.iloc[0]) / ref.iloc[0] * 100
            )
    return df
