"""Scenario demand tables derived from the nominal profile of a case."""

from __future__ import annotations

import pandas as pd

from pharmascpy.case import CaseStudy
from pharmascpy.scenarios import ScenarioSet


def scenario_demand(
    case: CaseStudy, scenarios: ScenarioSet
) -> dict[tuple[str, str, int, str], float]:
    """Demand in kg keyed by (drug product, distribution center, period, scenario label).

    ``demand = base[dp][dc] * seasonal[dc][t-1] * multiplier[sc]``, truncated
    to whole kg when ``case.demand.round_down`` is set (the notebook behaviour).
    """
    out: dict[tuple[str, str, int, str], float] = {}
    base, seasonal, round_down = case.demand.base, case.demand.seasonal, case.demand.round_down
    for s in scenarios:
        for dp, per_dc in base.items():
            for dc, nominal in per_dc.items():
                for t in case.period_index:
                    value = nominal * seasonal[dc][t - 1] * s.demand_multiplier
                    if round_down:
                        value = float(int(value))
                    out[(dp, dc, t, s.label)] = max(value, 0.0)
    return out


def demand_frame(case: CaseStudy, scenarios: ScenarioSet) -> pd.DataFrame:
    """Same information as :func:`scenario_demand` as a tidy DataFrame."""
    rows = [
        {"product": dp, "distribution_center": dc, "period": t, "scenario": sc, "demand_kg": v}
        for (dp, dc, t, sc), v in scenario_demand(case, scenarios).items()
    ]
    return pd.DataFrame(rows)
