"""Generate examples/case_study_walkthrough.ipynb (kept as a script so the notebook is reproducible)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(
    """
# PharmaSCPy walkthrough: centralized, fixed-distributed and mobile designs

This notebook reproduces the small case study benchmark with the package instead of the
original 26-cell notebooks. Every number comes from a YAML case file or a scenario file;
nothing about the model is defined here.

Run it top to bottom. It uses the open-source HiGHS solver and takes well under a minute.
"""
)
code(
    """
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from pharmascpy import SolverSettings, load_case, scenarios_from_history, solve
from pharmascpy.plotting import (
    plot_cost_breakdown, plot_module_locations, plot_network,
    plot_scenario_distribution, plot_scenario_summary, plot_total_cost, plot_variance_error,
)
"""
)
md("## 1. Demand scenarios from the Medicare Part D history")
code(
    """
series = pd.read_csv(ROOT / "cases" / "demand_series_acetaminophen_codeine_2013_2023.csv")
scen, mc, rec = scenarios_from_history(series["Total_30day_Fills"].to_numpy())
print(f"recommended number of scenarios: {rec.k}")
scen.to_frame()
"""
)
code(
    """
plot_variance_error(rec, mc);
plot_scenario_summary(scen);
plot_scenario_distribution(mc, scen);
"""
)
md(
    """
The set above is identical to `cases/scenarios_acetaminophen_codeine_k5.yaml`, which the
regression tests compare against the notebook outputs. Load that file instead if you
do not want to rerun the sampling.
"""
)
md("## 2. Three designs")
code(
    """
settings = SolverSettings("highs", time_limit=600, mip_gap=0.01)
central = load_case(ROOT / "cases" / "small_centralized.yaml")
dist = load_case(ROOT / "cases" / "small_distributed.yaml")

runs = {
    "Fixed\\n(centralized)": solve(central, scen, "fixed", settings=settings),
    "Fixed-\\ndistributed": solve(dist, scen, "fixed", settings=settings),
    "Mobile-\\ndistributed": solve(dist, scen, "mobile", settings=settings),
}
for label, r in runs.items():
    print(label.replace("\\n", " "), f"-> ${r.total_expected:,.0f}  ({r.outcome.termination}, {r.outcome.wall_time:.1f}s)")
"""
)
code(
    """
print(runs["Mobile-\\ndistributed"].summary())
"""
)
md("## 3. Compare")
code(
    """
plot_total_cost(runs);
plot_cost_breakdown(runs);
"""
)
md("## 4. Look at the mobile design")
code(
    """
mobile = runs["Mobile-\\ndistributed"]
mobile.module_moves
"""
)
code(
    """
plot_module_locations(mobile);
plot_network(dist, mobile, scenario="SC5", period=6);
"""
)
md(
    """
## 5. Save

`SolveResult.save` writes a `summary.json` and one CSV per table; `to_legacy_json`
writes the `cost_breakdown_<case>.json` file the original comparison notebook reads.
"""
)
code(
    """
out = ROOT / "results" / "walkthrough"
for label, r in runs.items():
    r.save(out / label.replace("\\n", "_").replace(" ", "_").lower())
mobile.to_legacy_json(out / "cost_breakdown_mobile.json", "mobile")
sorted(p.name for p in out.iterdir())
"""
)

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
target = Path(__file__).with_name("case_study_walkthrough.ipynb")
nbf.write(nb, target)
print(f"wrote {target}")
