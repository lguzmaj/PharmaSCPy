"""Generate examples/tutorial_step_by_step.ipynb (kept as a script so the notebook is reproducible).

Run from the repository root, then execute the notebook to fill in the outputs::

    python examples/_build_tutorial_notebook.py
    jupyter nbconvert --to notebook --execute --inplace examples/tutorial_step_by_step.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# =============================================================================
md(
    """
# PharmaSCPy, step by step

This notebook walks through the `pharmascpy` package one piece at a time: what each
object is, what it holds, and how the pieces connect. It uses the **small case study**
and the free **HiGHS** solver, so it runs in about two minutes with no licence.

## The big picture

The original notebooks did everything in one long file: data, model, solve, cost
breakdown and plots. The package splits that work into separate steps:

```
cases/small_distributed.yaml ──► CaseStudy ──┐
                                             ├──► build_model() ──► Pyomo model ──► solve_model() ──► SolveResult
cases/scenarios_..._k5.yaml ──► ScenarioSet ─┘                                                         │
                                                                     tables, plots, JSON  ◄────────────┘
            solve(case, scenarios, strategy) does the three model steps in one call
```

| Step | What you learn | Old notebook cells |
|---|---|---|
| 0 | Setup | – |
| 1 | The **case**: network, capacities, costs, demand in one YAML file | 0, 7, 8, 11 |
| 2 | **Validation**: how mistakes in a case are reported | – |
| 3 | **Scenarios**: the file, and how it is generated from Medicare data | 1–6 |
| 4 | The **Pyomo model**: build it and look inside | 8, 12–14 |
| 5 | **Solve** with HiGHS | 15 |
| 6 | **Results**: costs, flows, module moves, service | 16, 18–22 |
| 7 | Compare the **three designs** | `psc_cost_comparison` |
| 8 | Check against the **original notebooks**, and why the MIP gap matters | 17 |
| 9 | **What-if studies**: change a parameter, change the number of scenarios | 24, 25 |
| 10 | **Save** results | 17 |
| 11 | Optional: **Gurobi** and the original bilinear formulation | 15 |
| 12 | The **command line** | – |
| 13 | Where to go next | – |

Cell-by-cell mapping of the old notebooks: [docs/migration.md](../docs/migration.md).
The equations: [docs/formulation.md](../docs/formulation.md).
"""
)

# =============================================================================
md(
    """
## Step 0. Setup

The clean way to use the package is to install it once in your environment, from the
repository root:

```bash
python -m pip install -e ".[dev]"      # -e = editable: changes in src/ take effect immediately
```

The cell below works either way: it imports the installed package, or falls back to the
`src/` folder when the package is not installed.
"""
)
code(
    """
import sys
from pathlib import Path

# Find the repository root (the folder that holds pyproject.toml), wherever Jupyter started.
ROOT = Path.cwd().resolve()
while not (ROOT / "pyproject.toml").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent

try:
    import pharmascpy
except ImportError:  # not installed: use the source folder directly
    sys.path.insert(0, str(ROOT / "src"))
    import pharmascpy

print("pharmascpy", pharmascpy.__version__, "loaded from", Path(pharmascpy.__file__).parent)
"""
)
code(
    """
import copy

import pandas as pd
import pyomo.environ as pyo

from pharmascpy import (
    COST_CATEGORIES,
    CaseValidationError,
    ScenarioSet,
    SolverSettings,
    build_model,
    discretize_sigma_bounds,
    extract_results,
    load_case,
    load_legacy_cost_breakdown,
    load_scenarios,
    monte_carlo_demand,
    recommend_scenario_count,
    save_case,
    scenarios_from_history,
    solve,
    solve_model,
)
from pharmascpy.plotting import (
    cost_table,
    plot_cost_breakdown,
    plot_module_locations,
    plot_network,
    plot_scenario_distribution,
    plot_scenario_summary,
    plot_service,
    plot_total_cost,
    plot_variance_error,
)

pd.options.display.float_format = "{:,.2f}".format
pd.options.display.max_rows = 60

CASES = ROOT / "cases"
OUT = ROOT / "results" / "tutorial"  # results/ is git-ignored
"""
)
md("Which solvers can this environment use?")
code(
    """
from pyomo.contrib.appsi.solvers.highs import Highs

HAS_HIGHS = bool(Highs().available())
HAS_GUROBI = bool(pyo.SolverFactory("gurobi").available(exception_flag=False))
print("HiGHS  (free, installed with the package):", HAS_HIGHS)
print("Gurobi (needs a licence, optional):       ", HAS_GUROBI)
"""
)

# =============================================================================
md(
    """
## Step 1. A case is a YAML file

**Before:** sets were typed in cell 0, parameters and coordinates in cell 7, seasonal
demand in cell 8, and the edges came from an Excel workbook in cell 11. Each of the six
notebooks had its own copy.

**Now:** one plain-text file per network holds all of it. Open
[cases/small_distributed.yaml](../cases/small_distributed.yaml) in the editor; these are
its sections:
"""
)
code(
    """
case_path = CASES / "small_distributed.yaml"
lines = case_path.read_text(encoding="utf-8").splitlines()
sections = [line for line in lines if line and not line.startswith((" ", "-"))]
print("\\n".join(sections))
print(f"\\n({len(lines)} lines in total)")
"""
)
md(
    """
`load_case` reads the file into a `CaseStudy` object and checks it (Step 2). Every
section of the file becomes an attribute: `case.network`, `case.materials`,
`case.capacities`, `case.utility_rates`, `case.costs`, `case.demand`.
"""
)
code(
    """
case = load_case(case_path)
net = case.network

print(case.name, "-", case.description)
print("periods:", case.periods, "   big_m_flow (kg):", case.big_m_flow)
pd.Series(
    {
        "suppliers": net.suppliers,
        "synthesis modules": net.synthesis_sites,
        "tableting sites": net.tableting_sites,
        "warehouses": net.warehouses,
        "distribution centers": net.distribution_centers,
        "candidate module locations": net.candidate_locations,
    }
).to_frame("nodes")
"""
)
md("Parameters are plain Python dictionaries, so they are easy to put in a table:")
code(
    """
pd.DataFrame(
    {
        "capacity (kg API/period)": case.capacities.synthesis,
        "cost ($/kg API)": case.costs.synthesis,
        "electricity (kWh/kg)": case.utility_rates.electricity_synthesis,
        "starts at": net.initial_module_location,
    }
)
"""
)
code(
    """
c = case.costs
pd.Series(
    {
        "transport ($/kg/km)": c.transport,
        "module relocation ($/km)": c.module_relocation_per_km,
        "node activation ($ per node)": c.node_activation,
        "shortage penalty ($/kg)": c.shortage_penalty,
        "excess penalty ($/kg)": c.excess_penalty,
        "electricity ($/kWh)": c.electricity,
        "cold utility ($/kJ)": c.cold_utility,
        "hot utility ($/kJ)": c.hot_utility,
    }
).map("{:g}".format).to_frame("value")
"""
)
md(
    """
### Centralized vs distributed is just a different file

In the notebooks, "centralized" and "distributed" were separate notebooks. Here they are
two case files with the same structure and different nodes:
"""
)
code(
    """
central = load_case(CASES / "small_centralized.yaml")


def node_counts(c):
    n = c.network
    return {
        "suppliers": len(n.suppliers),
        "synthesis modules": len(n.synthesis_sites),
        "tableting": len(n.tableting_sites),
        "warehouses": len(n.warehouses),
        "distribution centers": len(n.distribution_centers),
        "candidate locations": len(n.candidate_locations),
        "edges": len(n.edges),
    }


pd.DataFrame({"small_centralized": node_counts(central), "small_distributed": node_counts(case)})
"""
)
md("The network on a map (drawn with cartopy when it is installed, plain axes otherwise):")
code(
    """
plot_network(case);
"""
)
md(
    """
Distances come from the coordinates with the haversine formula, as in the notebooks.
These are the distances a module travels when it relocates:
"""
)
code(
    """
from pharmascpy.geo import distance_matrix

km = distance_matrix(net.coordinates)
locs = net.candidate_locations
pd.DataFrame({a: {b: km[(a, b)] for b in locs} for a in locs}).round(0)
"""
)
md(
    """
### Demand

The case stores the **nominal** demand: a base amount per distribution center times a
seasonal factor per period. Scenarios (Step 3) multiply it. With a single scenario of
multiplier 1 you see the nominal profile, in kg per period:
"""
)
code(
    """
from pharmascpy.demand import demand_frame

nominal = demand_frame(case, ScenarioSet.deterministic())
nominal.pivot_table(index="distribution_center", columns="period", values="demand_kg")
"""
)

# =============================================================================
md(
    """
## Step 2. Validation catches mistakes early

In a notebook, a missing coordinate or a misspelled node showed up as a `KeyError`
somewhere deep inside the Pyomo model. `load_case` runs `case.validate()` first, and
validation lists **every** problem at once.

Below, a copy of the case gets four mistakes on purpose:
"""
)
code(
    """
broken = copy.deepcopy(case)  # never edit the original by accident
del broken.network.coordinates["DC3"]  # 1. a node without coordinates
broken.network.edges.append(("DC1", "S1"))  # 2. an edge going backwards
broken.materials.synthesis_yield["API1"] = 1.2  # 3. a yield above 100 %
broken.demand.seasonal["DC2"] = broken.demand.seasonal["DC2"][:-1]  # 4. one period short

try:
    broken.validate()
except CaseValidationError as err:
    print(err)
"""
)

# =============================================================================
md(
    """
## Step 3. Scenarios

A `ScenarioSet` is the list of demand scenarios with their probabilities. Each scenario
also carries the operational factors the notebooks attached to it (synthesis capacity,
raw-material, transport and energy cost multipliers).

The scenario file does not depend on the network, so **the same file is used with every
case**.
"""
)
code(
    """
scen = load_scenarios(CASES / "scenarios_acetaminophen_codeine_k5.yaml")
print(len(scen), "scenarios, probabilities sum to", round(sum(scen.probabilities.values()), 4))

columns = [
    "name", "probability", "demand_multiplier", "synthesis_capacity_factor",
    "raw_material_cost_multiplier", "transport_cost_multiplier", "energy_cost_multiplier",
]
table = pd.DataFrame([s.to_dict() for s in scen]).set_index("label")[columns]
with pd.option_context("display.float_format", "{:.4f}".format):  # show all 4 decimals
    display(table)
"""
)
md("Total demand (kg, summed over distribution centers) that the model sees in each scenario:")
code(
    """
demand_frame(case, scen).pivot_table(
    index="scenario", columns="period", values="demand_kg", aggfunc="sum"
)
"""
)
md(
    """
### Where the scenario file comes from

This is the pipeline of notebook cells 1–6, one function per step:

1. `monte_carlo_demand`: fit a normal distribution to the year-over-year changes of the
   historical series and sample next year's demand.
2. `recommend_scenario_count`: pick the number of scenarios K whose variance error is
   closest to 10 %.
3. `discretize_sigma_bounds`: cut the samples at standard-deviation bounds into K
   scenarios.
4. `.with_legacy_operational_factors()`: attach the capacity and cost multipliers.

The input is the national series built from the Medicare Part D files (cells 1–2),
saved once so you do not need the large raw CSVs:
"""
)
code(
    """
series = pd.read_csv(CASES / "demand_series_acetaminophen_codeine_2013_2023.csv")
series[["Year", "Total_30day_Fills", "YoY_Fills_Pct"]]
"""
)
md(
    """
To rebuild this table from the raw CMS files, use
`pharmascpy.data.medicare.national_series("ACETAMINOPHEN WITH CODEINE", range(2013, 2024), data_dir)`.
"""
)
code(
    """
mc = monte_carlo_demand(series["Total_30day_Fills"].to_numpy(), n_samples=10_000, seed=42)
print(f"baseline (last year): {mc.baseline:,.0f} fills")
print(f"year-over-year change: mean {mc.yoy_mean_pct:.2f} %, std {mc.yoy_std_pct:.2f} %")
pd.Series(mc.summary()).map("{:,.0f}".format).to_frame("sampled next-year demand")
"""
)
code(
    """
rec = recommend_scenario_count(mc.samples, threshold_pct=10.0)
print("recommended number of scenarios K =", rec.k)
rec.table.head(8)
"""
)
code(
    """
plot_variance_error(rec, mc);
"""
)
code(
    """
demand_only = discretize_sigma_bounds(mc.samples, mc.baseline, rec.k)
rebuilt = demand_only.with_legacy_operational_factors()
with pd.option_context("display.float_format", "{:,.4f}".format):
    display(rebuilt.to_frame())
"""
)
md("The rebuilt set is identical to the file loaded above:")
code(
    """
print([s.to_dict() for s in rebuilt] == [s.to_dict() for s in scen])
"""
)
code(
    """
plot_scenario_summary(rebuilt);
plot_scenario_distribution(mc, rebuilt);
"""
)
md(
    """
### Shortcuts

`scenarios_from_history` runs the four steps in one call. For quick tests you can also
write scenarios by hand. Use `save_scenarios(scen, "my_file.yaml")` to keep a set.
"""
)
code(
    """
same_again, _, _ = scenarios_from_history(series["Total_30day_Fills"].to_numpy())
print("one-call pipeline gives the same set:", [s.to_dict() for s in same_again] == [s.to_dict() for s in scen])

what_if = ScenarioSet.from_multipliers(
    {"low": 0.8, "base": 1.0, "high": 1.3},
    probabilities={"low": 0.25, "base": 0.5, "high": 0.25},
)
what_if.to_frame()[["probability", "demand_multiplier"]]
"""
)

# =============================================================================
md(
    """
## Step 4. The Pyomo model

`build_model(case, scenarios, strategy)` returns an ordinary Pyomo `ConcreteModel`, the
same kind of object the notebooks built by hand. There are two strategies:

* `"fixed"`: every synthesis module stays at its starting location. This model is a
  plain MILP.
* `"mobile"`: modules may relocate between periods. This adds the binary variables
  `Assign` (where each module is) and `Move` (relocations). The default **linear**
  formulation also adds the continuous variable `Z`, which splits each module shipment
  by location. It replaces the product `Assign × X` that the notebooks used, so HiGHS can
  solve the model.
"""
)
code(
    """
m_fixed = build_model(case, scen, "fixed")
m_mobile = build_model(case, scen, "mobile")  # formulation="linear" is the default


def model_size(m):
    variables = list(m.component_data_objects(pyo.Var))
    return {
        "variables": len(variables),
        "binary variables": sum(v.is_binary() for v in variables),
        "constraints": sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True)),
    }


pd.DataFrame({"fixed": model_size(m_fixed), "mobile": model_size(m_mobile)})
"""
)
md(
    """
Every variable and constraint has a name and a short description. The names match
[docs/formulation.md](../docs/formulation.md):
"""
)
code(
    """
rows = []
for kind in (pyo.Var, pyo.Constraint):
    for comp in m_mobile.component_objects(kind, descend_into=True):
        rows.append(
            {
                "type": kind.__name__,
                "name": comp.name,
                "entries": len(comp),
                "also in fixed model": m_fixed.component(comp.name) is not None,
                "meaning": comp.doc,
            }
        )
pd.DataFrame(rows)
"""
)
md("You can print any single constraint to see exactly what it says:")
code(
    """
print("demand balance, DP1 at DC1, period 1, scenario SC1:")
print("   ", m_mobile.demand_balance["DP1", "DC1", 1, "SC1"].expr)
print("\\nsynthesis capacity of M1 in scenario SC5 (capacity factor applied):")
print("   ", m_mobile.synthesis_capacity["M1", 1, "SC5"].expr)
print("\\nlinear formulation: the M1->T1 shipment is split over the candidate locations ...")
print("   ", m_mobile.flow_disaggregation["API1", "M1", "T1", 1, "SC1"].expr)
print("... and only the location M1 occupies can carry it:")
print("   ", m_mobile.location_carries_flow["API1", "M1", "T1", "LOC2", 1, "SC1"].expr)
"""
)
md(
    """
### The objective is built from named cost expressions

Each cost category is a Pyomo `Expression`: `m.scenario_cost[category, scenario]` and
its probability-weighted version `m.expected_cost[category]`. The objective is

```python
m.total_cost = sum(m.expected_cost[cat] for cat in m.CATEGORIES) + m.activation_cost
```

After the solve, the cost breakdown is read from **these same expressions**. The
notebooks recomputed the breakdown by hand, and two of their numbers had drifted from
the model (see [docs/formulation.md](../docs/formulation.md), difference 3).
"""
)
code(
    """
print("categories:", list(COST_CATEGORIES))
print("\\none category in one scenario, e.g. inventory holding in SC1:")
print("   ", m_mobile.scenario_cost["Inventory", "SC1"].expr)
"""
)

# =============================================================================
md(
    """
## Step 5. Solve

`solve(case, scenarios, strategy, settings=...)` builds the model, solves it and reads
the solution into a `SolveResult`. `SolverSettings` picks the solver and the usual
options: `mip_gap`, `time_limit`, `threads`, and `tee=True` to stream the solver log.

This tutorial uses a **0.1 % gap**. Step 8 explains why that matters more than it seems.
"""
)
code(
    """
settings = SolverSettings("highs", mip_gap=0.001, time_limit=300)

fixed = solve(case, scen, "fixed", settings=settings)
print(fixed.summary())
"""
)
code(
    """
mobile = solve(case, scen, "mobile", settings=settings)
print(mobile.summary())
"""
)
md(
    """
`solve` builds a new model internally and does not return it. If you want the solved
Pyomo model itself, for example to inspect variables directly, run the three steps
yourself:
"""
)
code(
    """
m = build_model(case, scen, "fixed")
outcome = solve_model(m, settings)  # the solution is loaded into m
result = extract_results(m, outcome)  # same kind of object that solve() returns

print(outcome)
print("Y[M2] =", pyo.value(m.Y["M2"]), "   total:", f"{result.total_expected:,.2f}")
"""
)

# =============================================================================
md(
    """
## Step 6. What is inside a `SolveResult`

| Attribute | What it holds |
|---|---|
| `summary()` | the text report printed above |
| `total_expected`, `expected_operational`, `activation_cost` | headline numbers ($) |
| `expected_costs` | {category: expected $} |
| `scenario_costs` | table: category × scenario ($) |
| `active_nodes` | nodes switched on (first-stage decision) |
| `flows` | every non-zero shipment: scenario, period, item, source, target, kg |
| `production` | synthesis and tableting output with utility use |
| `inventory` | warehouse stock per period |
| `service` | demand, delivered, shortage, excess per DC and period |
| `module_locations`, `module_moves` | where each module is, and each relocation with its cost |
| `outcome` | solver name, termination, objective, bound, gap, wall time |

All the tables are pandas DataFrames, so you filter, group and pivot them as usual.

### Costs
"""
)
code(
    """
costs_k = mobile.scenario_costs / 1e3
costs_k["expected"] = pd.Series(mobile.expected_costs) / 1e3
print("thousand $")
costs_k
"""
)
md("The breakdown adds up to the solver's objective, because both come from the same expressions:")
code(
    """
print(f"sum of the expected categories: {mobile.expected_operational:>16,.2f}")
print(f"+ activation cost:              {mobile.activation_cost:>16,.2f}")
print(f"= total expected cost:          {mobile.total_expected:>16,.2f}")
print(f"objective reported by solver:   {mobile.objective:>16,.2f}")
"""
)
md("### First-stage decision: which nodes are built")
code(
    """
print("fixed :", fixed.active_nodes)
print("mobile:", mobile.active_nodes)
"""
)
md("### Flows")
code(
    """
mobile.flows.head()
"""
)
md("For example, every shipment in the highest-demand scenario (SC5), in kg per period:")
code(
    """
sc5 = mobile.flows[mobile.flows.scenario == "SC5"]
sc5.pivot_table(
    index=["item", "source", "target"], columns="period", values="quantity_kg",
    aggfunc="sum", fill_value=0,
)
"""
)
md("### Module locations and moves (mobile strategy)")
code(
    """
mobile.module_locations.pivot_table(
    index=["scenario", "module"], columns="period", values="location", aggfunc="first"
)
"""
)
code(
    """
mobile.module_moves
"""
)
md(
    """
**Heads-up: extra moves.** The movement constraints say that a module's location
changes by *arrivals − departures*. They do not say a module can only leave the location
it is in. So extra moves within one period satisfy the constraints: a detour
(LOC1→LOC2 plus LOC2→LOC3 instead of the direct LOC1→LOC3) or a pair that cancels out
(LOC1→LOC3 plus LOC3→LOC1). They cost money, so a solution proven optimal never contains
them. With a gap above zero, though, the solver may stop with a few still there, and
they inflate the move count and the movement cost.

The cell below lists any period in which one module has more than one move. An empty
result means the move table is clean. A constraint that limits departures to the
occupied location, $\\sum_{l'} z_{m l l' t \\omega} \\le a_{m l t \\omega}$, would rule these
moves out. It is not in the model yet.
"""
)
code(
    """
per_step = mobile.module_moves.groupby(["scenario", "period", "module"]).size()
per_step[per_step > 1]
"""
)
code(
    """
plot_module_locations(mobile);
"""
)
md("### Service: demand met, shortage, excess")
code(
    """
mobile.service.groupby("scenario")[["demand_kg", "delivered_kg", "shortage_kg", "excess_kg"]].sum()
"""
)
code(
    """
plot_service(mobile);
"""
)
md("### Production per site and scenario (kg over the horizon)")
code(
    """
mobile.production.pivot_table(
    index=["echelon", "node"], columns="scenario", values="quantity_kg", aggfunc="sum", fill_value=0
)
"""
)
md(
    """
### The solved network

Inactive nodes are greyed out, line width follows the shipped amount, and the modules
are drawn where the solution puts them in the chosen scenario and period:
"""
)
code(
    """
plot_network(case, mobile, scenario="SC5", period=case.periods);
"""
)

# =============================================================================
md(
    """
## Step 7. The three designs side by side

These are the three configurations of the papers:

| Design | Case file | Strategy |
|---|---|---|
| Fixed, centralized | `small_centralized.yaml` | `fixed` |
| Fixed, distributed | `small_distributed.yaml` | `fixed` |
| Mobile, distributed | `small_distributed.yaml` | `mobile` |
"""
)
code(
    """
central_fixed = solve(central, scen, "fixed", settings=settings)

runs = {
    "Fixed\\n(centralized)": central_fixed,
    "Fixed-\\ndistributed": fixed,
    "Mobile-\\ndistributed": mobile,
}
print("thousand $")
(cost_table(runs) / 1e3).rename(columns=lambda s: s.replace("-\\n", "-").replace("\\n", " "))
"""
)
md(
    """
These two figures are the ones from `psc_cost_comparison.ipynb`. Like that notebook, they
use the nine operating categories: no penalties and no activation charge.
"""
)
code(
    """
plot_total_cost(runs);
plot_cost_breakdown(runs);
"""
)

# =============================================================================
md(
    """
## Step 8. Check against the original notebooks, and why the MIP gap matters

The notebooks saved their totals in `cost_breakdown_*.json`, solved with Gurobi at a
**1 % gap**. Below the package solves the same three configurations with HiGHS at 1 %,
and the table puts those totals next to the notebook values and the 0.1 % results from
Steps 5 and 7.
"""
)
code(
    """
legacy = ROOT / "PharmaSCPy" / "Small Case Study"
notebook = {
    "fixed-centralized": load_legacy_cost_breakdown(legacy / "cost_breakdown_fixed_centralized.json"),
    "fixed-distributed": load_legacy_cost_breakdown(legacy / "cost_breakdown_fixed_dist.json"),
    "mobile-distributed": load_legacy_cost_breakdown(legacy / "cost_breakdown_mobile.json"),
}

one_pct = SolverSettings("highs", mip_gap=0.01, time_limit=300)
at_1pct = {
    "fixed-centralized": solve(central, scen, "fixed", settings=one_pct),
    "fixed-distributed": solve(case, scen, "fixed", settings=one_pct),
    "mobile-distributed": solve(case, scen, "mobile", settings=one_pct),
}
at_01pct = {"fixed-centralized": central_fixed, "fixed-distributed": fixed, "mobile-distributed": mobile}

check = pd.DataFrame(
    {
        "notebook, Gurobi 1 %": {k: v["total_expected"] for k, v in notebook.items()},
        "package, HiGHS 1 %": {k: r.total_expected for k, r in at_1pct.items()},
        "package, HiGHS 0.1 %": {k: r.total_expected for k, r in at_01pct.items()},
    }
)
for col in check.columns[1:]:
    check[f"{col}: diff vs notebook (%)"] = (check[col] / check["notebook, Gurobi 1 %"] - 1) * 100
check.T
"""
)
md(
    """
**How to read this.** A 1 % gap means the solver stops once it can prove its answer is
within 1 % of the best possible. Different solvers, or the same solver with a different
formulation, can stop at different points inside that 1 %. So small differences against
the notebook are expected and are not errors.

The real lesson is the comparison you care about, mobile against fixed:
"""
)
code(
    """
savings = {}
for col in check.columns[:3]:
    f_cost = check.loc["fixed-distributed", col]
    m_cost = check.loc["mobile-distributed", col]
    savings[col] = {
        "fixed-distributed ($)": f_cost,
        "mobile-distributed ($)": m_cost,
        "mobile saves (%)": (f_cost - m_cost) / f_cost * 100,
    }
pd.DataFrame(savings)
"""
)
md(
    """
In the small case, the difference between the mobile and fixed designs is **smaller
than the 1 % gap**. At 1 % the reported saving partly reflects where the solver happened
to stop. A tighter gap gives a more reliable number, at the cost of a longer solve.

Rule of thumb: **make the MIP gap clearly smaller than the difference you want to
report.**
"""
)

# =============================================================================
md(
    """
## Step 9. What-if studies

Because a case is ordinary Python data, a sensitivity study is a loop: copy the case,
change a number, solve.

### 9a. How expensive must relocation be before modules stop moving?
"""
)
code(
    """
rows = []
for per_km in [4, 50, 200, 1000]:
    variant = copy.deepcopy(case)
    variant.costs.module_relocation_per_km = per_km
    r = solve(variant, scen, "mobile", settings=settings)
    rows.append(
        {
            "relocation $/km": per_km,
            "total expected ($)": r.total_expected,
            "expected moves": r.expected_moves,
            "module movement ($)": r.expected_costs["Module Movement"],
            "transportation ($)": r.expected_costs["Transportation"],
            "saving vs fixed (%)": (fixed.total_expected - r.total_expected) / fixed.total_expected * 100,
            "solve time (s)": r.outcome.wall_time,
        }
    )
pd.DataFrame(rows).set_index("relocation $/km")
"""
)
md(
    """
As relocation gets more expensive, modules move less and the saving over the fixed
design shrinks. The point where the saving reaches zero is the break-even relocation
cost for this case.
"""
)
md("A modified case can be saved as a new YAML file and reused later or shared:")
code(
    """
saved = save_case(variant, OUT / "small_distributed_relocation_1000.yaml")
print("saved", saved.relative_to(ROOT))
print("loads back and validates:", load_case(saved).costs.module_relocation_per_km)
"""
)
md(
    """
### 9b. How many scenarios are enough?

Notebook cells 24–25 rebuilt the whole model by hand for each K. Here it is one call. It
uses the fixed strategy because it is fast; pass `"mobile"` to repeat the notebooks'
study.
"""
)
code(
    """
from pharmascpy.analysis import scenario_reduction_sweep

sweep = scenario_reduction_sweep(
    case, mc, "fixed", ks=(5, 4, 3, 2, 1), settings=SolverSettings("highs", mip_gap=1e-4)
)
sweep[["k", "total_cost", "cost_change_vs_first_pct", "num_active", "total_shortage_kg", "solve_time_s"]]
"""
)

# =============================================================================
md(
    """
## Step 10. Save results

* `result.save(folder)` writes `summary.json` and one CSV per table, ready for Excel or
  a later analysis.
* `result.to_legacy_json(path, label)` writes the `cost_breakdown_<case>.json` format of
  the old notebooks, which `scripts/compare_cases.py` reads.
"""
)
code(
    """
folder = mobile.save(OUT / "small_mobile")
print("files in", folder.relative_to(ROOT), ":", sorted(p.name for p in folder.iterdir()))

legacy_file = mobile.to_legacy_json(OUT / "cost_breakdown_mobile.json", "mobile")
print("\\n" + legacy_file.read_text()[:400], "...")
"""
)

# =============================================================================
md(
    """
## Step 11 (optional). Gurobi and the original bilinear formulation

Switching solver is one argument. `formulation="bilinear"` rebuilds the notebooks' form,
with `Assign × X` in the objective. Only Gurobi can solve that form (the package sets
`NonConvex=2` for you). Both formulations describe the same problem, so they should
agree within the gap.
"""
)
code(
    """
if HAS_GUROBI:
    g = SolverSettings("gurobi", mip_gap=0.001)
    lin = solve(case, scen, "mobile", "linear", g)
    bil = solve(case, scen, "mobile", "bilinear", g)
    print(f"linear   (MILP, the default): ${lin.total_expected:,.0f}  in {lin.outcome.wall_time:.1f} s")
    print(f"bilinear (MIQP, notebooks):   ${bil.total_expected:,.0f}  in {bil.outcome.wall_time:.1f} s")
else:
    print("Gurobi is not available here; skipping.")

# HiGHS refuses the bilinear form with a clear message instead of failing inside the solver:
try:
    solve(case, scen, "mobile", "bilinear", SolverSettings("highs"))
except ValueError as err:
    print("\\nHiGHS + bilinear ->", err)
"""
)

# =============================================================================
md(
    """
## Step 12. The same from the command line

After `pip install -e .`, a `pharmascpy` command is available in the terminal:

```bash
pharmascpy validate cases/small_distributed.yaml
pharmascpy solve cases/small_distributed.yaml --scenarios cases/scenarios_acetaminophen_codeine_k5.yaml \\
                 --strategy mobile --solver highs --mip-gap 0.001 --out results/small_mobile
pharmascpy scenarios cases/demand_series_acetaminophen_codeine_2013_2023.csv --out my_scenarios.yaml
pharmascpy solve --help
```

The command is a thin wrapper around the functions used above. It can also be called
from Python, which is what the next cell does:
"""
)
code(
    """
from pharmascpy.cli import main as pharmascpy_cli

exit_code = pharmascpy_cli(["validate", str(CASES / "small_distributed.yaml")])
print("exit code:", exit_code, "(0 = success)")
"""
)

# =============================================================================
md(
    """
## Step 13. Where to go next

| I want to … | Do this |
|---|---|
| change a number (cost, capacity, demand, coordinates) | edit the case YAML, or copy and edit the `CaseStudy` in Python (Step 9) |
| add a node or a candidate location | add it to the YAML lists, coordinates, capacities, costs and edges; `pharmascpy validate` tells you what is missing |
| use another drug or demand history | `scenarios_from_history(your_series)` or `pharmascpy scenarios` |
| run the large cases | `cases/large_*.yaml`; use `mip_gap=0.03` and expect several minutes for `mobile` |
| change the model itself | edit `src/pharmascpy/model.py`, update `docs/formulation.md`, then run `pytest` (fast) and `python scripts/reproduce_legacy_benchmarks.py` (slow) |
| add a figure | `src/pharmascpy/plotting/`; every function takes a `SolveResult` and returns a `Figure` |

Tests:

```bash
pytest            # fast suite, a few seconds
pytest -m slow    # re-solves the six notebook configurations
```
"""
)

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {
    "name": "python3",
    "display_name": "Python 3 (ipykernel)",
    "language": "python",
}
nb["metadata"]["language_info"] = {"name": "python"}
target = Path(__file__).with_name("tutorial_step_by_step.ipynb")
nbf.write(nb, target)
print(f"wrote {target}")
