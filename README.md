# PharmaSCPy

Two-stage stochastic design of pharmaceutical supply chains with **fixed or mobile
API-synthesis modules**, built on [Pyomo](https://www.pyomo.org/).

A case (network, capacities, costs, nominal demand) lives in a YAML file. Demand
uncertainty is a set of probability-weighted scenarios generated from a historical
series. One model builder takes a case, a scenario set and a *strategy*
(`fixed` or `mobile`) and returns a MILP that solves with the open-source HiGHS
solver or with Gurobi. Results come back as cost breakdowns and tidy tables.

```
src/pharmascpy/
  case.py        typed case study + validation          scenarios.py  scenario objects and generators
  model.py       the Pyomo formulation                  solve.py      solver front-end (HiGHS, Gurobi, ...)
  results.py     SolveResult, tables, legacy JSON       analysis.py   scenario-reduction sweep
  io.py          YAML/JSON/Excel readers and writers    plotting/     cost, scenario, network and design figures
  data/          Medicare Part D loader                  cli.py        `pharmascpy validate|solve|scenarios`
cases/           reference case files and the K=5 scenario set used in the papers
tests/           fast suite on a tiny case (HiGHS) + slow regression against the notebook baselines
docs/formulation.md   equations, symbol table, and the list of differences from the notebooks
PharmaSCPy/      the original notebooks and data (kept as the regression reference)
```

## Install

Everything ships as wheels on PyPI, so a plain virtual environment is enough.
With [uv](https://docs.astral.sh/uv/) (recommended, gives a lock file):

```bash
uv venv && uv pip install -e ".[dev]"        # HiGHS solver included
uv pip install -e ".[gurobi]"                 # optional: Gurobi (needs a licence)
uv pip install -e ".[geo]"                    # optional: cartopy basemaps
```

or with pip / conda:

```bash
python -m pip install -e ".[dev]"
```

## Quick start

New to the package? [examples/tutorial_step_by_step.ipynb](examples/tutorial_step_by_step.ipynb)
walks through every piece (case, scenarios, model, solve, results) on the small case with HiGHS.

```python
from pharmascpy import load_case, load_scenarios, solve, SolverSettings

case = load_case("cases/large_distributed.yaml")
scen = load_scenarios("cases/scenarios_acetaminophen_codeine_k5.yaml")

fixed = solve(case, scen, "fixed", settings=SolverSettings("highs", mip_gap=0.03))
mobile = solve(case, scen, "mobile", settings=SolverSettings("highs", mip_gap=0.03))

print(mobile.summary())
mobile.flows.head()              # scenario, period, item, source, target, quantity_kg
mobile.module_moves              # who moved where, when, and what it cost
mobile.to_legacy_json("cost_breakdown_mobile.json", "mobile")
```

From the command line:

```bash
pharmascpy validate cases/small_distributed.yaml
pharmascpy solve cases/small_distributed.yaml --scenarios cases/scenarios_acetaminophen_codeine_k5.yaml \
                 --strategy mobile --solver highs --mip-gap 0.01 --out results/small_mobile
pharmascpy scenarios cases/demand_series_acetaminophen_codeine_2013_2023.csv --out my_scenarios.yaml
```

Scenarios from your own demand history:

```python
from pharmascpy import scenarios_from_history
scen, mc, rec = scenarios_from_history(annual_fills)      # Monte Carlo -> K recommendation -> sigma-bound bins
rec.table                                                 # variance error for every candidate K
```

Figures:

```python
from pharmascpy.plotting import plot_total_cost, plot_cost_breakdown, plot_module_locations, plot_network
plot_total_cost({"Fixed (centralized)": r1, "Fixed-distributed": r2, "Mobile-distributed": r3})
plot_module_locations(mobile)
plot_network(case, mobile, scenario="SC3", period=4)
```

## Reference cases

| File | Nodes | Use with |
|---|---|---|
| `cases/large_centralized.yaml` | 1 S, 1 M, 1 T, 1 W, 10 DC | `fixed` → the *fixed-centralized* benchmark |
| `cases/large_distributed.yaml` | 3 S, 3 M, 3 T, 3 W, 10 DC, 10 candidate locations | `fixed` → *fixed-distributed*, `mobile` → *mobile-distributed* |
| `cases/small_centralized.yaml` | 1 S, 1 M, 1 T, 1 W, 5 DC | `fixed` |
| `cases/small_distributed.yaml` | 2 S, 3 M, 2 T, 2 W, 5 DC, 3 candidate locations | `fixed`, `mobile` |

`cases/scenarios_acetaminophen_codeine_k5.yaml` is the five-scenario set the notebooks
derived from Medicare Part D 2013–2023 (acetaminophen with codeine, national 30-day
fills). `scripts/reproduce_legacy_benchmarks.py` re-solves all six notebook
configurations and compares them with the JSON baselines under `PharmaSCPy/`.

Reproduction with Gurobi 12, linear formulation, at the gaps the notebooks used
(1 % small, 3 % large):

| Configuration | Package total ($) | Notebook total ($) | Difference | Time |
|---|---|---|---|---|
| small, fixed-centralized | 61,141,644 | 61,141,644 | 0.00 % | < 1 s |
| small, fixed-distributed | 53,889,685 | 53,889,685 | 0.00 % | < 1 s |
| small, mobile | 53,656,701 | 53,840,420 | −0.34 % | < 1 s |
| large, fixed-centralized | 72,269,818 | 72,269,818 | 0.00 % | < 1 s |
| large, fixed-distributed | 51,506,563 | 51,506,563 | 0.00 % | 1 s |
| large, mobile | 49,657,805 | 49,676,298 | −0.04 % | 374 s |

The mobile cases land slightly below the notebook values because the exact linear
formulation lets the solver prove a better incumbent within the same gap.

The open-source path is fully usable: with HiGHS 1.14 (no licence) the large
fixed-distributed case solves in under a second and the large mobile case in 344 s,
both at the 3 % gap and within 0.35 % of the notebook totals
(`python scripts/reproduce_legacy_benchmarks.py --solver highs`).

## Tests

```bash
pytest                 # fast suite, HiGHS, a few seconds
pytest -m slow         # regression against the six notebook baselines (minutes, uses Gurobi if present)
ruff check src tests
```

## Model

See [docs/formulation.md](docs/formulation.md) for the equations, the symbol table
and the nine documented differences from the original notebooks.
