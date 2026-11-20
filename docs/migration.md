# From the notebooks to the package

Where each part of the original notebooks now lives. Cell numbers refer to
`PSCPyomoMobilityNonLinear.ipynb`; the other five notebooks have the same layout.

| Notebook cell(s) | What it did | Now |
|---|---|---|
| 0 | Sets (`I_k`, `N_s`, `LOCS`, ...) | `cases/*.yaml` → `network`, `materials`, `periods` |
| 1, 2 | Read Medicare Part D CSVs, build the national time series | `pharmascpy.data.medicare.national_series`; cached in `cases/demand_series_*.csv` |
| 3 | Monte Carlo sampling of next-year demand | `pharmascpy.scenarios.monte_carlo_demand` |
| 4 | Variance-error table and K recommendation | `pharmascpy.scenarios.recommend_scenario_count`, `plotting.plot_variance_error` |
| 5 | Sigma-bound discretisation into `SC1..SCK` | `pharmascpy.scenarios.discretize_sigma_bounds`, `plotting.plot_scenario_summary` / `plot_scenario_distribution` |
| 6 | Supply and cost scenario multipliers, `init_loc`, probabilities | `ScenarioSet.with_legacy_operational_factors`; `network.initial_module_location` |
| 7 | Parameters and coordinates, haversine | `cases/*.yaml` → `capacities`, `costs`, `utility_rates`, `coordinates`; `pharmascpy.geo` |
| 8 | Variables, base demand and seasonal patterns | `pharmascpy.model.build_model`; `cases/*.yaml` → `demand` |
| 9, 10 | Excel-friendly parameter tables | `CaseStudy.to_dict()` / the YAML file itself |
| 11 | Edges from the connectivity workbook | `pharmascpy.io.edges_from_connectivity_matrix`, `case.dense_layered_edges` |
| 12, 13 | Constraints | `pharmascpy.model.build_model` (named constraints, see `docs/formulation.md`) |
| 14 | Objective | `m.scenario_cost`, `m.expected_cost`, `m.activation_cost`, `m.total_cost` |
| 15 | Gurobi options, solve, print solution | `pharmascpy.solve.solve` / `SolverSettings`; `SolveResult.summary()` |
| 16 | Hand-written cost breakdown | `SolveResult.expected_costs`, `SolveResult.scenario_costs` (read from the model's expressions) |
| 17 | Write `cost_breakdown_<case>.json` | `SolveResult.to_legacy_json` |
| 18, 19 | Module location and production matrices | `plotting.plot_module_locations` |
| 20, 21 | Demand vs production time series | `plotting.plot_service`; `SolveResult.service` table |
| 22, 23 | Cartopy network map and animation | `plotting.plot_network` (map per scenario/period; animation not ported yet) |
| 24, 25 | Scenario-reduction sensitivity (rebuilt the whole model) | `pharmascpy.analysis.scenario_reduction_sweep` |
| `psc_cost_comparison.ipynb` | Load three JSONs, two figures | `scripts/compare_cases.py`, `plotting.plot_total_cost`, `plot_cost_breakdown` |

## The three benchmark configurations

| Notebook | Package call |
|---|---|
| `PSCPyomoCentralized.ipynb` | `solve(load_case("cases/large_centralized.yaml"), scen, "fixed")` |
| `PSCPyomoFixedModules.ipynb` | `solve(load_case("cases/large_distributed.yaml"), scen, "fixed")` |
| `PSCPyomoMobilityNonLinear.ipynb` | `solve(load_case("cases/large_distributed.yaml"), scen, "mobile")` |
| `PSCPyomoSmall*.ipynb` | same with `cases/small_*.yaml` and `mip_gap=0.01` |

with `scen = load_scenarios("cases/scenarios_acetaminophen_codeine_k5.yaml")`.

## Not ported (yet)

* The cartopy **animation** of module movements (cell 23). `SolveResult.module_locations`
  and `module_moves` hold everything it needs.
* The per-scenario **dashboard** variants of the production matrix (cell 18).
* The course kit under `ChE55100 Course Project/` is untouched.
