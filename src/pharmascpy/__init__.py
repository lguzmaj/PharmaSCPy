"""PharmaSCPy: stochastic design of pharmaceutical supply chains with fixed or mobile modules.

Typical use::

    from pharmascpy import load_case, load_scenarios, solve, Strategy, SolverSettings

    case = load_case("cases/large_distributed.yaml")
    scenarios = load_scenarios("cases/scenarios_k5.yaml")
    result = solve(case, scenarios, Strategy.MOBILE, settings=SolverSettings("highs", mip_gap=0.03))
    print(result.summary())
"""

from pharmascpy.case import (
    Capacities,
    CaseStudy,
    CaseValidationError,
    Costs,
    Demand,
    Materials,
    Network,
    Strategy,
    UtilityRates,
    dense_layered_edges,
)
from pharmascpy.io import (
    edges_from_connectivity_matrix,
    load_case,
    load_scenarios,
    save_case,
    save_scenarios,
)
from pharmascpy.model import COST_CATEGORIES, Formulation, build_model
from pharmascpy.results import SolveResult, extract_results, load_legacy_cost_breakdown
from pharmascpy.scenarios import (
    MonteCarloDemand,
    Scenario,
    ScenarioSet,
    discretize_sigma_bounds,
    monte_carlo_demand,
    recommend_scenario_count,
    scenarios_from_history,
)
from pharmascpy.solve import NoSolutionError, SolverOutcome, SolverSettings, solve, solve_model

__version__ = "0.1.0"

__all__ = [
    "COST_CATEGORIES",
    "Capacities",
    "CaseStudy",
    "CaseValidationError",
    "Costs",
    "Demand",
    "Formulation",
    "Materials",
    "MonteCarloDemand",
    "Network",
    "NoSolutionError",
    "Scenario",
    "ScenarioSet",
    "SolveResult",
    "SolverOutcome",
    "SolverSettings",
    "Strategy",
    "UtilityRates",
    "build_model",
    "dense_layered_edges",
    "discretize_sigma_bounds",
    "edges_from_connectivity_matrix",
    "extract_results",
    "load_case",
    "load_legacy_cost_breakdown",
    "load_scenarios",
    "monte_carlo_demand",
    "recommend_scenario_count",
    "save_case",
    "save_scenarios",
    "scenarios_from_history",
    "solve",
    "solve_model",
]
