"""Checks against the reference case studies shipped under ``cases/``.

The fast tests only load and validate the files.  The ``slow`` tests re-solve
the six original notebook configurations and compare the expected cost with
the ``cost_breakdown_*.json`` files the notebooks wrote, which are kept in
the repository as the regression baseline.  Those solves take minutes and are
excluded by default (``pytest -m slow`` runs them).
"""

from __future__ import annotations

import json

import pytest

from pharmascpy.io import load_case, load_scenarios
from pharmascpy.solve import SolverSettings, solve
from tests.conftest import CASES_DIR, LEGACY_DIR, gurobi_available

CASE_FILES = ["large_distributed", "large_centralized", "small_distributed", "small_centralized"]
SCENARIO_FILE = CASES_DIR / "scenarios_acetaminophen_codeine_k5.yaml"

#: (case file, strategy, legacy notebook folder, legacy json name)
LEGACY_RUNS = [
    (
        "large_centralized",
        "fixed",
        "Case Study Comparison",
        "cost_breakdown_fixed_centralized.json",
    ),
    ("large_distributed", "fixed", "Case Study Comparison", "cost_breakdown_fixed_dist.json"),
    ("large_distributed", "mobile", "Case Study Comparison", "cost_breakdown_mobile.json"),
    ("small_centralized", "fixed", "Small Case Study", "cost_breakdown_fixed_centralized.json"),
    ("small_distributed", "fixed", "Small Case Study", "cost_breakdown_fixed_dist.json"),
    ("small_distributed", "mobile", "Small Case Study", "cost_breakdown_mobile.json"),
]


@pytest.mark.parametrize("name", CASE_FILES)
def test_reference_case_files_validate(name):
    case = load_case(CASES_DIR / f"{name}.yaml")
    assert case.name == name


@pytest.mark.skipif(not SCENARIO_FILE.exists(), reason="scenario file not generated")
def test_reference_scenarios_match_notebook_outputs():
    scen = load_scenarios(SCENARIO_FILE)
    assert scen.labels == ["SC1", "SC2", "SC3", "SC4", "SC5"]
    assert [s.probability for s in scen] == [0.1003, 0.2297, 0.34, 0.2297, 0.1003]
    assert [s.demand_multiplier for s in scen] == [0.8154, 0.9122, 0.995, 1.0777, 1.1747]


@pytest.mark.slow
@pytest.mark.parametrize("case_name,strategy,folder,json_name", LEGACY_RUNS)
def test_reproduces_legacy_cost_breakdown(case_name, strategy, folder, json_name):
    """Expected total cost within the optimality gap the notebooks were solved at."""
    if not SCENARIO_FILE.exists():
        pytest.skip("scenario file not generated")
    baseline_path = LEGACY_DIR / folder / json_name
    if not baseline_path.exists():
        pytest.skip(f"{baseline_path} missing")
    baseline = json.loads(baseline_path.read_text())
    case = load_case(CASES_DIR / f"{case_name}.yaml")
    scen = load_scenarios(SCENARIO_FILE)
    solver = "gurobi" if gurobi_available() else "highs"
    gap = 0.01 if case_name.startswith("small") else 0.03
    settings = SolverSettings(solver, time_limit=1500, mip_gap=gap)
    result = solve(case, scen, strategy, "linear", settings)
    # The notebooks stopped at a relative gap, so two runs may land on different
    # near-optimal designs (the linear formulation has found designs with one more
    # active node and a lower total).  Compare totals within twice that gap.
    assert result.total_expected == pytest.approx(baseline["total_expected"], rel=2 * gap)
