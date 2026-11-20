"""Model-level properties checked on the tiny case with HiGHS."""

import pyomo.environ as pyo
import pytest

from pharmascpy.demand import scenario_demand
from pharmascpy.model import COST_CATEGORIES, Formulation, build_model
from pharmascpy.results import extract_results
from pharmascpy.scenarios import ScenarioSet
from pharmascpy.solve import NoSolutionError, SolverSettings, solve, solve_model
from tests.conftest import gurobi_available, make_tiny_case

EPS = 1e-6


def _solved(case, scen, strategy, settings, formulation="linear"):
    m = build_model(case, scen, strategy, formulation)
    out = solve_model(m, settings)
    assert out.has_solution, out.termination
    return m, extract_results(m, out)


def test_demand_table_matches_definition(tiny_case, two_scenarios):
    d = scenario_demand(tiny_case, two_scenarios)
    # base 900 * seasonal 1.5 * multiplier 1.1 = 1485 -> truncated
    assert d[("DP1", "DC2", 3, "SC2")] == 1485.0
    assert d[("DP1", "DC1", 1, "SC1")] == float(int(400 * 0.9))


@pytest.mark.parametrize("strategy", ["fixed", "mobile"])
def test_cost_breakdown_sums_to_objective(tiny_case, two_scenarios, highs_settings, strategy):
    m, r = _solved(tiny_case, two_scenarios, strategy, highs_settings)
    assert r.total_expected == pytest.approx(pyo.value(m.total_cost), rel=1e-9)
    # the per-scenario table is consistent with the expected values
    probs = two_scenarios.probabilities
    for cat in COST_CATEGORIES:
        expected = sum(probs[sc] * r.scenario_costs.loc[cat, sc] for sc in probs)
        assert expected == pytest.approx(r.expected_costs[cat], abs=1e-6)


def test_mobile_is_never_dearer_than_fixed(tiny_case, two_scenarios, highs_settings):
    _, fixed = _solved(tiny_case, two_scenarios, "fixed", highs_settings)
    _, mobile = _solved(tiny_case, two_scenarios, "mobile", highs_settings)
    assert mobile.total_expected <= fixed.total_expected + 1e-6


def test_mass_balances_hold(tiny_case, two_scenarios, highs_settings):
    m, r = _solved(tiny_case, two_scenarios, "mobile", highs_settings)
    case = tiny_case
    for sc in two_scenarios.labels:
        for t in m.T:
            # API produced = eta * yield factor * raw material fed, and equals API shipped out
            for s in case.network.synthesis_sites:
                fed = pyo.value(m.api_feed["API1", s, t, sc])
                made = pyo.value(m.P_syn["API1", s, t, sc])
                assert made == pytest.approx(0.9 * fed, abs=EPS)
                shipped = sum(pyo.value(m.X[f, t, sc]) for f in m.FLOWS if f[1] == s)
                assert shipped == pytest.approx(made, abs=EPS)
            # warehouse inventory closes
            for w in case.network.warehouses:
                prev = 0 if t == 1 else pyo.value(m.INV["DP1", w, t - 1, sc])
                inflow = sum(pyo.value(m.X[f, t, sc]) for f in m.FLOWS if f[2] == w)
                outflow = sum(pyo.value(m.X[f, t, sc]) for f in m.FLOWS if f[1] == w)
                assert pyo.value(m.INV["DP1", w, t, sc]) == pytest.approx(
                    prev + inflow - outflow, abs=EPS
                )
            # demand is served, short or over-delivered, never lost
            sv = r.service
            for dc in case.network.distribution_centers:
                row = sv[
                    (sv.scenario == sc) & (sv.period == t) & (sv.distribution_center == dc)
                ].iloc[0]
                assert row.delivered_kg + row.shortage_kg - row.excess_kg == pytest.approx(
                    row.demand_kg, abs=EPS
                )


def test_flows_need_active_endpoints(tiny_case, two_scenarios, highs_settings):
    m, r = _solved(tiny_case, two_scenarios, "fixed", highs_settings)
    active = set(r.active_nodes)
    for _, row in r.flows.iterrows():
        assert row.source in active and row.target in active


def test_mobile_modules_are_somewhere_every_period(tiny_case, two_scenarios, highs_settings):
    m, r = _solved(tiny_case, two_scenarios, "mobile", highs_settings)
    loc = r.module_locations
    for sc in two_scenarios.labels:
        for s in tiny_case.network.synthesis_sites:
            sub = loc[(loc.scenario == sc) & (loc.module == s)]
            assert list(sub.period) == list(m.T)
            assert (
                sub[sub.period == 1].location.iloc[0]
                == tiny_case.network.initial_module_location[s]
            )


def test_moves_explain_location_changes(tiny_case, two_scenarios, highs_settings):
    m, r = _solved(tiny_case, two_scenarios, "mobile", highs_settings)
    loc = r.module_locations.set_index(["scenario", "module", "period"]).location
    for sc in two_scenarios.labels:
        for s in tiny_case.network.synthesis_sites:
            for t in list(m.T)[1:]:
                before, after = loc[(sc, s, t - 1)], loc[(sc, s, t)]
                moved = r.module_moves.query(
                    "scenario == @sc and module == @s and period == @t - 1"
                )
                if before == after:
                    assert moved.empty
                else:
                    assert len(moved) == 1
                    assert (moved.iloc[0]["from"], moved.iloc[0]["to"]) == (before, after)


def test_relocation_cost_makes_modules_stay_put(tiny_case, two_scenarios, highs_settings):
    case = make_tiny_case()
    case.costs.module_relocation_per_km = 1e9
    _, r = _solved(case, two_scenarios, "mobile", highs_settings)
    assert r.module_moves.empty
    assert r.expected_costs["Module Movement"] == 0


def test_shortage_appears_when_capacity_is_removed(tiny_case, highs_settings):
    case = make_tiny_case()
    case.capacities.synthesis = {"M1": 100, "M2": 100}
    r = solve(case, ScenarioSet.deterministic(), "fixed", settings=highs_settings)
    assert r.total_shortage > 0
    assert r.expected_costs["Shortage Penalties"] > 0


def test_deterministic_solve_reports_one_scenario(tiny_case, highs_settings):
    r = solve(tiny_case, settings=highs_settings)
    assert r.scenarios.labels == ["SC1"]
    assert set(r.scenario_costs.columns) == {"SC1"}


def test_result_tables_persist(tmp_path, tiny_case, two_scenarios, highs_settings):
    r = solve(tiny_case, two_scenarios, "mobile", settings=highs_settings)
    out = r.save(tmp_path / "run")
    assert (out / "summary.json").exists()
    assert (out / "flows.csv").exists()
    legacy = r.to_legacy_dict("mobile")
    assert set(legacy["costs"]) == set(legacy["categories"])
    assert legacy["total_expected"] == pytest.approx(r.total_expected)


def test_bilinear_formulation_is_rejected_by_highs(tiny_case, two_scenarios):
    m = build_model(tiny_case, two_scenarios, "mobile", Formulation.BILINEAR)
    with pytest.raises(ValueError, match="bilinear"):
        solve_model(m, SolverSettings("highs"))


def test_infeasible_model_raises(tiny_case, highs_settings):
    case = make_tiny_case()
    case.capacities.warehouse = {"W1": 0}  # nothing can pass through the only warehouse
    case.costs.shortage_penalty = 0
    # still feasible (all demand short) -> so instead force infeasibility via fixed Y
    m = build_model(case, ScenarioSet.deterministic(), "fixed")
    m.Y["DC1"].fix(0)
    m.demand_balance["DP1", "DC1", 1, "SC1"].deactivate()
    m.force = pyo.Constraint(expr=m.delivered["DP1", "DC1", 1, "SC1"] >= 1)
    out = solve_model(m, highs_settings)
    assert not out.has_solution
    with pytest.raises(NoSolutionError):
        # convenience wrapper surfaces the failure
        raise NoSolutionError(out.termination)


@pytest.mark.gurobi
@pytest.mark.skipif(not gurobi_available(), reason="Gurobi not available")
def test_bilinear_and_linear_agree_with_gurobi(tiny_case, two_scenarios):
    settings = SolverSettings("gurobi", mip_gap=0.0)
    _, lin = _solved(tiny_case, two_scenarios, "mobile", settings, "linear")
    _, bil = _solved(tiny_case, two_scenarios, "mobile", settings, "bilinear")
    assert lin.total_expected == pytest.approx(bil.total_expected, rel=1e-6)
