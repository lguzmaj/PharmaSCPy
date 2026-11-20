import numpy as np
import pytest

from pharmascpy.io import load_scenarios, save_scenarios
from pharmascpy.scenarios import (
    Scenario,
    ScenarioSet,
    discretize_sigma_bounds,
    legacy_operational_factors,
    monte_carlo_demand,
    recommend_scenario_count,
    scenarios_from_history,
    variance_error_pct,
)


def test_deterministic_set_is_valid():
    s = ScenarioSet.deterministic()
    s.validate()
    assert s.labels == ["SC1"]
    assert s.probabilities["SC1"] == 1.0


def test_probabilities_must_sum_to_one():
    bad = ScenarioSet([Scenario("A", 0.6, 1.0), Scenario("B", 0.6, 1.0)])
    with pytest.raises(ValueError, match="sum"):
        bad.validate()


def test_labels_must_be_unique():
    bad = ScenarioSet([Scenario("A", 0.5, 1.0), Scenario("A", 0.5, 1.0)])
    with pytest.raises(ValueError, match="unique"):
        bad.validate()


def test_legacy_factor_rules():
    low = legacy_operational_factors(0.8)
    mid = legacy_operational_factors(1.0)
    high = legacy_operational_factors(1.3)
    assert low["synthesis_capacity_factor"] == 0.85
    assert mid["synthesis_capacity_factor"] == 1.0
    assert high["synthesis_capacity_factor"] == 0.90
    assert mid["raw_material_cost_multiplier"] == 1.0
    assert high["raw_material_cost_multiplier"] == pytest.approx(1.09)
    assert high["transport_cost_multiplier"] == pytest.approx(1.06)
    assert high["energy_cost_multiplier"] == pytest.approx(1.045)
    # Demand below nominal never makes inputs cheaper.
    assert low["raw_material_cost_multiplier"] == 1.0


def test_monte_carlo_is_reproducible_and_clipped():
    hist = [100, 110, 90, 120, 95, 105]
    a = monte_carlo_demand(hist, n_samples=500, seed=7)
    b = monte_carlo_demand(hist, n_samples=500, seed=7)
    np.testing.assert_array_equal(a.samples, b.samples)
    assert a.baseline == 105
    assert (a.samples >= 0).all()
    # ddof=0 as in the reference notebooks
    yoy = np.diff(hist) / np.array(hist[:-1]) * 100
    assert a.yoy_std_pct == pytest.approx(yoy.std())


def test_sigma_bounds_single_scenario_is_the_mean():
    rng = np.random.RandomState(0)
    samples = rng.normal(1000, 100, 5000)
    s = discretize_sigma_bounds(samples, baseline=1000, k=1)
    assert len(s) == 1
    assert s.scenarios[0].probability == 1.0
    assert s.scenarios[0].demand_multiplier == pytest.approx(samples.mean() / 1000, abs=1e-4)


def test_sigma_bounds_five_scenarios_are_ordered_and_symmetric():
    rng = np.random.RandomState(1)
    samples = rng.normal(1000, 100, 20000)
    s = discretize_sigma_bounds(samples, baseline=1000, k=5)
    s.validate()
    mults = [x.demand_multiplier for x in s]
    assert mults == sorted(mults)
    probs = [x.probability for x in s]
    assert probs[0] == pytest.approx(probs[-1], abs=0.01)
    assert probs[2] == max(probs)
    assert [x.name for x in s] == ["Very_Low", "Low", "Normal", "High", "Very_High"]


def test_variance_error_decreases_with_more_scenarios():
    rng = np.random.RandomState(2)
    samples = rng.normal(1000, 100, 20000)
    e2, e10, e50 = (variance_error_pct(samples, k) for k in (2, 10, 50))
    assert e2 > e10 > e50


def test_recommendation_picks_closest_to_threshold():
    rng = np.random.RandomState(3)
    samples = rng.normal(1000, 100, 20000)
    rec = recommend_scenario_count(samples, candidates=(1, 2, 3, 5, 10), threshold_pct=10.0)
    table = rec.table
    assert table.loc[table["selected"], "k"].iloc[0] == rec.k
    assert (
        table["distance_to_threshold"].min()
        == table.loc[table["selected"], "distance_to_threshold"].iloc[0]
    )


def test_pipeline_round_trips_through_file(tmp_path):
    hist = [100, 108, 97, 115, 104, 110, 101]
    scen, mc, rec = scenarios_from_history(hist, k=3, seed=5)
    scen.validate()
    assert rec is None
    assert scen.scenarios[0].synthesis_capacity_factor in (0.85, 0.9, 1.0)
    path = save_scenarios(scen, tmp_path / "s.yaml")
    back = load_scenarios(path)
    assert back.to_dict() == scen.to_dict()


def test_per_site_override_wins_over_default():
    s = Scenario(
        "A", 1.0, 1.0, synthesis_capacity_factor=0.9, synthesis_capacity_overrides={"M2": 0.5}
    )
    assert s.capacity_factor("M1") == 0.9
    assert s.capacity_factor("M2") == 0.5
