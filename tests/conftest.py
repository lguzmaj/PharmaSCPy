"""Shared fixtures: a tiny case that solves in well under a second with HiGHS."""

from __future__ import annotations

from pathlib import Path

import pytest

from pharmascpy.case import (
    Capacities,
    CaseStudy,
    Costs,
    Demand,
    Materials,
    Network,
    UtilityRates,
    dense_layered_edges,
)
from pharmascpy.scenarios import ScenarioSet

ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = ROOT / "cases"
LEGACY_DIR = ROOT / "PharmaSCPy"


def make_tiny_case(**overrides) -> CaseStudy:
    net = Network(
        suppliers=["S1"],
        synthesis_sites=["M1", "M2"],
        tableting_sites=["T1"],
        warehouses=["W1"],
        distribution_centers=["DC1", "DC2"],
        candidate_locations=["LOC1", "LOC2", "LOC3"],
        coordinates={
            "S1": (41.88, -87.63),
            "M1": (39.77, -86.16),
            "M2": (41.59, -93.62),
            "T1": (38.25, -85.76),
            "W1": (36.16, -86.78),
            "DC1": (35.15, -90.05),
            "DC2": (41.26, -95.93),
            "LOC1": (39.77, -86.16),
            "LOC2": (41.59, -93.62),
            "LOC3": (36.0, -95.0),
        },
        edges=[],
        initial_module_location={"M1": "LOC1", "M2": "LOC2"},
    )
    net.edges = dense_layered_edges(net)
    kwargs = dict(
        name="tiny",
        periods=3,
        materials=Materials(
            raw_materials=["RM1"],
            apis=["API1"],
            drug_products=["DP1"],
            api_recipe={"API1": {"RM1": 1.0}},
            tablet_recipe={"DP1": {"API1": 1.0}},
            synthesis_yield={"API1": 0.9},
            tableting_yield={"DP1": 0.95},
        ),
        network=net,
        capacities=Capacities(
            supplier={"S1": {"RM1": 5000}},
            synthesis={"M1": 1500, "M2": 1500},
            tableting={"T1": 5000},
            warehouse={"W1": 10000},
        ),
        utility_rates=UtilityRates(
            electricity_synthesis={"M1": 25, "M2": 22},
            electricity_tableting={"T1": 2.5},
            cold_synthesis={"M1": 8000, "M2": 7500},
            cold_tableting={"T1": 1500},
            hot_synthesis={"M1": 10000, "M2": 9000},
            hot_tableting={"T1": 2500},
        ),
        costs=Costs(
            raw_material={"S1": {"RM1": 10}},
            synthesis={"M1": 60, "M2": 50},
            tableting={"T1": 25},
            transport=0.6,
            electricity=0.1,
            cold_utility=0.015,
            hot_utility=0.02,
            inventory_holding={"W1": 2.0},
            module_relocation_per_km=4.0,
            node_activation=200_000,
            shortage_penalty=10_000,
            excess_penalty=1_000,
        ),
        demand=Demand(
            base={"DP1": {"DC1": 400, "DC2": 900}},
            seasonal={"DC1": [1.0, 1.2, 1.5], "DC2": [1.0, 1.2, 1.5]},
        ),
    )
    kwargs.update(overrides)
    return CaseStudy(**kwargs)


@pytest.fixture
def tiny_case() -> CaseStudy:
    return make_tiny_case()


@pytest.fixture
def two_scenarios() -> ScenarioSet:
    return ScenarioSet.from_multipliers({"SC1": 0.9, "SC2": 1.1}).with_legacy_operational_factors()


@pytest.fixture
def highs_settings():
    from pharmascpy.solve import SolverSettings

    return SolverSettings("highs", mip_gap=0.0)


def gurobi_available() -> bool:
    try:
        import pyomo.environ as pyo

        return bool(pyo.SolverFactory("gurobi").available(exception_flag=False))
    except Exception:
        return False
