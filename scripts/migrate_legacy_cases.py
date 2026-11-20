"""One-off migration: write the four reference case files from the numbers that
were hard-coded in the original notebooks.

Run from the repository root::

    python scripts/migrate_legacy_cases.py

The YAML files under ``cases/`` are the source of truth from now on; this
script only documents where their values came from.
"""

from __future__ import annotations

from pathlib import Path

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
from pharmascpy.io import save_case

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "cases"

SEASONAL = [1.0, 0.9, 1.1, 1.3, 1.5, 2.0]
PERIODS = 6

COMMON_COSTS = dict(
    transport=0.6,  # $/(kg km)
    electricity=0.1,  # $/kWh
    cold_utility=0.015,  # $/kJ
    hot_utility=0.02,  # $/kJ
    module_relocation_per_km=4.0,
    node_activation=200_000.0,
    shortage_penalty=10_000.0,
    excess_penalty=1_000.0,
)

SINGLE_PRODUCT = dict(
    raw_materials=["RM1"],
    apis=["API1"],
    drug_products=["DP1"],
    api_recipe={"API1": {"RM1": 1.0}},
    tablet_recipe={"DP1": {"API1": 1.0}},
)


def seasonal(dcs: list[str]) -> dict[str, list[float]]:
    return {dc: list(SEASONAL) for dc in dcs}


# --------------------------------------------------------------------------- large
LARGE_DCS = [f"DC{i}" for i in range(1, 11)]
LARGE_DC_COORDS = {
    "DC1": (36.1627, -90.7816),
    "DC2": (39.0997, -94.5786),
    "DC3": (41.2565, -95.9345),
    "DC4": (38.1516, -94.0134),
    "DC5": (42.5147, -88.0578),
    "DC6": (41.1106, -91.2073),
    "DC7": (41.0814, -85.1386),
    "DC8": (40.4167, -86.8753),
    "DC9": (38.2527, -85.7585),
    "DC10": (37.9577, -87.5557),
}
LARGE_DEMAND = {
    "DC1": 500,
    "DC2": 800,
    "DC3": 700,
    "DC4": 1000,
    "DC5": 500,
    "DC6": 250,
    "DC7": 300,
    "DC8": 400,
    "DC9": 600,
    "DC10": 350,
}
LARGE_LOCS = {
    "LOC1": (38.7684, -86.1581),
    "LOC2": (42.6611, -91.5302),
    "LOC3": (41.6331, -89.3985),
    "LOC4": (43.6000, -95.6091),
    "LOC5": (40.4842, -88.9937),
    "LOC6": (44.8113, -91.4984),
    "LOC7": (40.3611, -93.5171),
    "LOC8": (40.7686, -82.5154),
    "LOC9": (42.3314, -83.0458),
    "LOC10": (37.1142, -91.6275),
}


def large_distributed() -> CaseStudy:
    """Case Study Comparison: fixed-distributed and mobile notebooks."""
    net = Network(
        suppliers=["S1", "S2", "S3"],
        synthesis_sites=["M1", "M2", "M3"],
        tableting_sites=["T1", "T2", "T3"],
        warehouses=["W1", "W2", "W3"],
        distribution_centers=LARGE_DCS,
        candidate_locations=list(LARGE_LOCS),
        coordinates={
            "S1": (41.8781, -87.6298),
            "S2": (40.3314, -83.0458),
            "S3": (38.1031, -83.2120),
            "M1": (39.7684, -86.1581),
            "M2": (41.6611, -91.5302),
            "M3": (40.6331, -89.3985),
            "W1": (43.2731, -89.4012),
            "W2": (41.6005, -93.6091),
            "W3": (38.6270, -90.1994),
            "T1": (42.7325, -84.5555),
            "T2": (38.9515, -92.3286),
            "T3": (44.9778, -93.2650),
            **LARGE_DC_COORDS,
            **LARGE_LOCS,
        },
        edges=[],
        initial_module_location={"M1": "LOC1", "M2": "LOC2", "M3": "LOC3"},
    )
    # ConnectivityMatrixCopy2.xlsx is the fully connected layered network.
    net.edges = dense_layered_edges(net)
    return CaseStudy(
        name="large_distributed",
        description=(
            "Larger Midwest case study with three nodes per manufacturing echelon and ten "
            "distribution centers. Used with Strategy.FIXED for the fixed-distributed benchmark "
            "and Strategy.MOBILE for the mobile benchmark."
        ),
        periods=PERIODS,
        materials=Materials(
            **SINGLE_PRODUCT, synthesis_yield={"API1": 0.908}, tableting_yield={"DP1": 0.97}
        ),
        network=net,
        capacities=Capacities(
            supplier={"S1": {"RM1": 10_000}, "S2": {"RM1": 12_000}, "S3": {"RM1": 11_000}},
            synthesis={"M1": 4_000, "M2": 4_000, "M3": 4_000},
            tableting={"T1": 100_000, "T2": 100_000, "T3": 100_000},
            warehouse={"W1": 1_000_000, "W2": 1_200_000, "W3": 1_100_000},
        ),
        utility_rates=UtilityRates(
            electricity_synthesis={"M1": 25, "M2": 22, "M3": 20},
            electricity_tableting={"T1": 2.5, "T2": 2.0, "T3": 1.8},
            cold_synthesis={"M1": 8_000, "M2": 7_500, "M3": 7_000},
            cold_tableting={"T1": 1_500, "T2": 1_200, "T3": 1_000},
            hot_synthesis={"M1": 10_000, "M2": 9_000, "M3": 8_000},
            hot_tableting={"T1": 2_500, "T2": 2_200, "T3": 2_000},
        ),
        costs=Costs(
            raw_material={"S1": {"RM1": 10}, "S2": {"RM1": 14}, "S3": {"RM1": 18}},
            synthesis={"M1": 60, "M2": 50, "M3": 40},
            tableting={"T1": 25, "T2": 20, "T3": 15},
            inventory_holding={"W1": 2.0, "W2": 1.8, "W3": 2.2},
            **COMMON_COSTS,
        ),
        demand=Demand(base={"DP1": dict(LARGE_DEMAND)}, seasonal=seasonal(LARGE_DCS)),
        metadata={
            "source": "Case Study Comparison/PSCPyomoMobilityNonLinear.ipynb",
            "connectivity": "data/reference/ConnectivityMatrixCopy2.xlsx",
        },
    )


def large_centralized() -> CaseStudy:
    """Case Study Comparison: centralized notebook (one node per echelon, scaled capacities)."""
    net = Network(
        suppliers=["S1"],
        synthesis_sites=["M1"],
        tableting_sites=["T1"],
        warehouses=["W1"],
        distribution_centers=LARGE_DCS,
        candidate_locations=["LOC1"],
        coordinates={
            "S1": (41.8781, -87.6298),
            "M1": (39.7684, -86.1581),
            "W1": (43.2731, -89.4012),
            "T1": (42.2808, -83.7430),
            **LARGE_DC_COORDS,
            "LOC1": LARGE_LOCS["LOC1"],
        },
        edges=[],
        initial_module_location={"M1": "LOC1"},
    )
    net.edges = dense_layered_edges(net)
    return CaseStudy(
        name="large_centralized",
        description="Larger case study served by a single supplier, synthesis module, tableting site and warehouse.",
        periods=PERIODS,
        big_m_flow=1_000_000.0,  # the centralized notebooks raise the flow big-M so one edge can carry all demand
        materials=Materials(
            **SINGLE_PRODUCT, synthesis_yield={"API1": 0.908}, tableting_yield={"DP1": 0.97}
        ),
        network=net,
        capacities=Capacities(
            supplier={"S1": {"RM1": 40_000}},
            synthesis={"M1": 20_000},
            tableting={"T1": 30_000},
            warehouse={"W1": 500_000},
        ),
        utility_rates=UtilityRates(
            electricity_synthesis={"M1": 25},
            electricity_tableting={"T1": 2.5},
            cold_synthesis={"M1": 8_000},
            cold_tableting={"T1": 1_500},
            hot_synthesis={"M1": 10_000},
            hot_tableting={"T1": 2_500},
        ),
        costs=Costs(
            raw_material={"S1": {"RM1": 10}},
            synthesis={"M1": 60},
            tableting={"T1": 25},
            inventory_holding={"W1": 2.0},
            **COMMON_COSTS,
        ),
        demand=Demand(base={"DP1": dict(LARGE_DEMAND)}, seasonal=seasonal(LARGE_DCS)),
        metadata={"source": "Case Study Comparison/PSCPyomoCentralized.ipynb"},
    )


# --------------------------------------------------------------------------- small
SMALL_DCS = [f"DC{i}" for i in range(1, 6)]
SMALL_DC_COORDS = {
    "DC1": (35.1495, -90.0490),
    "DC2": (41.2565, -95.9345),
    "DC3": (44.9778, -93.2650),
    "DC4": (37.6872, -97.3301),
    "DC5": (42.9634, -85.6681),
}
SMALL_DEMAND = {"DC1": 500, "DC2": 2000, "DC3": 1000, "DC4": 800, "DC5": 500}
SMALL_LOCS = {
    "LOC1": (39.7684, -86.1581),
    "LOC2": (41.5868, -93.6250),
    "LOC3": (39.7817, -89.6501),
}


def small_distributed() -> CaseStudy:
    """Small Case Study: fixed-modules and mobility notebooks."""
    net = Network(
        suppliers=["S1", "S2"],
        synthesis_sites=["M1", "M2", "M3"],
        tableting_sites=["T1", "T2"],
        warehouses=["W1", "W2"],
        distribution_centers=SMALL_DCS,
        candidate_locations=list(SMALL_LOCS),
        coordinates={
            "S1": (41.8781, -87.6298),
            "S2": (42.3314, -83.0458),
            "M1": (39.7684, -86.1581),
            "M2": (41.5868, -93.6250),
            "M3": (39.7817, -89.6501),
            "W1": (36.1627, -86.7816),
            "W2": (39.0997, -94.5786),
            "T1": (38.2527, -85.7585),
            "T2": (36.0822, -94.1718),
            **SMALL_DC_COORDS,
            **SMALL_LOCS,
        },
        edges=[],
        initial_module_location={"M1": "LOC1", "M2": "LOC2", "M3": "LOC3"},
    )
    net.edges = dense_layered_edges(net)
    return CaseStudy(
        name="small_distributed",
        description="Compact Midwest case with two suppliers, three synthesis modules, two tableting sites, two warehouses and five DCs.",
        periods=PERIODS,
        materials=Materials(
            **SINGLE_PRODUCT, synthesis_yield={"API1": 0.95}, tableting_yield={"DP1": 0.95}
        ),
        network=net,
        capacities=Capacities(
            supplier={"S1": {"RM1": 10_000}, "S2": {"RM1": 12_000}},
            synthesis={"M1": 4_000, "M2": 4_500, "M3": 5_000},
            tableting={"T1": 100_000, "T2": 100_000},
            warehouse={"W1": 1_000_000, "W2": 1_200_000},
        ),
        utility_rates=UtilityRates(
            electricity_synthesis={"M1": 25, "M2": 22, "M3": 20},
            electricity_tableting={"T1": 2.5, "T2": 2.0},
            cold_synthesis={"M1": 8_000, "M2": 7_500, "M3": 7_000},
            cold_tableting={"T1": 1_500, "T2": 1_200},
            hot_synthesis={"M1": 10_000, "M2": 9_000, "M3": 8_000},
            hot_tableting={"T1": 2_500, "T2": 2_200},
        ),
        costs=Costs(
            raw_material={"S1": {"RM1": 10}, "S2": {"RM1": 14}},
            synthesis={"M1": 60, "M2": 50, "M3": 40},
            tableting={"T1": 25, "T2": 20},
            inventory_holding={"W1": 2.0, "W2": 1.8},
            **COMMON_COSTS,
        ),
        demand=Demand(base={"DP1": dict(SMALL_DEMAND)}, seasonal=seasonal(SMALL_DCS)),
        metadata={"source": "Small Case Study/PSCPyomoSmallMobility.ipynb"},
    )


def small_centralized() -> CaseStudy:
    """Small Case Study: centralized notebook."""
    net = Network(
        suppliers=["S1"],
        synthesis_sites=["M1"],
        tableting_sites=["T1"],
        warehouses=["W1"],
        distribution_centers=SMALL_DCS,
        candidate_locations=["LOC3"],
        coordinates={
            "S1": (41.8781, -87.6298),
            "M1": (39.7817, -89.6501),
            "T1": (38.2527, -85.7585),
            "W1": (36.1627, -86.7816),
            **SMALL_DC_COORDS,
            "LOC3": SMALL_LOCS["LOC3"],
        },
        edges=[],
        initial_module_location={"M1": "LOC3"},
    )
    net.edges = dense_layered_edges(net)
    return CaseStudy(
        name="small_centralized",
        description="Small case served by a single supplier, synthesis module, tableting site and warehouse.",
        periods=PERIODS,
        big_m_flow=1_000_000.0,  # the centralized notebooks raise the flow big-M so one edge can carry all demand
        materials=Materials(
            **SINGLE_PRODUCT, synthesis_yield={"API1": 0.95}, tableting_yield={"DP1": 0.95}
        ),
        network=net,
        capacities=Capacities(
            supplier={"S1": {"RM1": 40_000}},
            synthesis={"M1": 25_000},
            tableting={"T1": 40_000},
            warehouse={"W1": 2_000_000},
        ),
        utility_rates=UtilityRates(
            electricity_synthesis={"M1": 22},
            electricity_tableting={"T1": 2.0},
            cold_synthesis={"M1": 7_500},
            cold_tableting={"T1": 1_200},
            hot_synthesis={"M1": 9_000},
            hot_tableting={"T1": 2_200},
        ),
        costs=Costs(
            raw_material={"S1": {"RM1": 10}},
            synthesis={"M1": 50},
            tableting={"T1": 20},
            inventory_holding={"W1": 2.0},
            **COMMON_COSTS,
        ),
        demand=Demand(base={"DP1": dict(SMALL_DEMAND)}, seasonal=seasonal(SMALL_DCS)),
        metadata={"source": "Small Case Study/PSCPyomoSmallCentralized.ipynb"},
    )


def main() -> None:
    for builder in (large_distributed, large_centralized, small_distributed, small_centralized):
        case = builder()
        case.validate()
        path = save_case(case, CASES / f"{case.name}.yaml")
        print(
            f"wrote {path.relative_to(ROOT)}  ({len(case.network.nodes)} nodes, {len(case.network.edges)} edges)"
        )


if __name__ == "__main__":
    main()
