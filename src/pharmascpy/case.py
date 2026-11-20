"""Typed description of a pharmaceutical supply-chain case study.

A :class:`CaseStudy` holds every number the optimisation model needs *except*
the demand scenarios, which are described separately by
:class:`pharmascpy.scenarios.ScenarioSet`.  Cases are normally read from YAML
with :func:`pharmascpy.io.load_case`; the dataclasses here mirror that file
one-to-one so that a case can be inspected, modified and re-saved in Python.

Units used throughout: material quantities in kg, time in periods (months in
the reference cases), distances in km, money in USD.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

Coordinate = tuple[float, float]
"""(latitude, longitude) in decimal degrees."""

# Echelon codes used in the network description and in result tables.
SUPPLIER = "supplier"
SYNTHESIS = "synthesis"
TABLETING = "tableting"
WAREHOUSE = "warehouse"
DISTRIBUTION = "distribution"
ECHELONS = (SUPPLIER, SYNTHESIS, TABLETING, WAREHOUSE, DISTRIBUTION)

#: Edge types the model understands, as (source echelon, target echelon).
ALLOWED_EDGE_TYPES = frozenset(
    {
        (SUPPLIER, SYNTHESIS),
        (SYNTHESIS, TABLETING),
        (TABLETING, WAREHOUSE),
        (WAREHOUSE, DISTRIBUTION),
        (TABLETING, DISTRIBUTION),
    }
)


class Strategy(StrEnum):
    """How the API-synthesis modules are allowed to behave over the horizon.

    ``FIXED``
        Every synthesis module stays at its initial candidate location for the
        whole horizon.  The reference *fixed-centralized* and
        *fixed-distributed* cases both use this strategy; they differ only in
        the network data (one node per echelon versus several).
    ``MOBILE``
        Modules start at their initial location and may relocate between
        periods at a distance-proportional cost.  Relocation decisions are
        second-stage (scenario-dependent).
    """

    FIXED = "fixed"
    MOBILE = "mobile"

    @property
    def modules_can_move(self) -> bool:
        return self is Strategy.MOBILE


class CaseValidationError(ValueError):
    """Raised by :meth:`CaseStudy.validate` with every problem found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Invalid case study:\n  - " + "\n  - ".join(problems))


@dataclass
class Materials:
    """Materials flowing through the network and how they convert."""

    raw_materials: list[str]
    apis: list[str]
    drug_products: list[str]
    #: api -> {raw material: kg of raw material per kg of API}
    api_recipe: dict[str, dict[str, float]]
    #: drug product -> {api: kg of API per kg of drug product}
    tablet_recipe: dict[str, dict[str, float]]
    #: api -> synthesis yield (dimensionless, 0-1)
    synthesis_yield: dict[str, float]
    #: drug product -> tableting yield (dimensionless, 0-1)
    tableting_yield: dict[str, float]

    @property
    def all(self) -> list[str]:
        return [*self.apis, *self.raw_materials, *self.drug_products]


@dataclass
class Network:
    """Nodes, candidate module locations, coordinates and allowed edges."""

    suppliers: list[str]
    synthesis_sites: list[str]
    tableting_sites: list[str]
    warehouses: list[str]
    distribution_centers: list[str]
    #: Candidate locations for the synthesis modules.
    candidate_locations: list[str]
    #: (lat, lon) for every node *and* every candidate location.
    coordinates: dict[str, Coordinate]
    #: Directed edges (source node, target node).
    edges: list[tuple[str, str]]
    #: synthesis site -> candidate location it starts in.
    initial_module_location: dict[str, str]

    @property
    def nodes(self) -> list[str]:
        """All nodes in echelon order: suppliers, synthesis, warehouses, tableting, DCs."""
        return [
            *self.suppliers,
            *self.synthesis_sites,
            *self.warehouses,
            *self.tableting_sites,
            *self.distribution_centers,
        ]

    @property
    def echelon(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for group, code in (
            (self.suppliers, SUPPLIER),
            (self.synthesis_sites, SYNTHESIS),
            (self.tableting_sites, TABLETING),
            (self.warehouses, WAREHOUSE),
            (self.distribution_centers, DISTRIBUTION),
        ):
            for n in group:
                out[n] = code
        return out

    def echelon_of(self, node: str) -> str:
        return self.echelon[node]

    def out_edges(self, node: str) -> list[tuple[str, str]]:
        return [e for e in self.edges if e[0] == node]

    def in_edges(self, node: str) -> list[tuple[str, str]]:
        return [e for e in self.edges if e[1] == node]


def dense_layered_edges(network: Network) -> list[tuple[str, str]]:
    """Fully connected feed-forward edges S->M->T->W->DC (the small-case layout)."""
    edges: list[tuple[str, str]] = []
    layers = [
        network.suppliers,
        network.synthesis_sites,
        network.tableting_sites,
        network.warehouses,
        network.distribution_centers,
    ]
    for src_layer, dst_layer in zip(layers[:-1], layers[1:], strict=True):
        edges.extend((s, d) for s in src_layer for d in dst_layer)
    return edges


@dataclass
class Capacities:
    """Per-period capacities in kg."""

    #: supplier -> {raw material: kg per period}
    supplier: dict[str, dict[str, float]]
    #: synthesis site -> kg of API per period
    synthesis: dict[str, float]
    #: tableting site -> kg of drug product per period
    tableting: dict[str, float]
    #: warehouse -> kg of drug product that can be held
    warehouse: dict[str, float]


@dataclass
class UtilityRates:
    """Specific utility consumption per kg processed."""

    electricity_synthesis: dict[str, float]  # kWh per kg API
    electricity_tableting: dict[str, float]  # kWh per kg drug product
    cold_synthesis: dict[str, float]  # kJ per kg API
    cold_tableting: dict[str, float]  # kJ per kg drug product
    hot_synthesis: dict[str, float]  # kJ per kg API
    hot_tableting: dict[str, float]  # kJ per kg drug product


@dataclass
class Costs:
    """Unit costs and penalties (USD)."""

    #: supplier -> {raw material: $/kg}
    raw_material: dict[str, dict[str, float]]
    #: synthesis site -> $/kg API
    synthesis: dict[str, float]
    #: tableting site -> $/kg drug product
    tableting: dict[str, float]
    #: $/(kg km) for every shipment
    transport: float
    electricity: float  # $/kWh
    cold_utility: float  # $/kJ
    hot_utility: float  # $/kJ
    #: warehouse -> $/kg per period of drug product held
    inventory_holding: dict[str, float]
    #: $/km to relocate one synthesis module
    module_relocation_per_km: float
    #: one-off cost charged for every node that is switched on (first stage)
    node_activation: float
    #: $/kg of unmet demand
    shortage_penalty: float
    #: $/kg delivered above demand
    excess_penalty: float


@dataclass
class Demand:
    """Nominal demand profile; scenarios scale it by a multiplier."""

    #: drug product -> {distribution center: kg per period at nominal conditions}
    base: dict[str, dict[str, float]]
    #: distribution center -> multiplicative factor per period (len == periods)
    seasonal: dict[str, list[float]]
    #: Truncate the scaled demand to whole kg (behaviour of the reference notebooks).
    round_down: bool = True


@dataclass
class CaseStudy:
    """Everything the model needs apart from the scenario set."""

    name: str
    periods: int
    materials: Materials
    network: Network
    capacities: Capacities
    utility_rates: UtilityRates
    costs: Costs
    demand: Demand
    #: Upper bound on any single (item, edge, period, scenario) shipment, kg.
    #: It is used in the node-activation constraints and therefore also acts as
    #: an edge capacity, exactly as in the reference notebooks.
    big_m_flow: float = 10_000.0
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ helpers
    @property
    def period_index(self) -> list[int]:
        return list(range(1, self.periods + 1))

    # --------------------------------------------------------------- validation
    def validate(self) -> None:
        """Raise :class:`CaseValidationError` listing every inconsistency."""
        p: list[str] = []
        net, mat = self.network, self.materials

        if self.periods < 1:
            p.append("periods must be >= 1")

        # Nodes must be unique and typed.
        nodes = net.nodes
        dup = {n for n in nodes if nodes.count(n) > 1}
        if dup:
            p.append(f"node names repeated across echelons: {sorted(dup)}")
        node_set = set(nodes)
        if not net.synthesis_sites:
            p.append("network needs at least one synthesis site")
        if not net.distribution_centers:
            p.append("network needs at least one distribution center")

        # Coordinates for every node and candidate location.
        for n in [*nodes, *net.candidate_locations]:
            if n not in net.coordinates:
                p.append(f"missing coordinate for {n!r}")
            else:
                c = net.coordinates[n]
                if len(c) != 2 or not (-90 <= c[0] <= 90) or not (-180 <= c[1] <= 180):
                    p.append(f"coordinate for {n!r} is not a valid (lat, lon): {c}")

        # Edges.
        seen: set[tuple[str, str]] = set()
        ech = net.echelon
        for e in net.edges:
            if len(e) != 2:
                p.append(f"edge {e!r} is not a pair")
                continue
            a, b = e
            if a not in node_set or b not in node_set:
                p.append(f"edge ({a}, {b}) references an unknown node")
                continue
            if (ech[a], ech[b]) not in ALLOWED_EDGE_TYPES:
                p.append(
                    f"edge ({a}, {b}) goes {ech[a]} -> {ech[b]}, which the model does not support"
                )
            if (a, b) in seen:
                p.append(f"edge ({a}, {b}) is listed twice")
            seen.add((a, b))

        # Initial module locations.
        for m in net.synthesis_sites:
            loc = net.initial_module_location.get(m)
            if loc is None:
                p.append(f"no initial location for synthesis site {m!r}")
            elif loc not in net.candidate_locations:
                p.append(f"initial location {loc!r} of {m!r} is not a candidate location")

        # Materials and recipes.
        for api in mat.apis:
            if api not in mat.api_recipe:
                p.append(f"no raw-material recipe for API {api!r}")
            if api not in mat.synthesis_yield:
                p.append(f"no synthesis yield for API {api!r}")
        for dp in mat.drug_products:
            if dp not in mat.tablet_recipe:
                p.append(f"no API recipe for drug product {dp!r}")
            if dp not in mat.tableting_yield:
                p.append(f"no tableting yield for drug product {dp!r}")
        for api, rec in mat.api_recipe.items():
            for rm in rec:
                if rm not in mat.raw_materials:
                    p.append(f"recipe of {api!r} uses unknown raw material {rm!r}")
        for dp, rec in mat.tablet_recipe.items():
            for api in rec:
                if api not in mat.apis:
                    p.append(f"recipe of {dp!r} uses unknown API {api!r}")
        for name, y in [*mat.synthesis_yield.items(), *mat.tableting_yield.items()]:
            if not 0 < y <= 1:
                p.append(f"yield of {name!r} must be in (0, 1], got {y}")

        # Capacities, utility rates, costs must cover every node they apply to.
        def need(mapping: Mapping[str, Any], keys: Iterable[str], what: str) -> None:
            for k in keys:
                if k not in mapping:
                    p.append(f"{what} missing for {k!r}")

        cap, ur, cost = self.capacities, self.utility_rates, self.costs
        need(cap.supplier, net.suppliers, "supplier capacity")
        for s in net.suppliers:
            for rm in mat.raw_materials:
                if s in cap.supplier and rm not in cap.supplier[s]:
                    p.append(f"supplier capacity of {s!r} missing raw material {rm!r}")
                if s in cost.raw_material and rm not in cost.raw_material[s]:
                    p.append(f"raw-material cost of {s!r} missing raw material {rm!r}")
        need(cap.synthesis, net.synthesis_sites, "synthesis capacity")
        need(cap.tableting, net.tableting_sites, "tableting capacity")
        need(cap.warehouse, net.warehouses, "warehouse capacity")
        need(cost.raw_material, net.suppliers, "raw-material cost")
        need(cost.synthesis, net.synthesis_sites, "synthesis cost")
        need(cost.tableting, net.tableting_sites, "tableting cost")
        need(cost.inventory_holding, net.warehouses, "inventory holding cost")
        for label, mapping, keys in (
            ("electricity rate (synthesis)", ur.electricity_synthesis, net.synthesis_sites),
            ("electricity rate (tableting)", ur.electricity_tableting, net.tableting_sites),
            ("cold-utility rate (synthesis)", ur.cold_synthesis, net.synthesis_sites),
            ("cold-utility rate (tableting)", ur.cold_tableting, net.tableting_sites),
            ("hot-utility rate (synthesis)", ur.hot_synthesis, net.synthesis_sites),
            ("hot-utility rate (tableting)", ur.hot_tableting, net.tableting_sites),
        ):
            need(mapping, keys, label)
        for label, value in (
            ("transport cost", cost.transport),
            ("node activation cost", cost.node_activation),
            ("shortage penalty", cost.shortage_penalty),
            ("excess penalty", cost.excess_penalty),
            ("module relocation cost", cost.module_relocation_per_km),
            ("big_m_flow", self.big_m_flow),
        ):
            if value < 0:
                p.append(f"{label} must be non-negative, got {value}")

        # Demand.
        for dp in mat.drug_products:
            if dp not in self.demand.base:
                p.append(f"no base demand for drug product {dp!r}")
            else:
                need(self.demand.base[dp], net.distribution_centers, f"base demand of {dp!r}")
        for dc in net.distribution_centers:
            s = self.demand.seasonal.get(dc)
            if s is None:
                p.append(f"no seasonal profile for {dc!r}")
            elif len(s) != self.periods:
                p.append(
                    f"seasonal profile of {dc!r} has {len(s)} entries, expected {self.periods}"
                )

        if p:
            raise CaseValidationError(p)

    # ------------------------------------------------------------ serialisation
    def to_dict(self) -> dict[str, Any]:
        """Plain-Python representation suitable for YAML/JSON."""
        net = self.network
        return {
            "name": self.name,
            "description": self.description,
            "periods": self.periods,
            "big_m_flow": self.big_m_flow,
            "materials": {
                "raw_materials": list(self.materials.raw_materials),
                "apis": list(self.materials.apis),
                "drug_products": list(self.materials.drug_products),
                "api_recipe": _deep(self.materials.api_recipe),
                "tablet_recipe": _deep(self.materials.tablet_recipe),
                "synthesis_yield": dict(self.materials.synthesis_yield),
                "tableting_yield": dict(self.materials.tableting_yield),
            },
            "network": {
                "suppliers": list(net.suppliers),
                "synthesis_sites": list(net.synthesis_sites),
                "tableting_sites": list(net.tableting_sites),
                "warehouses": list(net.warehouses),
                "distribution_centers": list(net.distribution_centers),
                "candidate_locations": list(net.candidate_locations),
                "initial_module_location": dict(net.initial_module_location),
                "coordinates": {k: [float(v[0]), float(v[1])] for k, v in net.coordinates.items()},
                "edges": [[a, b] for a, b in net.edges],
            },
            "capacities": {
                "supplier": _deep(self.capacities.supplier),
                "synthesis": dict(self.capacities.synthesis),
                "tableting": dict(self.capacities.tableting),
                "warehouse": dict(self.capacities.warehouse),
            },
            "utility_rates": {
                "electricity_synthesis": dict(self.utility_rates.electricity_synthesis),
                "electricity_tableting": dict(self.utility_rates.electricity_tableting),
                "cold_synthesis": dict(self.utility_rates.cold_synthesis),
                "cold_tableting": dict(self.utility_rates.cold_tableting),
                "hot_synthesis": dict(self.utility_rates.hot_synthesis),
                "hot_tableting": dict(self.utility_rates.hot_tableting),
            },
            "costs": {
                "raw_material": _deep(self.costs.raw_material),
                "synthesis": dict(self.costs.synthesis),
                "tableting": dict(self.costs.tableting),
                "transport": self.costs.transport,
                "electricity": self.costs.electricity,
                "cold_utility": self.costs.cold_utility,
                "hot_utility": self.costs.hot_utility,
                "inventory_holding": dict(self.costs.inventory_holding),
                "module_relocation_per_km": self.costs.module_relocation_per_km,
                "node_activation": self.costs.node_activation,
                "shortage_penalty": self.costs.shortage_penalty,
                "excess_penalty": self.costs.excess_penalty,
            },
            "demand": {
                "base": _deep(self.demand.base),
                "seasonal": {k: list(v) for k, v in self.demand.seasonal.items()},
                "round_down": self.demand.round_down,
            },
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CaseStudy:
        m, n, c, u, k, dm = (
            d[key]
            for key in ("materials", "network", "capacities", "utility_rates", "costs", "demand")
        )
        return cls(
            name=str(d["name"]),
            description=str(d.get("description", "")),
            periods=int(d["periods"]),
            big_m_flow=float(d.get("big_m_flow", 10_000.0)),
            materials=Materials(
                raw_materials=list(m["raw_materials"]),
                apis=list(m["apis"]),
                drug_products=list(m["drug_products"]),
                api_recipe=_deep(m["api_recipe"]),
                tablet_recipe=_deep(m["tablet_recipe"]),
                synthesis_yield=_floats(m["synthesis_yield"]),
                tableting_yield=_floats(m["tableting_yield"]),
            ),
            network=Network(
                suppliers=list(n["suppliers"]),
                synthesis_sites=list(n["synthesis_sites"]),
                tableting_sites=list(n["tableting_sites"]),
                warehouses=list(n["warehouses"]),
                distribution_centers=list(n["distribution_centers"]),
                candidate_locations=list(n["candidate_locations"]),
                initial_module_location=dict(n["initial_module_location"]),
                coordinates={
                    key: (float(v[0]), float(v[1])) for key, v in n["coordinates"].items()
                },
                edges=[(str(a), str(b)) for a, b in n["edges"]],
            ),
            capacities=Capacities(
                supplier=_deep(c["supplier"]),
                synthesis=_floats(c["synthesis"]),
                tableting=_floats(c["tableting"]),
                warehouse=_floats(c["warehouse"]),
            ),
            utility_rates=UtilityRates(
                electricity_synthesis=_floats(u["electricity_synthesis"]),
                electricity_tableting=_floats(u["electricity_tableting"]),
                cold_synthesis=_floats(u["cold_synthesis"]),
                cold_tableting=_floats(u["cold_tableting"]),
                hot_synthesis=_floats(u["hot_synthesis"]),
                hot_tableting=_floats(u["hot_tableting"]),
            ),
            costs=Costs(
                raw_material=_deep(k["raw_material"]),
                synthesis=_floats(k["synthesis"]),
                tableting=_floats(k["tableting"]),
                transport=float(k["transport"]),
                electricity=float(k["electricity"]),
                cold_utility=float(k["cold_utility"]),
                hot_utility=float(k["hot_utility"]),
                inventory_holding=_floats(k["inventory_holding"]),
                module_relocation_per_km=float(k["module_relocation_per_km"]),
                node_activation=float(k["node_activation"]),
                shortage_penalty=float(k["shortage_penalty"]),
                excess_penalty=float(k["excess_penalty"]),
            ),
            demand=Demand(
                base=_deep(dm["base"]),
                seasonal={key: [float(x) for x in v] for key, v in dm["seasonal"].items()},
                round_down=bool(dm.get("round_down", True)),
            ),
            metadata=dict(d.get("metadata", {})),
        )


def _deep(mapping: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    return {str(k): {str(kk): float(vv) for kk, vv in v.items()} for k, v in mapping.items()}


def _floats(mapping: Mapping[str, Any]) -> dict[str, float]:
    return {str(k): float(v) for k, v in mapping.items()}
