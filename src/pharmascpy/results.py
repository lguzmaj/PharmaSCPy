"""Solution container: costs read from the model's own expressions plus tidy tables."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyomo.environ as pyo

from pharmascpy.case import SYNTHESIS, TABLETING
from pharmascpy.model import COST_CATEGORIES
from pharmascpy.scenarios import ScenarioSet

if TYPE_CHECKING:
    from pharmascpy.solve import SolverOutcome

#: Categories written to the JSON files consumed by the legacy comparison notebook.
LEGACY_JSON_CATEGORIES: tuple[str, ...] = (
    "Raw Materials",
    "API Synthesis",
    "Tableting",
    "Transportation",
    "Electricity",
    "Cold Utility",
    "Hot Utility",
    "Inventory",
    "Module Movement",
)

_EPS = 1e-6


@dataclass
class SolveResult:
    """Everything worth keeping from one solve."""

    case_name: str
    strategy: str
    formulation: str
    outcome: SolverOutcome
    scenarios: ScenarioSet
    #: rows = cost category, columns = scenario label
    scenario_costs: pd.DataFrame
    expected_costs: dict[str, float]
    activation_cost: float
    active_nodes: list[str]
    flows: pd.DataFrame
    production: pd.DataFrame
    inventory: pd.DataFrame
    service: pd.DataFrame
    module_locations: pd.DataFrame
    module_moves: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------ headline
    @property
    def objective(self) -> float | None:
        return self.outcome.objective

    @property
    def expected_operational(self) -> float:
        """Expected cost over all categories, penalties and relocation included."""
        return float(sum(self.expected_costs.values()))

    @property
    def total_expected(self) -> float:
        return self.expected_operational + self.activation_cost

    @property
    def total_shortage(self) -> float:
        return float(self.service["shortage_kg"].sum()) if len(self.service) else 0.0

    @property
    def expected_moves(self) -> float:
        """Probability-weighted number of module relocations."""
        if self.module_moves.empty:
            return 0.0
        probs = self.scenarios.probabilities
        return float(sum(probs[sc] for sc in self.module_moves["scenario"]))

    def summary(self) -> str:
        lines = [
            f"case: {self.case_name}   strategy: {self.strategy}   formulation: {self.formulation}",
            f"solver: {self.outcome.solver}   termination: {self.outcome.termination}   "
            f"time: {self.outcome.wall_time:.1f}s"
            + (f"   gap: {self.outcome.gap * 100:.2f}%" if self.outcome.gap is not None else ""),
            f"objective (expected + activation): {self.total_expected:,.2f}",
            f"expected operational cost:         {self.expected_operational:,.2f}",
            f"activation cost:                   {self.activation_cost:,.2f}  ({len(self.active_nodes)} nodes)",
            "",
            f"{'category':<20}{'expected $':>18}{'share':>9}",
        ]
        op = self.expected_operational or 1.0
        for cat in COST_CATEGORIES:
            v = self.expected_costs[cat]
            lines.append(f"{cat:<20}{v:>18,.2f}{v / op * 100:>8.1f}%")
        lines.append("")
        lines.append(f"total shortage over scenarios: {self.total_shortage:,.1f} kg")
        lines.append(f"expected module relocations:   {self.expected_moves:.2f}")
        return "\n".join(lines)

    # ---------------------------------------------------------- persistence
    def to_legacy_dict(self, case_label: str | None = None) -> dict[str, Any]:
        """The ``cost_breakdown_<case>.json`` structure of the original notebooks."""
        return {
            "case": case_label or self.case_name,
            "categories": list(LEGACY_JSON_CATEGORIES),
            "costs": {c: float(self.expected_costs[c]) for c in LEGACY_JSON_CATEGORIES},
            "activation_cost": float(self.activation_cost),
            "expected_operational": float(self.expected_operational),
            "total_expected": float(self.total_expected),
        }

    def to_legacy_json(self, path: str | Path, case_label: str | None = None) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_legacy_dict(case_label), indent=2), encoding="utf-8")
        return path

    def save(self, directory: str | Path) -> Path:
        """Write ``summary.json`` plus one CSV per table into ``directory``."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "case_name": self.case_name,
            "strategy": self.strategy,
            "formulation": self.formulation,
            "solver": self.outcome.solver,
            "termination": self.outcome.termination,
            "wall_time_s": self.outcome.wall_time,
            "objective": self.outcome.objective,
            "bound": self.outcome.bound,
            "gap": self.outcome.gap,
            "expected_costs": self.expected_costs,
            "activation_cost": self.activation_cost,
            "expected_operational": self.expected_operational,
            "total_expected": self.total_expected,
            "active_nodes": self.active_nodes,
            "scenarios": self.scenarios.to_dict(),
            "metadata": self.metadata,
        }
        (d / "summary.json").write_text(
            json.dumps(meta, indent=2, default=_json_default), encoding="utf-8"
        )
        self.scenario_costs.to_csv(d / "scenario_costs.csv")
        for name in (
            "flows",
            "production",
            "inventory",
            "service",
            "module_locations",
            "module_moves",
        ):
            getattr(self, name).to_csv(d / f"{name}.csv", index=False)
        return d


def extract_results(model: pyo.ConcreteModel, outcome: SolverOutcome) -> SolveResult:
    """Read a solved model into a :class:`SolveResult`."""
    case = model.case
    scenarios: ScenarioSet = model.scenario_set
    net = case.network
    ech = net.echelon
    labels = scenarios.labels

    # --- costs straight from the model's expressions -------------------------
    sc_costs = {
        cat: {sc: float(pyo.value(model.scenario_cost[cat, sc])) for sc in labels}
        for cat in COST_CATEGORIES
    }
    scenario_costs = pd.DataFrame(sc_costs).T.reindex(list(COST_CATEGORIES))
    scenario_costs.index.name = "category"
    expected = {cat: float(pyo.value(model.expected_cost[cat])) for cat in COST_CATEGORIES}
    activation = float(pyo.value(model.activation_cost))
    active = [n for n in net.nodes if pyo.value(model.Y[n]) > 0.5]

    # --- tables ------------------------------------------------------------
    flows = []
    for it, i, j in model.FLOWS:
        for t in model.T:
            for sc in labels:
                q = pyo.value(model.X[it, i, j, t, sc])
                if q > _EPS:
                    flows.append(
                        {
                            "scenario": sc,
                            "period": t,
                            "item": it,
                            "source": i,
                            "target": j,
                            "quantity_kg": q,
                        }
                    )

    production = []
    for s in net.synthesis_sites:
        for t in model.T:
            for sc in labels:
                for k in model.API:
                    q = pyo.value(model.P_syn[k, s, t, sc])
                    if q > _EPS:
                        production.append(
                            {
                                "scenario": sc,
                                "period": t,
                                "node": s,
                                "echelon": SYNTHESIS,
                                "item": k,
                                "quantity_kg": q,
                                "electricity_kwh": pyo.value(model.elec_syn[s, t, sc]),
                                "cold_utility_kj": pyo.value(model.cold_syn[s, t, sc]),
                                "hot_utility_kj": pyo.value(model.hot_syn[s, t, sc]),
                            }
                        )
    for tb in net.tableting_sites:
        for t in model.T:
            for sc in labels:
                for d in model.DP:
                    q = pyo.value(model.P_tab[d, tb, t, sc])
                    if q > _EPS:
                        production.append(
                            {
                                "scenario": sc,
                                "period": t,
                                "node": tb,
                                "echelon": TABLETING,
                                "item": d,
                                "quantity_kg": q,
                                "electricity_kwh": pyo.value(model.elec_tab[tb, t, sc]),
                                "cold_utility_kj": pyo.value(model.cold_tab[tb, t, sc]),
                                "hot_utility_kj": pyo.value(model.hot_tab[tb, t, sc]),
                            }
                        )

    inventory = []
    for d in model.DP:
        for w in net.warehouses:
            for t in model.T:
                for sc in labels:
                    q = pyo.value(model.INV[d, w, t, sc])
                    if q > _EPS:
                        inventory.append(
                            {
                                "scenario": sc,
                                "period": t,
                                "warehouse": w,
                                "item": d,
                                "quantity_kg": q,
                            }
                        )

    service = []
    for d in model.DP:
        for dc in net.distribution_centers:
            for t in model.T:
                for sc in labels:
                    service.append(
                        {
                            "scenario": sc,
                            "period": t,
                            "product": d,
                            "distribution_center": dc,
                            "demand_kg": float(pyo.value(model.demand[d, dc, t, sc])),
                            "delivered_kg": float(pyo.value(model.delivered[d, dc, t, sc])),
                            "shortage_kg": float(pyo.value(model.shortage[d, dc, t, sc])),
                            "excess_kg": float(pyo.value(model.excess[d, dc, t, sc])),
                        }
                    )

    locations, moves = [], []
    if model.strategy.modules_can_move:
        for s in net.synthesis_sites:
            for sc in labels:
                for t in model.T:
                    for loc in model.LOC:
                        if pyo.value(model.Assign[s, loc, t, sc]) > 0.5:
                            locations.append(
                                {"scenario": sc, "period": t, "module": s, "location": loc}
                            )
                for t in model.T_MOVE:
                    for a, b in model.MOVES:
                        if pyo.value(model.Move[s, a, b, t, sc]) > 0.5:
                            dist = model.distances[(a, b)]
                            moves.append(
                                {
                                    "scenario": sc,
                                    "period": t,
                                    "module": s,
                                    "from": a,
                                    "to": b,
                                    "distance_km": dist,
                                    "cost": case.costs.module_relocation_per_km * dist,
                                }
                            )
    else:
        for s in net.synthesis_sites:
            for sc in labels:
                for t in model.T:
                    locations.append(
                        {
                            "scenario": sc,
                            "period": t,
                            "module": s,
                            "location": net.initial_module_location[s],
                        }
                    )

    return SolveResult(
        case_name=case.name,
        strategy=model.strategy.value,
        formulation=model.formulation.value,
        outcome=outcome,
        scenarios=scenarios,
        scenario_costs=scenario_costs,
        expected_costs=expected,
        activation_cost=activation,
        active_nodes=active,
        flows=pd.DataFrame(
            flows, columns=["scenario", "period", "item", "source", "target", "quantity_kg"]
        ),
        production=pd.DataFrame(
            production,
            columns=[
                "scenario",
                "period",
                "node",
                "echelon",
                "item",
                "quantity_kg",
                "electricity_kwh",
                "cold_utility_kj",
                "hot_utility_kj",
            ],
        ),
        inventory=pd.DataFrame(
            inventory, columns=["scenario", "period", "warehouse", "item", "quantity_kg"]
        ),
        service=pd.DataFrame(
            service,
            columns=[
                "scenario",
                "period",
                "product",
                "distribution_center",
                "demand_kg",
                "delivered_kg",
                "shortage_kg",
                "excess_kg",
            ],
        ),
        module_locations=pd.DataFrame(
            locations, columns=["scenario", "period", "module", "location"]
        ),
        module_moves=pd.DataFrame(
            moves, columns=["scenario", "period", "module", "from", "to", "distance_km", "cost"]
        ),
        metadata={"echelons": ech},
    )


def load_legacy_cost_breakdown(path: str | Path) -> dict[str, Any]:
    """Read a ``cost_breakdown_<case>.json`` produced by the notebooks or by :meth:`SolveResult.to_legacy_json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(o: Any) -> Any:
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"cannot serialise {type(o).__name__}")
