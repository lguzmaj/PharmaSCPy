"""Pyomo formulation of the two-stage stochastic supply-chain design model.

First-stage decision: which nodes to activate (``Y``).  Second-stage
(scenario-dependent) decisions: material flows, production, inventory,
shortage/excess at the distribution centers and, for the mobile strategy,
where each synthesis module sits in every period.

The objective is the expected operational cost over the scenario set plus a
fixed activation charge per node.  Every cost category is a named
:class:`pyomo.environ.Expression` so that the objective and any post-solve
breakdown are computed from the same algebra.

See ``docs/formulation.md`` for the equations and the symbol table.
"""

from __future__ import annotations

from enum import StrEnum

import pyomo.environ as pyo

from pharmascpy.case import SUPPLIER, SYNTHESIS, TABLETING, WAREHOUSE, CaseStudy, Strategy
from pharmascpy.demand import scenario_demand
from pharmascpy.geo import distance_matrix
from pharmascpy.scenarios import ScenarioSet

#: Cost categories in the order used by the reference notebooks.
COST_CATEGORIES: tuple[str, ...] = (
    "Raw Materials",
    "API Synthesis",
    "Tableting",
    "Transportation",
    "Electricity",
    "Cold Utility",
    "Hot Utility",
    "Inventory",
    "Shortage Penalties",
    "Excess Penalties",
    "Module Movement",
)


class Formulation(StrEnum):
    """How the location-dependent transport cost of mobile modules is written.

    ``LINEAR``
        Exact disaggregation: each shipment touching a mobile module is split
        into one non-negative variable per candidate location, and only the
        location the module occupies may carry flow.  Produces a MILP that
        any MIP solver (HiGHS, CBC, Gurobi, ...) can handle.
    ``BILINEAR``
        The product ``Assign * X`` appears directly in the objective, as in
        the reference notebooks.  Requires a solver with non-convex MIQP
        support (Gurobi).
    """

    LINEAR = "linear"
    BILINEAR = "bilinear"


# Items that an echelon ships onward: the product of that echelon.
_SHIPS = {
    SUPPLIER: "raw_materials",
    SYNTHESIS: "apis",
    TABLETING: "drug_products",
    WAREHOUSE: "drug_products",
}


def build_model(
    case: CaseStudy,
    scenarios: ScenarioSet,
    strategy: Strategy | str = Strategy.FIXED,
    formulation: Formulation | str = Formulation.LINEAR,
    *,
    validate: bool = True,
) -> pyo.ConcreteModel:
    """Assemble the Pyomo model for ``case`` under ``scenarios``.

    Parameters
    ----------
    case
        Network, capacities, costs and nominal demand.
    scenarios
        Probability-weighted scenarios.  Use :meth:`ScenarioSet.deterministic`
        for a single-scenario model.
    strategy
        ``Strategy.FIXED`` keeps every synthesis module at its initial
        location; ``Strategy.MOBILE`` lets modules relocate between periods.
    formulation
        Only matters for the mobile strategy; see :class:`Formulation`.
    """
    strategy = Strategy(strategy)
    formulation = Formulation(formulation)
    if validate:
        case.validate()
        scenarios.validate()

    net, mat, cap, ur, cost = (
        case.network,
        case.materials,
        case.capacities,
        case.utility_rates,
        case.costs,
    )
    echelon = net.echelon
    mobile = strategy.modules_can_move

    m = pyo.ConcreteModel(name=f"PharmaSCPy[{case.name}|{strategy.value}]")
    # Plain attributes for downstream code (not Pyomo components).
    m.case = case
    m.scenario_set = scenarios
    m.strategy = strategy
    m.formulation = formulation

    # ------------------------------------------------------------------ sets
    m.RM = pyo.Set(initialize=mat.raw_materials, doc="raw materials")
    m.API = pyo.Set(initialize=mat.apis, doc="active pharmaceutical ingredients")
    m.DP = pyo.Set(initialize=mat.drug_products, doc="drug products")
    m.S = pyo.Set(initialize=net.suppliers, doc="suppliers")
    m.M = pyo.Set(initialize=net.synthesis_sites, doc="API synthesis modules")
    m.W = pyo.Set(initialize=net.warehouses, doc="warehouses")
    m.TB = pyo.Set(initialize=net.tableting_sites, doc="tableting sites")
    m.D = pyo.Set(initialize=net.distribution_centers, doc="distribution centers")
    m.N = pyo.Set(initialize=net.nodes, doc="all nodes")
    m.T = pyo.RangeSet(1, case.periods, doc="time periods")
    m.SC = pyo.Set(initialize=scenarios.labels, doc="scenarios")
    m.LOC = pyo.Set(initialize=net.candidate_locations, doc="candidate module locations")

    flows = _allowed_flows(case)
    m.FLOWS = pyo.Set(
        dimen=3, initialize=flows, doc="(item, source, target) shipments that make sense"
    )
    mobile_flows = [
        (it, i, j) for (it, i, j) in flows if echelon[i] == SYNTHESIS or echelon[j] == SYNTHESIS
    ]
    m.MOBILE_FLOWS = pyo.Set(
        dimen=3, initialize=mobile_flows, doc="shipments touching a synthesis module"
    )
    m.MOVES = pyo.Set(
        dimen=2,
        initialize=[
            (a, b) for a in net.candidate_locations for b in net.candidate_locations if a != b
        ],
        doc="(from, to) relocation arcs",
    )
    m.T_MOVE = pyo.RangeSet(
        1, max(case.periods - 1, 1), doc="periods after which a module may relocate"
    )

    # ------------------------------------------------------------ parameters
    m.prob = pyo.Param(m.SC, initialize=scenarios.probabilities, doc="scenario probability")
    m.demand = pyo.Param(
        m.DP, m.D, m.T, m.SC, initialize=scenario_demand(case, scenarios), doc="demand [kg]"
    )
    m.eta = pyo.Param(m.API, initialize=mat.synthesis_yield, doc="synthesis yield")
    m.delta = pyo.Param(m.DP, initialize=mat.tableting_yield, doc="tableting yield")
    m.recipe = pyo.Param(
        m.API,
        m.RM,
        initialize={(k, r): v for k, rec in mat.api_recipe.items() for r, v in rec.items()},
        default=0.0,
        doc="kg raw material per kg API",
    )
    m.tablet_recipe = pyo.Param(
        m.DP,
        m.API,
        initialize={(d, k): v for d, rec in mat.tablet_recipe.items() for k, v in rec.items()},
        default=0.0,
        doc="kg API per kg drug product",
    )
    m.scap = pyo.Param(
        m.RM,
        m.S,
        initialize={(r, s): v for s, rec in cap.supplier.items() for r, v in rec.items()},
        default=0.0,
        doc="supplier capacity [kg/period]",
    )
    m.mcap = pyo.Param(m.M, initialize=cap.synthesis, doc="synthesis capacity [kg API/period]")
    m.tcap = pyo.Param(m.TB, initialize=cap.tableting, doc="tableting capacity [kg DP/period]")
    m.wcap = pyo.Param(m.W, initialize=cap.warehouse, doc="warehouse capacity [kg]")
    m.cost_raw = pyo.Param(
        m.RM,
        m.S,
        initialize={(r, s): v for s, rec in cost.raw_material.items() for r, v in rec.items()},
        default=0.0,
        doc="raw material cost [$/kg]",
    )
    m.cost_syn = pyo.Param(m.M, initialize=cost.synthesis, doc="synthesis cost [$/kg API]")
    m.cost_tab = pyo.Param(m.TB, initialize=cost.tableting, doc="tableting cost [$/kg DP]")
    m.cost_inv = pyo.Param(m.W, initialize=cost.inventory_holding, doc="holding cost [$/kg/period]")
    m.e_rate_syn = pyo.Param(m.M, initialize=ur.electricity_synthesis, doc="kWh per kg API")
    m.e_rate_tab = pyo.Param(m.TB, initialize=ur.electricity_tableting, doc="kWh per kg DP")
    m.c_rate_syn = pyo.Param(m.M, initialize=ur.cold_synthesis, doc="kJ cold per kg API")
    m.c_rate_tab = pyo.Param(m.TB, initialize=ur.cold_tableting, doc="kJ cold per kg DP")
    m.h_rate_syn = pyo.Param(m.M, initialize=ur.hot_synthesis, doc="kJ hot per kg API")
    m.h_rate_tab = pyo.Param(m.TB, initialize=ur.hot_tableting, doc="kJ hot per kg DP")
    m.capacity_factor = pyo.Param(
        m.M,
        m.SC,
        initialize={
            (s, sc): scenarios[sc].capacity_factor(s)
            for s in net.synthesis_sites
            for sc in scenarios.labels
        },
        doc="scenario synthesis-capacity factor",
    )
    m.yield_factor = pyo.Param(
        m.API,
        m.SC,
        initialize={
            (k, sc): scenarios[sc].yield_factor(k) for k in mat.apis for sc in scenarios.labels
        },
        doc="scenario API yield factor",
    )
    m.mult_raw = pyo.Param(
        m.SC, initialize={sc: scenarios[sc].raw_material_cost_multiplier for sc in scenarios.labels}
    )
    m.mult_trans = pyo.Param(
        m.SC, initialize={sc: scenarios[sc].transport_cost_multiplier for sc in scenarios.labels}
    )
    m.mult_energy = pyo.Param(
        m.SC, initialize={sc: scenarios[sc].energy_cost_multiplier for sc in scenarios.labels}
    )

    dist = distance_matrix(net.coordinates)
    m.distances = dist  # plain dict, km
    init_loc = net.initial_module_location

    def effective_point(n: str) -> str:
        """Where node ``n`` physically is when modules are fixed."""
        return init_loc[n] if echelon[n] == SYNTHESIS else n

    m.effective_point = effective_point

    # ------------------------------------------------------------- variables
    m.Y = pyo.Var(m.N, domain=pyo.Binary, doc="1 if node is activated (first stage)")
    m.X = pyo.Var(m.FLOWS, m.T, m.SC, domain=pyo.NonNegativeReals, doc="shipment [kg]")
    m.P_syn = pyo.Var(m.API, m.M, m.T, m.SC, domain=pyo.NonNegativeReals, doc="API produced [kg]")
    m.P_tab = pyo.Var(
        m.DP, m.TB, m.T, m.SC, domain=pyo.NonNegativeReals, doc="drug product made [kg]"
    )
    m.INV = pyo.Var(
        m.DP, m.W, m.T, m.SC, domain=pyo.NonNegativeReals, doc="end-of-period inventory [kg]"
    )
    m.shortage = pyo.Var(m.DP, m.D, m.T, m.SC, domain=pyo.NonNegativeReals, doc="unmet demand [kg]")
    m.excess = pyo.Var(m.DP, m.D, m.T, m.SC, domain=pyo.NonNegativeReals, doc="over-delivery [kg]")
    if mobile:
        m.Assign = pyo.Var(
            m.M, m.LOC, m.T, m.SC, domain=pyo.Binary, doc="module at location in period"
        )
        m.Move = pyo.Var(
            m.M, m.MOVES, m.T_MOVE, m.SC, domain=pyo.Binary, doc="module relocates after period"
        )
        if formulation is Formulation.LINEAR:
            m.Z = pyo.Var(
                m.MOBILE_FLOWS,
                m.LOC,
                m.T,
                m.SC,
                domain=pyo.NonNegativeReals,
                doc="share of a module shipment attributed to a candidate location [kg]",
            )

    # ----------------------------------------------------------- expressions
    out_flows = {n: [(it, i, j) for (it, i, j) in flows if i == n] for n in net.nodes}
    in_flows = {n: [(it, i, j) for (it, i, j) in flows if j == n] for n in net.nodes}

    @m.Expression(m.RM, m.S, m.T, m.SC, doc="raw material shipped by a supplier")
    def supplied(m, r, s, t, sc):
        return sum(m.X[f, t, sc] for f in out_flows[s] if f[0] == r)

    @m.Expression(m.DP, m.D, m.T, m.SC, doc="drug product received at a distribution center")
    def delivered(m, d, dc, t, sc):
        return sum(m.X[f, t, sc] for f in in_flows[dc] if f[0] == d)

    @m.Expression(m.API, m.M, m.T, m.SC, doc="raw material fed to synthesis, in API-recipe units")
    def api_feed(m, k, s, t, sc):
        return sum(m.recipe[k, f[0]] * m.X[f, t, sc] for f in in_flows[s] if f[0] in m.RM)

    @m.Expression(m.DP, m.TB, m.T, m.SC, doc="API fed to tableting, in product-recipe units")
    def tablet_feed(m, d, tb, t, sc):
        return sum(m.tablet_recipe[d, f[0]] * m.X[f, t, sc] for f in in_flows[tb] if f[0] in m.API)

    @m.Expression(m.M, m.T, m.SC)
    def synthesis_output(m, s, t, sc):
        return sum(m.P_syn[k, s, t, sc] for k in m.API)

    @m.Expression(m.TB, m.T, m.SC)
    def tableting_output(m, tb, t, sc):
        return sum(m.P_tab[d, tb, t, sc] for d in m.DP)

    @m.Expression(m.M, m.T, m.SC, doc="electricity at synthesis [kWh]")
    def elec_syn(m, s, t, sc):
        return m.e_rate_syn[s] * m.synthesis_output[s, t, sc]

    @m.Expression(m.TB, m.T, m.SC, doc="electricity at tableting [kWh]")
    def elec_tab(m, tb, t, sc):
        return m.e_rate_tab[tb] * m.tableting_output[tb, t, sc]

    @m.Expression(m.M, m.T, m.SC, doc="cold utility at synthesis [kJ]")
    def cold_syn(m, s, t, sc):
        return m.c_rate_syn[s] * m.synthesis_output[s, t, sc]

    @m.Expression(m.TB, m.T, m.SC, doc="cold utility at tableting [kJ]")
    def cold_tab(m, tb, t, sc):
        return m.c_rate_tab[tb] * m.tableting_output[tb, t, sc]

    @m.Expression(m.M, m.T, m.SC, doc="hot utility at synthesis [kJ]")
    def hot_syn(m, s, t, sc):
        return m.h_rate_syn[s] * m.synthesis_output[s, t, sc]

    @m.Expression(m.TB, m.T, m.SC, doc="hot utility at tableting [kJ]")
    def hot_tab(m, tb, t, sc):
        return m.h_rate_tab[tb] * m.tableting_output[tb, t, sc]

    # ----------------------------------------------------------- constraints
    @m.Constraint(m.DP, m.D, m.T, m.SC, doc="delivery + shortage - excess = demand")
    def demand_balance(m, d, dc, t, sc):
        return (
            m.delivered[d, dc, t, sc] + m.shortage[d, dc, t, sc] - m.excess[d, dc, t, sc]
            == m.demand[d, dc, t, sc]
        )

    @m.Constraint(m.API, m.M, m.T, m.SC, doc="API produced = yield x raw material fed")
    def api_balance(m, k, s, t, sc):
        return m.P_syn[k, s, t, sc] == m.eta[k] * m.yield_factor[k, sc] * m.api_feed[k, s, t, sc]

    @m.Constraint(m.DP, m.TB, m.T, m.SC, doc="drug product made = yield x API fed")
    def tablet_balance(m, d, tb, t, sc):
        return m.P_tab[d, tb, t, sc] == m.delta[d] * m.tablet_feed[d, tb, t, sc]

    @m.Constraint(m.API, m.M, m.T, m.SC, doc="all API produced is shipped out the same period")
    def synthesis_outflow(m, k, s, t, sc):
        return m.P_syn[k, s, t, sc] == sum(m.X[f, t, sc] for f in out_flows[s] if f[0] == k)

    @m.Constraint(m.DP, m.TB, m.T, m.SC, doc="all drug product made is shipped out the same period")
    def tableting_outflow(m, d, tb, t, sc):
        return m.P_tab[d, tb, t, sc] == sum(m.X[f, t, sc] for f in out_flows[tb] if f[0] == d)

    @m.Constraint(m.DP, m.W, m.T, m.SC, doc="inventory balance (empty at the start of the horizon)")
    def warehouse_balance(m, d, w, t, sc):
        prev = 0 if t == m.T.first() else m.INV[d, w, t - 1, sc]
        inflow = sum(m.X[f, t, sc] for f in in_flows[w] if f[0] == d)
        outflow = sum(m.X[f, t, sc] for f in out_flows[w] if f[0] == d)
        return m.INV[d, w, t, sc] == prev + inflow - outflow

    @m.Constraint(m.W, m.T, m.SC, doc="inventory fits in an active warehouse")
    def warehouse_capacity(m, w, t, sc):
        return sum(m.INV[d, w, t, sc] for d in m.DP) <= m.wcap[w] * m.Y[w]

    @m.Constraint(m.RM, m.S, m.T, m.SC, doc="supplier capacity")
    def supplier_capacity(m, r, s, t, sc):
        return m.supplied[r, s, t, sc] <= m.scap[r, s] * m.Y[s]

    @m.Constraint(m.M, m.T, m.SC, doc="synthesis capacity, derated by the scenario factor")
    def synthesis_capacity(m, s, t, sc):
        return m.synthesis_output[s, t, sc] <= m.mcap[s] * m.capacity_factor[s, sc] * m.Y[s]

    @m.Constraint(m.TB, m.T, m.SC, doc="tableting capacity")
    def tableting_capacity(m, tb, t, sc):
        return m.tableting_output[tb, t, sc] <= m.tcap[tb] * m.Y[tb]

    @m.Constraint(
        m.FLOWS, m.T, m.SC, doc="a shipment needs an active source (also caps the shipment)"
    )
    def flow_needs_source(m, it, i, j, t, sc):
        return m.X[it, i, j, t, sc] <= case.big_m_flow * m.Y[i]

    @m.Constraint(
        m.FLOWS, m.T, m.SC, doc="a shipment needs an active target (also caps the shipment)"
    )
    def flow_needs_target(m, it, i, j, t, sc):
        return m.X[it, i, j, t, sc] <= case.big_m_flow * m.Y[j]

    if mobile:

        @m.Constraint(m.M, m.SC, doc="modules start at their initial location")
        def initial_location(m, s, sc):
            return m.Assign[s, init_loc[s], m.T.first(), sc] == 1

        @m.Constraint(m.M, m.T, m.SC, doc="a module is in exactly one place")
        def unique_assignment(m, s, t, sc):
            return sum(m.Assign[s, loc, t, sc] for loc in m.LOC) == 1

        @m.Constraint(m.M, m.LOC, m.T, m.SC, doc="location changes are explained by relocations")
        def movement_tracking(m, s, loc, t, sc):
            if t == m.T.first():
                return pyo.Constraint.Skip
            arrivals = sum(m.Move[s, a, loc, t - 1, sc] for (a, b) in m.MOVES if b == loc)
            departures = sum(m.Move[s, loc, b, t - 1, sc] for (a, b) in m.MOVES if a == loc)
            return m.Assign[s, loc, t, sc] - m.Assign[s, loc, t - 1, sc] == arrivals - departures

        if formulation is Formulation.LINEAR:

            def module_of(it: str, i: str, j: str) -> str:
                return i if echelon[i] == SYNTHESIS else j

            @m.Constraint(
                m.MOBILE_FLOWS, m.T, m.SC, doc="a module shipment is split over candidate locations"
            )
            def flow_disaggregation(m, it, i, j, t, sc):
                return m.X[it, i, j, t, sc] == sum(m.Z[it, i, j, loc, t, sc] for loc in m.LOC)

            @m.Constraint(
                m.MOBILE_FLOWS, m.LOC, m.T, m.SC, doc="only the occupied location carries flow"
            )
            def location_carries_flow(m, it, i, j, loc, t, sc):
                return (
                    m.Z[it, i, j, loc, t, sc]
                    <= case.big_m_flow * m.Assign[module_of(it, i, j), loc, t, sc]
                )

    # --------------------------------------------------------- cost algebra
    def transport_expr(m, sc):
        """Sum over shipments of cost x distance x quantity, per scenario."""
        total = 0
        for it, i, j in flows:
            i_mob, j_mob = echelon[i] == SYNTHESIS, echelon[j] == SYNTHESIS
            if not mobile or not (i_mob or j_mob):
                d_ij = dist[(effective_point(i), effective_point(j))]
                total += d_ij * sum(m.X[it, i, j, t, sc] for t in m.T)
                continue
            module, other = (i, j) if i_mob else (j, i)
            for loc in m.LOC:
                d_loc = dist[(loc, other)]
                if formulation is Formulation.LINEAR:
                    total += d_loc * sum(m.Z[it, i, j, loc, t, sc] for t in m.T)
                else:
                    total += d_loc * sum(
                        m.Assign[module, loc, t, sc] * m.X[it, i, j, t, sc] for t in m.T
                    )
        return cost.transport * total

    def movement_expr(m, sc):
        if not mobile:
            return 0
        return cost.module_relocation_per_km * sum(
            dist[(a, b)] * m.Move[s, a, b, t, sc]
            for s in m.M
            for (a, b) in m.MOVES
            for t in m.T_MOVE
        )

    def scenario_cost_rule(m, cat, sc):
        if cat == "Raw Materials":
            return m.mult_raw[sc] * sum(
                m.cost_raw[r, s] * m.supplied[r, s, t, sc] for r in m.RM for s in m.S for t in m.T
            )
        if cat == "API Synthesis":
            return sum(
                m.cost_syn[s] * m.P_syn[k, s, t, sc] for k in m.API for s in m.M for t in m.T
            )
        if cat == "Tableting":
            return sum(
                m.cost_tab[tb] * m.P_tab[d, tb, t, sc] for d in m.DP for tb in m.TB for t in m.T
            )
        if cat == "Transportation":
            return m.mult_trans[sc] * transport_expr(m, sc)
        if cat == "Electricity":
            return (
                m.mult_energy[sc]
                * cost.electricity
                * (
                    sum(m.elec_syn[s, t, sc] for s in m.M for t in m.T)
                    + sum(m.elec_tab[tb, t, sc] for tb in m.TB for t in m.T)
                )
            )
        if cat == "Cold Utility":
            return (
                m.mult_energy[sc]
                * cost.cold_utility
                * (
                    sum(m.cold_syn[s, t, sc] for s in m.M for t in m.T)
                    + sum(m.cold_tab[tb, t, sc] for tb in m.TB for t in m.T)
                )
            )
        if cat == "Hot Utility":
            return (
                m.mult_energy[sc]
                * cost.hot_utility
                * (
                    sum(m.hot_syn[s, t, sc] for s in m.M for t in m.T)
                    + sum(m.hot_tab[tb, t, sc] for tb in m.TB for t in m.T)
                )
            )
        if cat == "Inventory":
            return sum(m.cost_inv[w] * m.INV[d, w, t, sc] for d in m.DP for w in m.W for t in m.T)
        if cat == "Shortage Penalties":
            return cost.shortage_penalty * sum(
                m.shortage[d, dc, t, sc] for d in m.DP for dc in m.D for t in m.T
            )
        if cat == "Excess Penalties":
            return cost.excess_penalty * sum(
                m.excess[d, dc, t, sc] for d in m.DP for dc in m.D for t in m.T
            )
        if cat == "Module Movement":
            return movement_expr(m, sc)
        raise KeyError(cat)

    m.CATEGORIES = pyo.Set(initialize=COST_CATEGORIES, ordered=True)
    m.scenario_cost = pyo.Expression(
        m.CATEGORIES, m.SC, rule=scenario_cost_rule, doc="cost by category and scenario [$]"
    )

    @m.Expression(m.CATEGORIES, doc="probability-weighted cost by category [$]")
    def expected_cost(m, cat):
        return sum(m.prob[sc] * m.scenario_cost[cat, sc] for sc in m.SC)

    @m.Expression(doc="first-stage node activation charge [$]")
    def activation_cost(m):
        return cost.node_activation * sum(m.Y[n] for n in m.N)

    @m.Objective(sense=pyo.minimize, doc="expected operational cost + activation")
    def total_cost(m):
        return sum(m.expected_cost[cat] for cat in m.CATEGORIES) + m.activation_cost

    return m


def _allowed_flows(case: CaseStudy) -> list[tuple[str, str, str]]:
    """(item, source, target) triples: each edge carries the product of its source echelon."""
    echelon = case.network.echelon
    out: list[tuple[str, str, str]] = []
    for i, j in case.network.edges:
        group = _SHIPS.get(echelon[i])
        if group is None:  # distribution centers ship nothing
            continue
        for item in getattr(case.materials, group):
            out.append((item, i, j))
    return out


__all__ = ["COST_CATEGORIES", "Formulation", "build_model"]
