# Model formulation

This page states the optimisation model implemented in `pharmascpy.model.build_model`
and maps every symbol to its name in the code and in the case files. Units: kg for
material, km for distance, USD for money, one *period* is a month in the reference
cases.

## Sets

| Symbol | Code | Case-file key | Meaning |
|---|---|---|---|
| $R$ | `m.RM` | `materials.raw_materials` | raw materials |
| $K$ | `m.API` | `materials.apis` | active pharmaceutical ingredients |
| $P$ | `m.DP` | `materials.drug_products` | finished drug products |
| $S$ | `m.S` | `network.suppliers` | suppliers |
| $M$ | `m.M` | `network.synthesis_sites` | API synthesis modules |
| $B$ | `m.TB` | `network.tableting_sites` | tableting sites |
| $W$ | `m.W` | `network.warehouses` | warehouses |
| $D$ | `m.D` | `network.distribution_centers` | distribution centers |
| $N$ | `m.N` | (union) | all nodes |
| $L$ | `m.LOC` | `network.candidate_locations` | candidate module locations |
| $E$ | `network.edges` | `network.edges` | allowed shipments $(i,j)$ |
| $F$ | `m.FLOWS` | (derived) | $(q,i,j)$: item $q$ on edge $(i,j)$; $q$ is the product of $i$'s echelon |
| $T$ | `m.T` | `periods` | periods $1..|T|$ |
| $\Omega$ | `m.SC` | scenario file | scenarios $\omega$ with probability $\pi_\omega$ |

Edges may only go supplier → synthesis, synthesis → tableting, tableting → warehouse,
warehouse → distribution or tableting → distribution. Each edge carries only the
product of its source echelon (raw material out of a supplier, API out of a module,
drug product out of tableting and warehouses), which is what the original model's
balances implied.

## Parameters

| Symbol | Code | Case-file key | Unit |
|---|---|---|---|
| $\eta_k$ | `m.eta` | `materials.synthesis_yield` | kg API per kg feed |
| $\delta_p$ | `m.delta` | `materials.tableting_yield` | kg product per kg feed |
| $\rho_{kr}$ | `m.recipe` | `materials.api_recipe` | kg raw material $r$ per kg API $k$ |
| $\sigma_{pk}$ | `m.tablet_recipe` | `materials.tablet_recipe` | kg API $k$ per kg product $p$ |
| $\bar s_{rs}$ | `m.scap` | `capacities.supplier` | kg/period |
| $\bar m_m$ | `m.mcap` | `capacities.synthesis` | kg API/period |
| $\bar b_b$ | `m.tcap` | `capacities.tableting` | kg product/period |
| $\bar w_w$ | `m.wcap` | `capacities.warehouse` | kg |
| $c^{raw}_{rs}$ | `m.cost_raw` | `costs.raw_material` | \$/kg |
| $c^{syn}_m$ | `m.cost_syn` | `costs.synthesis` | \$/kg API |
| $c^{tab}_b$ | `m.cost_tab` | `costs.tableting` | \$/kg product |
| $c^{tr}$ | `costs.transport` | `costs.transport` | \$/(kg km) |
| $c^{E}, c^{C}, c^{H}$ | `costs.electricity` … | `costs.electricity`, `costs.cold_utility`, `costs.hot_utility` | \$/kWh, \$/kJ, \$/kJ |
| $e_m, e_b$ | `m.e_rate_syn`, `m.e_rate_tab` | `utility_rates.electricity_*` | kWh/kg |
| $\gamma_m, \gamma_b$ | `m.c_rate_syn`, `m.c_rate_tab` | `utility_rates.cold_*` | kJ/kg |
| $h_m, h_b$ | `m.h_rate_syn`, `m.h_rate_tab` | `utility_rates.hot_*` | kJ/kg |
| $c^{inv}_w$ | `m.cost_inv` | `costs.inventory_holding` | \$/kg/period |
| $c^{mv}$ | `costs.module_relocation_per_km` | same | \$/km per relocation |
| $c^{act}$ | `costs.node_activation` | same | \$ per active node |
| $c^{sh}, c^{ex}$ | `costs.shortage_penalty`, `costs.excess_penalty` | same | \$/kg |
| $\bar x$ | `big_m_flow` | `big_m_flow` | kg, cap on one shipment |
| $d_{ij}$ | `m.distances` | derived from `network.coordinates` (haversine) | km |
| $\ell^0_m$ | `network.initial_module_location` | same | initial location of module $m$ |
| $D_{pdt\omega}$ | `m.demand` | `demand.base` × `demand.seasonal` × multiplier | kg |
| $\pi_\omega$ | `m.prob` | scenario `probability` | — |
| $\kappa_{m\omega}$ | `m.capacity_factor` | scenario `synthesis_capacity_factor` | — |
| $\upsilon_{k\omega}$ | `m.yield_factor` | scenario `api_yield_factor` | — |
| $\mu^{raw}_\omega, \mu^{tr}_\omega, \mu^{en}_\omega$ | `m.mult_raw`, `m.mult_trans`, `m.mult_energy` | scenario `*_cost_multiplier` | — |

Demand: $D_{pdt\omega} = \lfloor \text{base}_{pd} \cdot \text{seasonal}_{d,t} \cdot \text{mult}_\omega \rfloor$
(truncation is the notebook behaviour; set `demand.round_down: false` to disable).

## Variables

First stage (here-and-now):

* $y_n \in \{0,1\}$ — node $n$ is activated (`m.Y`).

Second stage (per scenario $\omega$):

* $x_{qijt\omega} \ge 0$ — shipment of item $q$ on edge $(i,j)$ in period $t$ (`m.X`).
* $p^{syn}_{kmt\omega}, p^{tab}_{pbt\omega} \ge 0$ — API and product made (`m.P_syn`, `m.P_tab`).
* $I_{pwt\omega} \ge 0$ — end-of-period inventory (`m.INV`).
* $u_{pdt\omega}, v_{pdt\omega} \ge 0$ — shortage and excess at a DC (`m.shortage`, `m.excess`).
* Mobile strategy only: $a_{mlt\omega} \in \{0,1\}$ module $m$ at location $l$ (`m.Assign`);
  $z_{mll't\omega} \in \{0,1\}$ module moves from $l$ to $l'$ after period $t$ (`m.Move`, $t < |T|$);
  linear formulation only: $\xi_{qijlt\omega} \ge 0$ share of a module shipment attributed to
  location $l$ (`m.Z`).

Derived expressions (not variables): supplied raw material, delivered product, feed to
synthesis and tableting, and the three utility consumptions
(`m.supplied`, `m.delivered`, `m.api_feed`, `m.tablet_feed`, `m.elec_*`, `m.cold_*`, `m.hot_*`).

## Constraints

For all $t \in T$, $\omega \in \Omega$ unless stated.

**Demand balance** (`demand_balance`)
$\sum_{(p,i,d)\in F} x_{pidt\omega} + u_{pdt\omega} - v_{pdt\omega} = D_{pdt\omega}$ for $p\in P, d\in D$.

**API balance** (`api_balance`)
$p^{syn}_{kmt\omega} = \eta_k\,\upsilon_{k\omega} \sum_{r\in R}\rho_{kr}\sum_{(r,s,m)\in F} x_{rsmt\omega}$.

**Tablet balance** (`tablet_balance`)
$p^{tab}_{pbt\omega} = \delta_p \sum_{k\in K}\sigma_{pk}\sum_{(k,i,b)\in F} x_{kibt\omega}$.

**Production leaves the site** (`synthesis_outflow`, `tableting_outflow`)
$p^{syn}_{kmt\omega} = \sum_{(k,m,j)\in F} x_{kmjt\omega}$, and likewise for tableting.

**Inventory** (`warehouse_balance`, `warehouse_capacity`)
$I_{pwt\omega} = I_{pw,t-1,\omega} + \text{in} - \text{out}$ with $I_{pw0\omega}=0$;
$\sum_p I_{pwt\omega} \le \bar w_w\, y_w$.

**Capacities** (`supplier_capacity`, `synthesis_capacity`, `tableting_capacity`)
$\sum_{(r,s,j)\in F} x_{rsjt\omega} \le \bar s_{rs}\, y_s$;
$\sum_k p^{syn}_{kmt\omega} \le \bar m_m\,\kappa_{m\omega}\, y_m$;
$\sum_p p^{tab}_{pbt\omega} \le \bar b_b\, y_b$.

**Activation** (`flow_needs_source`, `flow_needs_target`)
$x_{qijt\omega} \le \bar x\, y_i$ and $x_{qijt\omega} \le \bar x\, y_j$ for every $(q,i,j)\in F$.
Because $\bar x$ is finite it also caps every single shipment; the reference cases use
10 000 kg for the distributed networks and 1 000 000 kg for the centralized ones.

**Mobile modules** (`initial_location`, `unique_assignment`, `movement_tracking`)
$a_{m\ell^0_m 1\omega} = 1$; $\sum_l a_{mlt\omega} = 1$;
$a_{mlt\omega} - a_{ml,t-1,\omega} = \sum_{l'\ne l} z_{ml'l,t-1,\omega} - \sum_{l'\ne l} z_{mll',t-1,\omega}$ for $t\ge 2$.

**Linear formulation** (`flow_disaggregation`, `location_carries_flow`), for shipments touching a module $m$:
$x_{qijt\omega} = \sum_l \xi_{qijlt\omega}$ and $\xi_{qijlt\omega} \le \bar x\, a_{mlt\omega}$.
Since exactly one $a_{mlt\omega}$ is one, this is an exact reformulation of $a\cdot x$.

## Objective

$\min\; \sum_\omega \pi_\omega\, C_\omega + c^{act}\sum_n y_n$, where $C_\omega$ is the sum of the
eleven categories in `COST_CATEGORIES`, each available after the solve as
`m.scenario_cost[category, ω]` and `m.expected_cost[category]`:

| Category | Expression |
|---|---|
| Raw Materials | $\mu^{raw}_\omega \sum c^{raw}_{rs}\,\text{supplied}_{rst\omega}$ |
| API Synthesis | $\sum c^{syn}_m\, p^{syn}_{kmt\omega}$ |
| Tableting | $\sum c^{tab}_b\, p^{tab}_{pbt\omega}$ |
| Transportation | $\mu^{tr}_\omega\, c^{tr} \sum_{(q,i,j),t} d_{ij}(t,\omega)\, x_{qijt\omega}$, with $d_{ij}$ using the module's current location (fixed: $\ell^0_m$; mobile: $\sum_l a_{mlt\omega}\,d_{l j}$ or the $\xi$ form) |
| Electricity / Cold Utility / Hot Utility | $\mu^{en}_\omega\, c^{E}\sum(\text{elec}_{syn}+\text{elec}_{tab})$, and likewise with $c^{C}$, $c^{H}$ |
| Inventory | $\sum c^{inv}_w I_{pwt\omega}$ |
| Shortage Penalties / Excess Penalties | $c^{sh}\sum u$, $c^{ex}\sum v$ |
| Module Movement | $c^{mv}\sum_{m,l\ne l',t} d_{ll'}\, z_{mll't\omega}$ (mobile only) |

Note that in the mobile strategy the transport term uses the *candidate-location*
coordinates, never the module node's own coordinate, exactly as in the notebooks; the
module node coordinates are only used for drawing.

## Differences from the original notebooks

These are deliberate; each keeps the optimal objective unchanged unless stated.

1. **One builder, two strategies.** Centralized versus distributed is a property of the
   case file; fixed versus mobile is `Strategy`. The notebooks' `FixedLocation`
   constraint became a constant location in the fixed strategy, which makes that model
   a plain MILP.
2. **Exact linearisation available.** The notebooks put $a\cdot x$ in the objective and
   relied on Gurobi's non-convex MIQP. `Formulation.LINEAR` (the default) is exact and
   solves with HiGHS. `Formulation.BILINEAR` reproduces the original form.
3. **Costs are expressions, not re-implementations.** The notebooks re-computed the
   breakdown by hand and had drifted (module relocation 3 vs 4 \$/km in the parameter
   table, excess penalty 100 vs 1 000 in the breakdown). The package uses the objective's
   own terms, with 4 \$/km and 1 000 \$/kg, the values the optimiser actually used.
4. **Sparse flows.** Shipments exist only for the item an echelon produces. The
   notebooks declared every item on every edge; those extra variables were always zero.
5. **Removed dead components.** The unused integer `NB` (batches per edge) variable, the
   redundant `ModuleProduction` big-M constraint, the duplicate plain synthesis-capacity
   constraint (dominated by the scenario one whenever $\kappa\le 1$) and the
   relocation variables of the last period.
6. **Warehouse capacity sums over products.** The notebooks bounded each product's
   inventory separately; with one product both are identical.
7. **Utilities are expressions.** `E_cons`, `C_cons` and `H_cons` were variables tied by
   equality constraints; they are now derived quantities with the same values.
8. **Scenario factors that the notebooks generated but never used** (supplier
   availability, tableting capacity factors) are not carried.
9. **Movement variables** are only created for $t < |T|$, since the tracking constraint
   never referenced the last period's moves.
