"""Generates 02_network_design_core.ipynb. Kept so the notebook is reproducible."""

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(text):
    C.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    C.append(nbf.v4.new_code_cell(text.strip("\n")))


# ============================================================== title
md(r"""
# Centralized, distributed, or mobile? Designing a resilient drug supply network

**ChE 55100 — Semester Research Project 2, step 2 of 2**

Conventional pharmaceutical manufacturing uses a few large, fixed plants. That is cheap
when everything works. The question this project asks is what happens when something
breaks.

| Strategy | Idea | What you give up |
|---|---|---|
| **Centralized** | One large plant, ship everywhere | Long shipping distances, and a single point of failure |
| **Fixed distributed** | Several smaller plants near demand | Economies of scale in capital and production |
| **Mobile distributed** | Modular plants that can be *relocated* | Even less scale, plus relocation and re-qualification cost |

On ordinary operating cost, in a world where nothing goes wrong, distributed and mobile
manufacturing are hard to justify: you give up economies of scale and buy back only
shorter delivery distances. You will see that result below, and it is not a bug. It is
why real pharmaceutical manufacturing is centralized, and why the drug supply is as
fragile as it is.

**So the case for mobile manufacturing has to be a case about disruption.** This
notebook is built to test that case honestly, in three steps:

1. **Design** each network against normal demand and compare them on cost.
2. **Stress test** each one by taking away a manufacturing site, without warning, and
   measuring what it can do about it.
3. **Require resilience** as a design constraint, and find what it costs each strategy
   to satisfy it.

Step 3 is what turns the analysis into a recommendation, because it converts resilience
from an accident of structure into a price you can compare.

### How to use this notebook

1. Run it top to bottom once, unchanged. If `demand_regions.csv` from
   `01_demand_from_data.ipynb` is present it uses your real demand; otherwise it falls
   back to a synthetic country, so the notebook always runs.
2. Then change things in **Section 2 — Configuration**. That is the only cell you need
   to edit to explore the whole problem.
3. Work through **Section 10 — Experiments** and record what you find.

Expect roughly half a minute to run end to end. You do **not** need previous
optimization experience: Section 4 states the model in plain mathematics before any
code, and the code is written to match it symbol for symbol.
""")

# ============================================================== 1
md(r"""
## 1. Setup

We use `pyomo` to describe the model and `HiGHS` to solve it. HiGHS is free and open
source, so there is no license to install. If the next cell prints a version for
everything and says `HiGHS available: True`, you are ready.
""")

code(r"""
import math
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pyomo.version import version as pyomo_version

SOLVER = "appsi_highs"

print(f"numpy       {np.__version__}")
print(f"pandas      {pd.__version__}")
print(f"matplotlib  {matplotlib.__version__}")
print(f"pyomo       {pyomo_version}")
print(f"HiGHS available: {pyo.SolverFactory(SOLVER).available()}")

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})
""")

# ============================================================== 2
md(r"""
## 2. Configuration — the only cell you need to edit

Every number the model uses lives here.

**Three things to understand before you change numbers:**

- **Economies of scale are encoded in the cost tiers.** A large plant has the lowest
  capital cost *per unit of capacity* and the lowest production cost per unit. Modules
  are the most expensive on both counts. If you break that ordering, distributed
  manufacturing will win for the wrong reason.
- **Solve time is driven by the number of candidate sites, not demand regions.**
  Measured on the reference machine, all three strategies together take about 3 s at
  6 candidate sites and about 9 s at 8. Adding demand regions is much cheaper than
  adding candidate sites. Start small.
- **Capacity headroom controls how much the disruption hurts.** If every network is
  built with huge spare capacity, losing a site costs nothing and the experiment is
  pointless. If headroom is too tight, everything collapses. The defaults leave a
  modest margin, which is realistic for pharmaceutical manufacturing.
""")

code(r'''
CONFIG = {
    # ---- demand -------------------------------------------------------------
    # If this file exists (written by 01_demand_from_data.ipynb) it is used and
    # the synthetic settings below are ignored. Delete it or rename it to fall
    # back to the synthetic country.
    "demand_csv": "demand_regions.csv",
    "n_periods": 12,               # months in the planning horizon

    # Synthetic fallback only, used when demand_csv is missing.
    "synthetic_regions": 20,
    "synthetic_total_demand": 2000.0,

    # ---- candidate manufacturing sites --------------------------------------
    # Sites are placed on a coarse grid over the demand footprint. In your own
    # study, replace this with a justified list of real locations: existing plant
    # sites, industrial parks, ports, or wherever your technology review points.
    "n_sites": 6,

    # ---- capacity, as a FRACTION of total demand per period -----------------
    # One large plant covers 115% of national demand; one module covers 18%.
    # Expressing capacity relative to demand is what lets you swap in a
    # different drug, with a completely different volume, without retuning
    # every cost below.
    "capacity_fraction": {"large": 1.15, "small": 0.42, "module": 0.18},

    # ---- capital cost, $ per unit of capacity per period --------------------
    # Read this as "what one unit/month of installed capacity costs per month",
    # i.e. amortised capital. Large plants are cheapest per unit of capacity;
    # modules are dearest. THAT ORDERING IS THE ECONOMY OF SCALE. If you invert
    # it, distributed manufacturing wins for a reason that is not real.
    "capex_per_unit_capacity": {"large": 20.0, "small": 26.0, "module": 30.0},

    # ---- production cost, $ per unit of API ---------------------------------
    # Smaller plants also run less efficiently: more labour and overhead per
    # unit, worse purchasing power on inputs.
    "var_cost": {"large": 40.0, "small": 50.0, "module": 58.0},

    # ---- distribution -------------------------------------------------------
    # $ per unit per km. This is NOT bare truck freight, which for a high-value
    # pharmaceutical is almost negligible. Treat it as total distribution cost:
    # cold chain, handling, wholesaler margin and inventory in transit. At the
    # default it is about 15% of total cost for a centralized network, which is
    # an assumption you should test (Experiment D).
    "freight_per_unit_km": 0.010,

    # ---- one-off costs, as multiples of one module's monthly capital ---------
    # Kept as ratios so they stay sensible when you change drug and the
    # absolute scale of everything moves. The notebook prints the resulting
    # dollar figures so you can sanity-check them.
    "qualification_module_months": 1.5,  # GMP-qualify a site for production
    "relocation_module_months": 0.35,    # mobilise + re-qualify one module

    # ---- cost of failing to supply ------------------------------------------
    # $ per unit of demand left unmet. At the default this is 10x production
    # cost. It is a policy number, not a market price, and it deserves a
    # paragraph of justification in your report.
    "shortage_penalty": 500.0,

    # ---- structural limits --------------------------------------------------
    "max_fixed_sites": 6,        # ceiling for the fixed-distributed strategy
    "max_modules": 12,           # ceiling on fleet size; the model picks the size
    "max_modules_per_site": 3,   # physical limit on how many modules one site holds

    # ---- the disruption ------------------------------------------------------
    # A manufacturing site becomes unusable: contamination, a regulatory hold,
    # flood, fire, or loss of a critical utility. Section 7 tests the loss of
    # EVERY site each network relies on, one at a time, and reports the worst.
    "outage_start": 7,     # first month of the outage (1-based)
    "outage_length": 4,    # how many months it lasts

    # ---- solver -------------------------------------------------------------
    # None solves to proven optimality. Set e.g. 0.02 to accept a 2% gap, which
    # is much faster on larger problems. Section 5 reports the gap you accepted.
    "mip_gap": None,
}
''')

# ============================================================== 3
md(r"""
## 3. Geography and demand

Demand comes from `demand_regions.csv` if you have run `01_demand_from_data.ipynb`,
which means real Medicare Part D geography for a real drug. If the file is missing, a
synthetic US-shaped country is generated so this notebook always runs.

**Demand is constant over the horizon.** Each region needs the same amount every month.
That is a deliberate simplification, and an important one: it means nothing in the base
case rewards flexibility. A network that can move has no advantage over a well-sited
network that cannot, because there is nothing to chase. Any benefit mobility shows later
must therefore come from the disruption, not from demand dynamics.

If your drug is strongly seasonal, adding that seasonality is a good extension — but do
it *after* you have the disruption result, so you can tell the two effects apart.

### Candidate sites

Sites are placed on a coarse grid across the demand footprint, then nudged to the
nearest high-demand area. In your own study you should replace this with a justified list
of real candidate locations and explain where the list came from.

Distances are **great-circle (haversine) distances**, the standard first approximation
for freight. Real road distance is typically 15–25% longer, which is one of the
assumptions you should question in your report.
""")

code(r'''
def haversine_matrix(alat, alon, blat, blon):
    """Great-circle distance in km for every (a, b) pair. Returns len(a) x len(b)."""
    R = 6371.0
    p1 = np.radians(np.asarray(alat, dtype=float))[:, None]
    p2 = np.radians(np.asarray(blat, dtype=float))[None, :]
    dphi = p2 - p1
    dlam = (np.radians(np.asarray(blon, dtype=float))[None, :]
            - np.radians(np.asarray(alon, dtype=float))[:, None])
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def load_real_regions(path):
    """Read the demand file written by 01_demand_from_data.ipynb."""
    with open(path, encoding="utf-8") as f:
        first = f.readline()
    meta = first.lstrip("#").strip() if first.startswith("#") else ""
    df = pd.read_csv(path, comment="#")
    return df, meta


def make_synthetic_regions(cfg, seed=7):
    """Fallback US-shaped country so the notebook always runs."""
    rng = np.random.default_rng(seed)
    nr = cfg["synthetic_regions"]
    lon = np.linspace(-122.0, -71.0, nr) + rng.normal(0, 1.2, nr)
    lat = rng.uniform(30.0, 47.0, nr)
    weight = (1.0 + 0.8 * np.exp(-((lon + 118) ** 2) / 200.0)
                  + 1.0 * np.exp(-((lon + 75) ** 2) / 200.0))
    return pd.DataFrame({
        "region_name": [f"S{i:02d}" for i in range(nr)],
        "lat": lat, "lon": lon,
        "demand_per_period": cfg["synthetic_total_demand"] * weight / weight.sum(),
    })


def place_candidate_sites(regions, n_sites):
    """Coarse longitude bands, each site at the demand-weighted centre of its band."""
    lon = regions["lon"].to_numpy(float)
    lat = regions["lat"].to_numpy(float)
    w = regions["demand_per_period"].to_numpy(float)

    edges = np.quantile(lon, np.linspace(0, 1, n_sites + 1))
    edges[0] -= 1e-6
    site_lat, site_lon = [], []
    for i in range(n_sites):
        band = (lon > edges[i]) & (lon <= edges[i + 1])
        if not band.any():
            band = np.zeros_like(lon, dtype=bool)
            band[np.argmin(np.abs(lon - 0.5 * (edges[i] + edges[i + 1])))] = True
        site_lat.append(float(np.average(lat[band], weights=w[band])))
        site_lon.append(float(np.average(lon[band], weights=w[band])))
    return np.array(site_lat), np.array(site_lon)


# ---- load demand --------------------------------------------------------------
demand_path = Path(CONFIG["demand_csv"])
if demand_path.exists():
    regions, meta = load_real_regions(demand_path)
    SOURCE = f"real data — {meta}"
    print(f"Using {demand_path.name}")
    print(f"  {meta}\n")
else:
    regions = make_synthetic_regions(CONFIG)
    SOURCE = "synthetic fallback country"
    print(f"{demand_path.name} not found — using the synthetic country.")
    print("Run 01_demand_from_data.ipynb first to use real Part D demand.\n")

site_lat, site_lon = place_candidate_sites(regions, CONFIG["n_sites"])
dist = haversine_matrix(site_lat, site_lon, regions["lat"], regions["lon"])

# Demand is constant over the horizon: one column per period.
base_demand = regions["demand_per_period"].to_numpy(float)
demand = np.tile(base_demand[:, None], (1, CONFIG["n_periods"]))
MEAN_TOTAL = float(base_demand.sum())

# Capacities and capital costs are derived from demand, so the configuration in
# Section 2 keeps working when you change drug.
CAPACITY = {tier: frac * MEAN_TOTAL
            for tier, frac in CONFIG["capacity_fraction"].items()}
CAPEX = {tier: CONFIG["capex_per_unit_capacity"][tier] * CAPACITY[tier]
         for tier in CAPACITY}
ONCEOFF = {
    "qualification": CONFIG["qualification_module_months"] * CAPEX["module"],
    "relocation": CONFIG["relocation_module_months"] * CAPEX["module"],
}

print(f"Demand regions   : {len(regions)}")
print(f"Candidate sites  : {CONFIG['n_sites']}")
print(f"Periods          : {CONFIG['n_periods']} months")
print(f"Distance range   : {dist.min():.0f} to {dist.max():.0f} km")
print(f"Total demand     : {MEAN_TOTAL:,.0f} units per period")
print(f"Largest region   : {regions['demand_per_period'].max():,.0f} units per period "
      f"({regions['demand_per_period'].max() / MEAN_TOTAL:.1%} of the total)")

print("\nFacility options, derived from demand:")
print(f"  {'tier':<8s}{'capacity':>12s}{'% of demand':>13s}"
      f"{'capital $/period':>19s}{'$/unit produced':>18s}")
for tier in ("large", "small", "module"):
    print(f"  {tier:<8s}{CAPACITY[tier]:>12,.0f}{CAPACITY[tier] / MEAN_TOTAL:>12.0%}"
          f"{CAPEX[tier]:>19,.0f}{CONFIG['var_cost'][tier]:>18,.0f}")

print("\nOne-off costs:")
print(f"  qualify a site      ${ONCEOFF['qualification']:>12,.0f}")
print(f"  relocate a module   ${ONCEOFF['relocation']:>12,.0f}")
print(f"  unmet demand        ${CONFIG['shortage_penalty']:>12,.0f} per unit")

print("\nHow many facilities each strategy needs just to cover demand:")
print(f"  centralized        1 large plant  ({CAPACITY['large'] / MEAN_TOTAL:.0%} of demand)")
print(f"  fixed distributed  {math.ceil(MEAN_TOTAL / CAPACITY['small'])} small plants "
      f"(ceiling {CONFIG['max_fixed_sites']})")
print(f"  mobile             {math.ceil(MEAN_TOTAL / CAPACITY['module'])} modules "
      f"(ceiling {CONFIG['max_modules']}, at most "
      f"{CONFIG['max_modules_per_site']} per site)")
print("\nNote how differently granular these are. Part of what Section 7 measures is")
print("the value of that granularity, which is not the same thing as mobility.")
''')

code(r'''
def plot_network_geography(regions, site_lat, site_lon, dist):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3))

    d = regions["demand_per_period"].to_numpy(float)
    ax1.scatter(regions["lon"], regions["lat"], s=25 + 1300 * d / d.max(),
                alpha=0.5, color="#1f6f8b", edgecolor="white", linewidth=0.6,
                label="demand region", zorder=3)
    ax1.scatter(site_lon, site_lat, marker="^", s=130, color="#c1440e",
                edgecolor="white", linewidth=0.8, label="candidate site", zorder=4)
    for i, (la, lo) in enumerate(zip(site_lat, site_lon)):
        ax1.annotate(str(i), (lo, la), fontsize=7.5, fontweight="bold",
                     ha="center", va="center", color="white", zorder=5)
    ax1.set_xlabel("Longitude (deg)")
    ax1.set_ylabel("Latitude (deg)")
    ax1.set_title("Demand regions and candidate sites\n(marker area is demand per month)",
                  fontsize=10)
    ax1.legend(loc="lower left", fontsize=8, framealpha=0.9)

    # How far is each region from its nearest candidate site? If some regions are
    # a long way from every site, no strategy can serve them cheaply.
    nearest = dist.min(axis=0)
    order = np.argsort(-nearest)
    ax2.bar(range(len(nearest)), nearest[order], color="#1f6f8b", edgecolor="white")
    ax2.axhline(np.average(nearest, weights=d), color="#c1440e", ls="--", lw=1.4,
                label=f"demand-weighted mean {np.average(nearest, weights=d):.0f} km")
    ax2.set_xlabel("Demand region (sorted, worst first)")
    ax2.set_ylabel("Distance to nearest candidate site (km)")
    ax2.set_title("Best case delivery distance per region\n"
                  "no strategy can beat this", fontsize=10)
    ax2.legend(fontsize=8)

    fig.suptitle(f"Network geometry — {SOURCE.split('|')[0].strip()}", y=1.04, fontsize=10.5)
    fig.tight_layout()
    return fig


_ = plot_network_geography(regions, site_lat, site_lon, dist)
plt.show()
''')

# ============================================================== 4
md(r"""
## 4. The optimization model

Read this section before the code. The code below is a direct translation of it.

### Sets

| Symbol | Meaning |
|---|---|
| $s \in S$ | candidate manufacturing sites |
| $r \in R$ | demand regions |
| $t \in T$ | time periods (months) |

### Given data

| Symbol | Meaning |
|---|---|
| $D_{rt}$ | demand in region $r$, period $t$ (units) |
| $L_{sr}$ | distance from site $s$ to region $r$ (km) |
| $A_{st}$ | 1 if site $s$ is usable in period $t$, 0 during an outage |
| $K$ | capacity of one facility (units/period) |
| $c^{\text{cap}}$ | capital cost per facility per period (\$) |
| $c^{\text{prod}}$ | production cost (\$/unit) |
| $c^{\text{frt}}$ | distribution cost (\$/unit/km) |
| $c^{\text{qual}}$ | one-off site qualification cost (\$) |
| $c^{\text{reloc}}$ | cost to relocate one module once (\$) |
| $c^{\text{short}}$ | penalty per unit of unmet demand (\$) |
| $M^{\text{site}}$ | most modules one site can hold |
| $N^{\max}$ | most sites a fixed network may use |

### Decisions

| Symbol | Type | Meaning |
|---|---|---|
| $u_s$ | binary | site $s$ is qualified and used |
| $x_{srt}$ | $\ge 0$ | units shipped from $s$ to $r$ in $t$ |
| $p_{st}$ | $\ge 0$ | units produced at $s$ in $t$ |
| $g_{rt}$ | $\ge 0$ | unmet demand in $r$ in $t$ |
| $n_{st}$ | integer | modules stationed at $s$ in $t$ *(mobile only)* |
| $a_{st}, d_{st}$ | integer | modules arriving at / departing from $s$ in $t$ *(mobile only)* |
| $F$ | integer | fleet size *(mobile only)* |

### Objective

$$\min\; \underbrace{c^{\text{cap}}\,|T|\,F}_{\text{capital}} \;+\;
\underbrace{c^{\text{qual}}\sum_s u_s}_{\text{qualification}} \;+\;
\underbrace{c^{\text{prod}}\sum_{s,t} p_{st}}_{\text{production}} \;+\;
\underbrace{c^{\text{frt}}\sum_{s,r,t} L_{sr}x_{srt}}_{\text{freight}} \;+\;
\underbrace{c^{\text{reloc}}\sum_{s,t} a_{st}}_{\text{relocation}} \;+\;
\underbrace{c^{\text{short}}\sum_{r,t} g_{rt}}_{\text{shortage}}$$

For the two fixed strategies, $F$ is replaced by $\sum_s u_s$ and the relocation term
is zero.

### Constraints

**Demand is met, or explicitly recorded as a shortage.** Without $g_{rt}$ the model
would simply be infeasible when capacity is short, and you would learn nothing:

$$\sum_s x_{srt} + g_{rt} = D_{rt} \qquad \forall r, t$$

**Nothing ships that was not produced:**

$$p_{st} = \sum_r x_{srt} \qquad \forall s, t$$

**Capacity.** Fixed strategies are limited by whether the site is open; the mobile
strategy by how many modules are parked there. The availability flag $A_{st}$ is what
makes a site go dark:

$$p_{st} \le K u_s A_{st} \quad\text{(fixed)} \qquad\qquad p_{st} \le K n_{st} \quad\text{(mobile)}$$

**Footprint limit.** One site for centralized, at most $N^{\max}$ for fixed distributed:

$$\sum_s u_s \le 1 \qquad\text{or}\qquad \sum_s u_s \le N^{\max}$$

**Mobile only — modules dock only at qualified, available sites, at most $M^{\text{site}}$
of them, and the fleet is conserved:**

$$n_{st} \le M^{\text{site}} u_s A_{st} \qquad \sum_s n_{st} = F \quad \forall t$$

$$n_{st} = n_{s,t-1} - d_{st} + a_{st} \quad \forall s,\, t>1
\qquad \sum_s a_{st} = \sum_s d_{st} \quad \forall t
\qquad d_{st} \le n_{s,t-1}$$

Note the asymmetry that decides this whole project. When site $s$ goes offline, a fixed
plant there simply stops: $p_{st} \le K u_s A_{st} = 0$, and its capital is stranded. A
mobile fleet faces $n_{st} \le M^{\text{site}} u_s A_{st} = 0$, which forces the modules
to *leave* — and the flow constraints let them arrive somewhere else. Same shock,
different recourse. **Mobility does not create capacity; it relocates capital that would
otherwise be stranded.** Keep that sentence in mind when you interpret the results.

### Design decisions versus recourse decisions

This distinction is the heart of the analysis, and getting it wrong is the most common way
to overstate the value of flexibility.

If you tell the model about the outage up front, it will quietly build a network that
avoids the problem, and every strategy will look resilient. That is not resilience, it is
clairvoyance. Real networks are designed before anyone knows what will fail.

So the analysis has two stages:

1. **Design.** No outage. The model chooses sites, fleet size and initial placement,
   minimising cost. These decisions are now *committed*.
2. **Recourse.** A site fails. The design is frozen — same sites, same fleet size — and
   only *operational* decisions may respond: which region each site serves, and, for the
   mobile fleet, where the modules go from the outage onward.

Note that the footprint limit ($\sum_s u_s \le N^{\max}$) is a *design rule*, so it is
only imposed when the design is being chosen. A frozen design already satisfies whatever
rule produced it.

### The optional N-1 requirement

Section 8 asks a different question: what if resilience were a *design requirement*
rather than an accident of structure? Power system engineers call this **N-1**: the
network must keep working after losing any one component. Two extra constraints express
it. For the fixed strategies, capacity less one facility must still cover peak demand:

$$K\left(\sum_s u_s - 1\right) \ \ge\ \max_t \sum_r D_{rt}$$

For the mobile fleet it is subtler, because what you lose is however many modules were
concentrated at the failed site. Let $C$ be that worst concentration, $n_{st} \le C$.
Then you need both enough capacity left and somewhere for the stranded modules to dock:

$$K\,(F - C) \ \ge\ \max_t \sum_r D_{rt}
\qquad\qquad M^{\text{site}}\left(\sum_s u_s - 1\right) \ \ge\ F$$

The second constraint is easy to forget and its absence makes the model infeasible in a
confusing way. It is also the mathematical statement of something real: **a relocatable
module is worthless without a pre-qualified site to relocate it to.** The option has to
be bought in advance.

### A note on how relocation is modelled

The obvious formulation tracks movements between specific pairs of sites,
$\text{move}_{s_1 s_2 t}$, which needs $|S|^2|T|$ integer variables. But relocation
here is a **flat** mobilisation and re-qualification fee: it costs the same regardless
of origin. So the objective only ever depends on the *total* number of arrivals, and
tracking arrivals and departures per site, $a_{st}$ and $d_{st}$, gives exactly the
same optimum with only $2|S||T|$ integers.

Both formulations were implemented and checked to agree to four significant figures.
This matters as a modelling lesson: the pairwise version also makes the problem
**symmetric**, because thousands of solutions differ only in which interchangeable
module went where, and solvers are slow on symmetric problems. If you later make
relocation cost depend on distance, you will need the pairwise form back.
""")

code(r'''
TIER = {"centralized": "large", "fixed_distributed": "small", "mobile": "module"}


def build_model(cfg, dist, demand, strategy, capacity, capex, onceoff,
                available=None, fixed_design=None, n1_margin=False):
    """Build the MILP for one strategy. Mirrors the mathematics in Section 4.

    available    : boolean array [sites x periods]. False forces a site offline.
    fixed_design : freezes the design so only operational recourse can respond
                   to a surprise. Keys: "use" (0/1 per site), and for mobile
                   "fleet" plus "n_pre" (module placement to hold, -1 meaning
                   "free to re-optimise from here on").
    n1_margin    : require the network to survive losing any one site.
    """
    if strategy not in TIER:
        raise ValueError(f"strategy must be one of {list(TIER)}, got {strategy!r}")

    ns, nr = dist.shape
    nt = demand.shape[1]
    mobile = strategy == "mobile"
    tier = TIER[strategy]

    if available is None:
        available = np.ones((ns, nt), dtype=bool)

    cap = capacity[tier]            # K
    ccap = capex[tier]              # c_cap
    vcost = cfg["var_cost"][tier]   # c_prod
    per_site = cfg["max_modules_per_site"]   # M_site
    peak = demand.sum(axis=0).max()

    m = pyo.ConcreteModel(name=strategy)
    m.S = pyo.RangeSet(0, ns - 1)
    m.R = pyo.RangeSet(0, nr - 1)
    m.T = pyo.RangeSet(0, nt - 1)

    # ---- decision variables ------------------------------------------------
    m.use = pyo.Var(m.S, domain=pyo.Binary)                       # u_s
    m.ship = pyo.Var(m.S, m.R, m.T, domain=pyo.NonNegativeReals)  # x_srt
    m.prod = pyo.Var(m.S, m.T, domain=pyo.NonNegativeReals)       # p_st
    m.short = pyo.Var(m.R, m.T, domain=pyo.NonNegativeReals)      # g_rt

    if mobile:
        m.n = pyo.Var(m.S, m.T, domain=pyo.NonNegativeIntegers,       # n_st
                      bounds=(0, per_site))
        m.arrive = pyo.Var(m.S, m.T, domain=pyo.NonNegativeIntegers,  # a_st
                           bounds=(0, per_site))
        m.depart = pyo.Var(m.S, m.T, domain=pyo.NonNegativeIntegers,  # d_st
                           bounds=(0, per_site))
        m.fleet = pyo.Var(domain=pyo.NonNegativeIntegers,             # F
                          bounds=(0, cfg["max_modules"]))

    # ---- constraints -------------------------------------------------------
    @m.Constraint(m.R, m.T)
    def demand_balance(mm, r, t):
        return sum(mm.ship[s, r, t] for s in mm.S) + mm.short[r, t] == demand[r, t]

    @m.Constraint(m.S, m.T)
    def production_balance(mm, s, t):
        return mm.prod[s, t] == sum(mm.ship[s, r, t] for r in mm.R)

    if mobile:
        @m.Constraint(m.S, m.T)
        def capacity_limit(mm, s, t):
            return mm.prod[s, t] <= cap * mm.n[s, t]

        # An offline site forces its modules out: A_st = 0 makes n_st = 0.
        @m.Constraint(m.S, m.T)
        def dock_only_where_qualified(mm, s, t):
            return mm.n[s, t] <= per_site * mm.use[s] * int(available[s, t])

        @m.Constraint(m.T)
        def fleet_conserved(mm, t):
            return sum(mm.n[s, t] for s in mm.S) == mm.fleet

        # Period 0 is the initial placement, so no relocation is charged for it.
        @m.Constraint(m.S, m.T)
        def module_flow(mm, s, t):
            if t == 0:
                return mm.arrive[s, t] + mm.depart[s, t] == 0
            return mm.n[s, t] == mm.n[s, t - 1] - mm.depart[s, t] + mm.arrive[s, t]

        @m.Constraint(m.T)
        def relocation_balance(mm, t):
            return sum(mm.arrive[s, t] for s in mm.S) == sum(mm.depart[s, t] for s in mm.S)

        @m.Constraint(m.S, m.T)
        def cannot_move_absent_modules(mm, s, t):
            if t == 0:
                return pyo.Constraint.Skip
            return mm.depart[s, t] <= mm.n[s, t - 1]

        if n1_margin:
            # C, the worst concentration of modules at any one site: that is
            # what a single failure takes away.
            m.conc = pyo.Var(domain=pyo.NonNegativeIntegers, bounds=(0, per_site))

            @m.Constraint(m.S, m.T)
            def concentration(mm, s, t):
                return mm.n[s, t] <= mm.conc

            @m.Constraint()
            def n1_capacity(mm):
                return cap * (mm.fleet - mm.conc) >= peak

            @m.Constraint()
            def n1_docking(mm):
                return per_site * (sum(mm.use[s] for s in mm.S) - 1) >= mm.fleet
    else:
        # An offline site simply stops producing. Its capital is stranded.
        @m.Constraint(m.S, m.T)
        def capacity_limit(mm, s, t):
            return mm.prod[s, t] <= cap * mm.use[s] * int(available[s, t])

        # The footprint limit is a DESIGN rule, so it only applies when the
        # design is being chosen. A frozen design already obeys the rule that
        # produced it.
        if fixed_design is None:
            limit = 1 if strategy == "centralized" else cfg["max_fixed_sites"]
            if n1_margin and strategy == "centralized":
                limit = 2   # a single plant cannot survive losing itself

            @m.Constraint()
            def site_limit(mm):
                return sum(mm.use[s] for s in mm.S) <= limit

        if n1_margin:
            @m.Constraint()
            def n1_capacity(mm):
                return cap * (sum(mm.use[s] for s in mm.S) - 1) >= peak

    # ---- freeze the committed design, if one was handed in -----------------
    if fixed_design is not None:
        for s in m.S:
            m.use[s].fix(int(fixed_design["use"][s]))
        if mobile:
            m.fleet.fix(int(fixed_design["fleet"]))
            n_pre = fixed_design.get("n_pre")
            if n_pre is not None:
                for s in m.S:
                    for t in m.T:
                        if n_pre[s, t] >= 0:
                            m.n[s, t].fix(int(round(n_pre[s, t])))

    # ---- objective ---------------------------------------------------------
    @m.Objective(sense=pyo.minimize)
    def cost(mm):
        if mobile:
            capital = ccap * nt * mm.fleet
            reloc = onceoff["relocation"] * sum(mm.arrive[s, t]
                                                for s in mm.S for t in mm.T)
        else:
            capital = ccap * nt * sum(mm.use[s] for s in mm.S)
            reloc = 0.0
        qualification = onceoff["qualification"] * sum(mm.use[s] for s in mm.S)
        production = vcost * sum(mm.prod[s, t] for s in mm.S for t in mm.T)
        freight = cfg["freight_per_unit_km"] * sum(
            dist[s, r] * mm.ship[s, r, t] for s in mm.S for r in mm.R for t in mm.T)
        penalty = cfg["shortage_penalty"] * sum(mm.short[r, t]
                                                for r in mm.R for t in mm.T)
        return capital + qualification + production + freight + reloc + penalty

    return m


print("build_model defined. Strategies:", list(TIER))
''')

# ============================================================== 5
md(r"""
## 5. Design stage: solve all three strategies with nothing going wrong

Same data, same objective, three structural assumptions. That is what makes the
comparison fair — and making comparisons fair is most of the work in a real study.

The designs chosen here are **committed**. Section 7 will freeze them and then break
something, so whatever the model picks now is what it has to live with later.
""")

code(r'''
STRATEGIES = ["centralized", "fixed_distributed", "mobile"]
COST_CATEGORIES = ["Capital", "Qualification", "Production", "Freight",
                   "Relocation", "Shortage"]
LABELS = {"centralized": "Centralized", "fixed_distributed": "Fixed distributed",
          "mobile": "Mobile distributed"}


def solve(cfg, dist, demand, strategy, capacity, capex, onceoff,
          verbose=True, label="", **kwargs):
    """Solve one model. Returns None if there is no feasible solution at all,
    which is itself a result: some frozen designs simply cannot cope."""
    m = build_model(cfg, dist, demand, strategy, capacity, capex, onceoff, **kwargs)
    solver = pyo.SolverFactory(SOLVER)
    if cfg["mip_gap"] is not None:
        solver.config.mip_gap = cfg["mip_gap"]

    t0 = time.perf_counter()
    res = solver.solve(m, load_solutions=False)
    elapsed = time.perf_counter() - t0

    term = res.solver.termination_condition
    if term not in (pyo.TerminationCondition.optimal,
                    pyo.TerminationCondition.feasible,
                    pyo.TerminationCondition.maxTimeLimit):
        if verbose:
            print(f"  {strategy:<18s} {label:<12s} {elapsed:6.2f}s  "
                  f"NO FEASIBLE SOLUTION ({term})")
        return None
    m.solutions.load_from(res)
    if verbose:
        print(f"  {strategy:<18s} {label:<12s} {elapsed:6.2f}s  "
              f"total ${pyo.value(m.cost):,.0f}")
    return m


def design_of(m, strategy):
    """Extract the committed design so a later solve can be forced to live with it."""
    d = {"use": np.array([round(pyo.value(m.use[s])) for s in m.S])}
    if strategy == "mobile":
        d["fleet"] = round(pyo.value(m.fleet))
        d["n"] = np.array([[round(pyo.value(m.n[s, t])) for t in m.T] for s in m.S])
    return d


def summarize(m, cfg, dist, strategy, demand_total, capacity, capex, onceoff):
    """Decompose the optimal objective into the categories used for reporting."""
    nt = len(m.T)
    mobile = strategy == "mobile"
    tier = TIER[strategy]

    produced = sum(pyo.value(m.prod[s, t]) for s in m.S for t in m.T)
    freight = cfg["freight_per_unit_km"] * sum(
        dist[s, r] * pyo.value(m.ship[s, r, t]) for s in m.S for r in m.R for t in m.T)
    unmet = sum(pyo.value(m.short[r, t]) for r in m.R for t in m.T)
    if abs(unmet) < 1e-6 * demand_total:      # solver round-off, not a real shortage
        unmet = 0.0
    sites = sorted(s for s in m.S if pyo.value(m.use[s]) > 0.5)

    if mobile:
        units = round(pyo.value(m.fleet))
        moves = sum(round(pyo.value(m.arrive[s, t])) for s in m.S for t in m.T)
    else:
        units, moves = len(sites), 0

    return {
        "strategy": strategy,
        "Capital": capex[tier] * nt * units,
        "Qualification": onceoff["qualification"] * len(sites),
        "Production": cfg["var_cost"][tier] * produced,
        "Freight": freight,
        "Relocation": onceoff["relocation"] * moves,
        "Shortage": cfg["shortage_penalty"] * unmet,
        "Total": pyo.value(m.cost),
        "facilities": units,
        "sites_used": sites,
        "relocations": moves,
        "unmet_units": unmet,
        "unmet_fraction": unmet / demand_total if demand_total else 0.0,
        "mean_delivery_km": freight / (cfg["freight_per_unit_km"] * produced) if produced else 0.0,
    }


gap_note = ("proven optimal" if CONFIG["mip_gap"] is None
            else f"within {CONFIG['mip_gap']:.1%} gap")
print(f"DESIGN STAGE — no disruption, HiGHS ({gap_note})\n")

base_models, base_designs, rows = {}, {}, []
for strategy in STRATEGIES:
    m = solve(CONFIG, dist, demand, strategy, CAPACITY, CAPEX, ONCEOFF, label="design")
    base_models[strategy] = m
    base_designs[strategy] = design_of(m, strategy)
    rows.append(summarize(m, CONFIG, dist, strategy, demand.sum(),
                          CAPACITY, CAPEX, ONCEOFF))

table = pd.DataFrame(rows).set_index("strategy")
''')

code(r'''
cost_table = (table[COST_CATEGORIES + ["Total"]] / 1e6).round(2)
cost_table.index = [LABELS[s] for s in cost_table.index]
print("Cost breakdown, $ millions over the whole horizon")
print(cost_table.to_string())

print("\nNetwork design chosen")
detail = table[["facilities", "sites_used", "relocations",
                "mean_delivery_km", "unmet_units"]].copy()
detail["mean_delivery_km"] = detail["mean_delivery_km"].round(0)
detail.index = [LABELS[s] for s in detail.index]
print(detail.to_string())

def compare(label, alternative, reference):
    change = (alternative - reference) / reference
    verdict = "cheaper" if change < 0 else "more expensive"
    print(f"{label:<34s} {abs(change):6.1%} {verdict}")


base = table.loc["centralized", "Total"]
dist_total = table.loc["fixed_distributed", "Total"]
mob_total = table.loc["mobile", "Total"]
print()
compare("Fixed distributed vs centralized", dist_total, base)
compare("Mobile vs centralized", mob_total, base)
compare("Mobile vs fixed distributed", mob_total, dist_total)

print("\nAlso useful, because it is comparable across drugs:")
for strategy in STRATEGIES:
    print(f"  {LABELS[strategy]:<20s} "
          f"${table.loc[strategy, 'Total'] / demand.sum():6.2f} per unit delivered")

print("\n" + "=" * 74)
print("Read this result carefully, because it is probably not what you expected.")
print("With nothing going wrong, CENTRALIZED IS CHEAPEST. Economies of scale beat")
print("shorter delivery distances. This is not a flaw in the model: it is why real")
print("pharmaceutical manufacturing is centralized, and why the drug supply is as")
print("fragile as it is.")
print()
print("So the case for distributed or mobile manufacturing cannot be made on")
print("ordinary operating cost. Section 7 asks the question that can make it:")
print("what happens when a site goes down?")
print("=" * 74)
''')

# ============================================================== 6
md(r"""
## 6. Where the money goes

The decomposition matters far more than the totals, because it tells you which
assumption your conclusion actually rests on.

Look at the trade being made. Moving from centralized to distributed manufacturing buys
a large reduction in distribution cost, and pays for it with more capital and more
expensive production. Under the default parameters the saving does not cover the bill.
Whether it does in your study depends almost entirely on `freight_per_unit_km`, which is
the least certain number in Section 2 — so that is the one to attack first.
""")

code(r'''
def plot_cost_comparison(table, categories=COST_CATEGORIES):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    labels = [LABELS[s] for s in table.index]
    x = np.arange(len(table))
    colors = plt.cm.tab20(np.linspace(0, 0.6, len(categories)))

    bottom = np.zeros(len(table))
    for cat, color in zip(categories, colors):
        vals = table[cat].to_numpy() / 1e6
        if vals.max() <= 0:                      # never plot an all-zero category
            continue
        ax1.bar(x, vals, 0.6, bottom=bottom, label=cat, color=color,
                edgecolor="white", linewidth=0.5)
        bottom += vals
    for xi, tot in zip(x, bottom):
        ax1.annotate(f"${tot:.1f}M", (xi, tot), ha="center", va="bottom",
                     fontsize=10, fontweight="bold")
    ax1.set_xticks(x, labels, fontsize=9)
    ax1.set_ylabel("Total cost over horizon ($ millions)")
    ax1.set_xlabel("Network strategy")
    ax1.set_title("Total cost by category")
    ax1.set_ylim(0, bottom.max() * 1.15)
    ax1.legend(fontsize=8, ncol=2, loc="upper left", framealpha=0.95)

    km = table["mean_delivery_km"].to_numpy()
    bars = ax2.bar(x, km, 0.6, color="#1f6f8b", edgecolor="white")
    ax2.bar_label(bars, fmt="%.0f km", fontsize=9, padding=2)
    ax2.set_xticks(x, labels, fontsize=9)
    ax2.set_ylabel("Demand-weighted mean delivery distance (km)")
    ax2.set_xlabel("Network strategy")
    ax2.set_title("How far the product has to travel")
    ax2.set_ylim(0, km.max() * 1.18)

    fig.tight_layout()
    return fig


_ = plot_cost_comparison(table)
plt.show()
''')

code(r'''
def deployment_at(model, strategy, t):
    """Capacity units present at each site in period t."""
    if strategy == "mobile":
        return np.array([round(pyo.value(model.n[s, t])) for s in model.S])
    return np.array([round(pyo.value(model.use[s])) for s in model.S])


def plot_deployment(ax, regions, site_lat, site_lon, model, strategy, t,
                    offline=(), title=""):
    d = regions["demand_per_period"].to_numpy(float)
    ax.scatter(regions["lon"], regions["lat"], s=12 + 550 * d / d.max(),
               alpha=0.3, color="#1f6f8b", edgecolor="none", zorder=2)
    counts = deployment_at(model, strategy, t)
    for s, c in enumerate(counts):
        x, y = site_lon[s], site_lat[s]
        if s in offline:
            ax.scatter(x, y, marker="X", s=190, color="#8b1a1a",
                       edgecolor="white", linewidth=0.9, zorder=5)
        elif c > 0:
            ax.scatter(x, y, marker="s", s=150 + 85 * c, color="#c1440e",
                       edgecolor="white", linewidth=0.8, zorder=4)
            ax.annotate(str(c) if strategy == "mobile" else "",
                        (x, y), ha="center", va="center", color="white",
                        fontsize=9, fontweight="bold", zorder=6)
        else:
            ax.scatter(x, y, marker="s", s=45, facecolor="none",
                       edgecolor="#999999", linewidth=0.9, zorder=3)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("Longitude (deg)")
    return ax


fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.7), sharex=True, sharey=True)
for ax, strategy in zip(axes, STRATEGIES):
    used = table.loc[strategy, "facilities"]
    plot_deployment(ax, regions, site_lat, site_lon, base_models[strategy],
                    strategy, 0,
                    title=f"{LABELS[strategy]}\n{used} "
                          f"{'module' if strategy == 'mobile' else 'plant'}"
                          f"{'' if used == 1 else 's'}, "
                          f"${table.loc[strategy, 'Total'] / 1e6:.1f}M")
axes[0].set_ylabel("Latitude (deg)")
fig.suptitle("Network chosen by each strategy in the base case. Blue area is regional "
             "demand; orange squares are\nactive sites (mobile ones labelled with module "
             "count); hollow squares are candidate sites left unused.",
             y=1.10, fontsize=10)
fig.tight_layout()
plt.show()

mob = table.loc["mobile"]
print(f"Mobile fleet size chosen : {mob['facilities']} modules "
      f"({mob['facilities'] * CAPACITY['module']:,.0f} units/month capacity "
      f"against {MEAN_TOTAL:,.0f} units/month of demand, "
      f"{mob['facilities'] * CAPACITY['module'] / MEAN_TOTAL:.0%} of demand)")
print(f"Sites qualified          : {len(mob['sites_used'])} of {CONFIG['n_sites']}  "
      f"{mob['sites_used']}")
print(f"Relocations in base case : {mob['relocations']}  "
      f"(expected to be 0: demand never moves)")
''')

# ============================================================== 7
md(r"""
## 7. The stress test — losing a site

Now break something. A manufacturing site becomes unusable for several months:
contamination, a regulatory hold, a flood, a fire, the loss of a critical utility.

Rather than pick one convenient failure, we run an **N-1 contingency sweep**, the
standard reliability test in power systems: take each site the network actually relies
on, knock it out one at a time, and re-solve. Every network keeps the design it committed
to in Section 5 and must cope with operational decisions only.

What each network is allowed to do in response:

| | Response available |
|---|---|
| **Centralized** | ship from its one plant — which is the one that failed |
| **Fixed distributed** | run the surviving plants harder, ship further, and go short if capacity runs out |
| **Mobile distributed** | all of the above, *plus* relocate the stranded modules to another qualified site |

The number to watch is not just cost. **Unmet demand** is what a health authority would
actually care about, and it is reported separately for exactly that reason.
""")

code(r'''
OUT_START = CONFIG["outage_start"] - 1                       # config is 1-based
OUT_END = min(CONFIG["n_periods"], OUT_START + CONFIG["outage_length"])
if not 0 <= OUT_START < CONFIG["n_periods"]:
    raise ValueError(f"outage_start must be between 1 and {CONFIG['n_periods']}")


def freeze_for_outage(design, strategy, start):
    """Committed design, with mobile placement free to change from `start` on."""
    frozen = dict(design)
    if strategy == "mobile":
        n_pre = frozen["n"].copy()
        n_pre[:, start:] = -1          # -1 means "free to re-optimise"
        frozen["n_pre"] = n_pre
    return frozen


def stress_test(cfg, dist, demand, strategy, design, sites, base_total,
                start, end, verbose=False):
    """Knock out each site in turn. Returns one row per contingency."""
    ns, nt = cfg["n_sites"], cfg["n_periods"]
    rows = []
    for s in sites:
        avail = np.ones((ns, nt), dtype=bool)
        avail[s, start:end] = False
        m = solve(cfg, dist, demand, strategy, CAPACITY, CAPEX, ONCEOFF,
                  available=avail, fixed_design=freeze_for_outage(design, strategy, start),
                  verbose=verbose, label=f"lose site {s}")
        if m is None:
            # The committed design cannot even be operated. That is a result.
            rows.append({"site": s, "total": np.nan, "delta_pct": np.inf,
                         "unmet_pct": np.nan, "moves": np.nan, "feasible": False})
            continue
        r = summarize(m, cfg, dist, strategy, demand.sum(), CAPACITY, CAPEX, ONCEOFF)
        rows.append({"site": s, "total": r["Total"],
                     "delta_pct": (r["Total"] - base_total) / base_total * 100,
                     "unmet_pct": r["unmet_fraction"] * 100,
                     "moves": r["relocations"], "feasible": True})
    return pd.DataFrame(rows).set_index("site")


print(f"N-1 CONTINGENCY SWEEP — each site offline for months "
      f"{OUT_START + 1} to {OUT_END} "
      f"({OUT_END - OUT_START} of {CONFIG['n_periods']})\n")

sweep = {}
for strategy in STRATEGIES:
    sites = table.loc[strategy, "sites_used"]
    sweep[strategy] = stress_test(
        CONFIG, dist, demand, strategy, base_designs[strategy], sites,
        table.loc[strategy, "Total"], OUT_START, OUT_END)
    df = sweep[strategy]
    detail = "  ".join(f"site {s}: +{v:.1f}%" for s, v in df["delta_pct"].items())
    print(f"{LABELS[strategy]:<20s} {len(sites)} contingencies")
    print(f"  {detail}")
    print(f"  worst +{df['delta_pct'].max():.1f}%   "
          f"mean +{df['delta_pct'].mean():.1f}%   "
          f"worst unmet {df['unmet_pct'].max():.2f}% of demand\n")

worst_site = {s: int(sweep[s]["delta_pct"].idxmax()) for s in STRATEGIES}
''')

code(r'''
stress = pd.DataFrame({
    "Normal cost $M": table["Total"] / 1e6,
    "Worst case $M": [table.loc[s, "Total"] / 1e6
                      * (1 + sweep[s]["delta_pct"].max() / 100) for s in STRATEGIES],
    "Damage %": [sweep[s]["delta_pct"].max() for s in STRATEGIES],
    "Unmet %": [sweep[s].loc[worst_site[s], "unmet_pct"] for s in STRATEGIES],
    "Relocations": [sweep[s].loc[worst_site[s], "moves"] for s in STRATEGIES],
    "Worst site": [worst_site[s] for s in STRATEGIES],
}, index=STRATEGIES)
stress.index = [LABELS[s] for s in STRATEGIES]

print("Worst single-site failure each network can suffer\n")
print(stress.round(2).to_string())

print("\n" + "=" * 74)
c_unmet = stress.loc["Centralized", "Unmet %"]
m_unmet = stress.loc["Mobile distributed", "Unmet %"]
print(f"Centralized loses its only plant and leaves {c_unmet:.1f}% of a year's demand")
print(f"unsupplied. Mobile distributed leaves {m_unmet:.1f}%, because the modules at the")
print("failed site are not destroyed - they are relocated. The capital walks away")
print("from the problem instead of being stranded by it.")
print()
print("Note what this is NOT. Mobility does not create capacity. It preserves")
print("capital that a fixed network would lose. Part of the advantage you are")
print("looking at is also simple granularity: a fleet of many small units degrades")
print("more gracefully than one big one, whether or not it can move. Experiment F")
print("is how you separate those two effects, and your report should.")
print("=" * 74)
''')

code(r'''
def plot_stress(stress, sweep):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.2))
    labels = list(stress.index)
    short = ["Centralized", "Fixed dist.", "Mobile"]
    x = np.arange(len(labels))
    w = 0.38

    ax1.bar(x - w / 2, stress["Normal cost $M"], w, label="Normal operation",
            color="#1f6f8b", edgecolor="white")
    ax1.bar(x + w / 2, stress["Worst case $M"], w, label="Worst single failure",
            color="#c1440e", edgecolor="white")
    for xi, (b, r) in enumerate(zip(stress["Normal cost $M"], stress["Worst case $M"])):
        ax1.annotate(f"+{(r - b) / b * 100:.0f}%", (xi + w / 2, r), ha="center",
                     va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x, short, fontsize=9)
    ax1.set_ylabel("Total cost over horizon ($ millions)")
    ax1.set_xlabel("Network strategy")
    ax1.set_title("Cost of the worst single-site failure", fontsize=10)
    ax1.set_ylim(0, stress["Worst case $M"].max() * 1.18)
    ax1.legend(fontsize=8.5)

    bars = ax2.bar(x, stress["Unmet %"], 0.55, color="#8b1a1a", edgecolor="white")
    ax2.bar_label(bars, fmt="%.1f%%", fontsize=9, padding=2)
    ax2.set_xticks(x, short, fontsize=9)
    ax2.set_ylabel("Annual demand left unsupplied (%)")
    ax2.set_xlabel("Network strategy")
    ax2.set_title("Supply failure — what a health\nauthority would care about",
                  fontsize=10)
    ax2.set_ylim(0, max(stress["Unmet %"].max() * 1.25, 1.0))

    # Spread across contingencies: how much does it matter WHICH site fails?
    for i, strategy in enumerate(STRATEGIES):
        d = sweep[strategy]["delta_pct"].to_numpy()
        d = d[np.isfinite(d)]
        ax3.scatter(np.full(len(d), i), d, s=70, alpha=0.75,
                    color=["#1f6f8b", "#c1440e", "#4c8c2b"][i],
                    edgecolor="white", zorder=3)
        if len(d):
            ax3.plot([i - 0.22, i + 0.22], [d.mean()] * 2, color="#333333",
                     lw=1.6, zorder=4)
    ax3.set_xticks(x, short, fontsize=9)
    ax3.set_ylabel("Cost increase over normal operation (%)")
    ax3.set_xlabel("Network strategy")
    ax3.set_title("Every contingency, not just the worst\n"
                  "(bar is the mean)", fontsize=10)
    ax3.set_yscale("symlog", linthresh=1.0)
    ax3.set_ylim(0, None)

    fig.tight_layout()
    return fig


_ = plot_stress(stress, sweep)
plt.show()
''')

code(r'''
# How the mobile fleet actually responds to its own worst case.
s_out = worst_site["mobile"]
avail = np.ones((CONFIG["n_sites"], CONFIG["n_periods"]), dtype=bool)
avail[s_out, OUT_START:OUT_END] = False
mobile_hit = solve(CONFIG, dist, demand, "mobile", CAPACITY, CAPEX, ONCEOFF,
                   available=avail, verbose=False,
                   fixed_design=freeze_for_outage(base_designs["mobile"], "mobile",
                                                  OUT_START))

during = min(OUT_START, CONFIG["n_periods"] - 1)
after = min(OUT_END, CONFIG["n_periods"] - 1)
panels = [(0, "Before: month 1", ()),
          (during, f"During: month {during + 1}", (s_out,)),
          (after, f"After: month {after + 1}", () if after >= OUT_END else (s_out,))]

fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.7), sharex=True, sharey=True)
for ax, (t, title, offline) in zip(axes, panels):
    counts = deployment_at(mobile_hit, "mobile", t)
    plot_deployment(ax, regions, site_lat, site_lon, mobile_hit, "mobile", t,
                    offline=offline, title=f"{title} — {counts.sum()} modules deployed")
axes[0].set_ylabel("Latitude (deg)")
fig.suptitle(f"Mobile fleet response to losing site {s_out}. Red X is the disabled site; "
             f"orange squares are module\nlocations, labelled with count. The fleet size "
             f"never changes — only where it is.", y=1.10, fontsize=10)
fig.tight_layout()
plt.show()

grid = np.array([[round(pyo.value(mobile_hit.n[s, t])) for t in mobile_hit.T]
                 for s in mobile_hit.S])
print("Modules per site per month (rows are sites, columns are months 1-"
      f"{CONFIG['n_periods']}):\n")
for s in range(CONFIG["n_sites"]):
    flag = f"   <-- offline months {OUT_START + 1}-{OUT_END}" if s == s_out else ""
    print(f"  site {s}:  {'  '.join(str(v) for v in grid[s])}{flag}")

extra = stress.loc["Mobile distributed", "Relocations"] - table.loc["mobile", "relocations"]
print(f"\nRelocations caused by the outage : {extra:.0f}")
print(f"Cost of those relocations       : ${extra * ONCEOFF['relocation']:,.0f}")
print(f"What the fixed network paid instead: "
      f"${(stress.loc['Fixed distributed', 'Worst case $M'] - stress.loc['Fixed distributed', 'Normal cost $M']) * 1e6:,.0f}")
print("\nIf some modules do not return afterwards, that is not a bug: moving costs")
print("money, so the fleet only goes back if the distribution saving justifies it.")
''')

# ============================================================== 8
md(r"""
## 8. Buying resilience on purpose

Section 7 measured resilience that the networks happened to have. This section asks the
engineering question instead: **if surviving any single site failure were a requirement,
what would each strategy cost?**

That requirement is the N-1 rule from Section 4. Applying it changes the design:

- **Centralized** cannot satisfy it at all with one plant, so it is allowed a second.
  That doubles the most expensive item on its bill.
- **Fixed distributed** builds one more plant than it needs.
- **Mobile** must keep enough spare modules, and enough qualified sites, that the worst
  concentration can be relocated. It can satisfy this by *dispersing* rather than by
  buying redundancy — which is a genuinely different way to be resilient.

Then we stress-test the new designs the same way, to confirm the requirement did what it
was supposed to.
""")

code(r'''
print("N-1 DESIGN STAGE — resilience as a design requirement\n")

n1_models, n1_designs, n1_rows = {}, {}, []
for strategy in STRATEGIES:
    m = solve(CONFIG, dist, demand, strategy, CAPACITY, CAPEX, ONCEOFF,
              n1_margin=True, label="N-1 design")
    if m is None:
        raise RuntimeError(
            f"{strategy}: no N-1 feasible design exists. Raise max_fixed_sites, "
            "max_modules or max_modules_per_site, or add candidate sites.")
    n1_models[strategy] = m
    n1_designs[strategy] = design_of(m, strategy)
    n1_rows.append(summarize(m, CONFIG, dist, strategy, demand.sum(),
                             CAPACITY, CAPEX, ONCEOFF))
n1_table = pd.DataFrame(n1_rows).set_index("strategy")

print("\nStress-testing the N-1 designs\n")
n1_sweep = {}
for strategy in STRATEGIES:
    n1_sweep[strategy] = stress_test(
        CONFIG, dist, demand, strategy, n1_designs[strategy],
        n1_table.loc[strategy, "sites_used"], n1_table.loc[strategy, "Total"],
        OUT_START, OUT_END)
    print(f"  {LABELS[strategy]:<20s} worst case now "
          f"+{n1_sweep[strategy]['delta_pct'].max():.1f}%   "
          f"worst unmet {n1_sweep[strategy]['unmet_pct'].max():.2f}%")
''')

code(r'''
comparison = pd.DataFrame({
    "Cost-optimal $M": table["Total"] / 1e6,
    "Its worst case $M": stress["Worst case $M"].to_numpy(),
    "N-1 design $M": n1_table["Total"] / 1e6,
    "Premium for N-1 %": (n1_table["Total"] - table["Total"]) / table["Total"] * 100,
    "N-1 worst case $M": [n1_table.loc[s, "Total"] / 1e6
                          * (1 + n1_sweep[s]["delta_pct"].max() / 100)
                          for s in STRATEGIES],
    "Facilities": [f"{table.loc[s, 'facilities']} -> {n1_table.loc[s, 'facilities']}"
                   for s in STRATEGIES],
    "Sites": [f"{len(table.loc[s, 'sites_used'])} -> {len(n1_table.loc[s, 'sites_used'])}"
              for s in STRATEGIES],
}, index=STRATEGIES)
comparison.index = [LABELS[s] for s in STRATEGIES]

print("Cost-optimal design versus design required to survive any one failure\n")
print(comparison.round(2).to_string())

# ---- the insurance question -------------------------------------------------
c_normal = table.loc["centralized", "Total"]
c_worst = stress.loc["Centralized", "Worst case $M"] * 1e6

print("\n" + "-" * 74)
print("THE INSURANCE QUESTION")
print("-" * 74)
print("Compared with the cost-optimal centralized network, each alternative costs")
print("more every year but loses less when a site fails. The break-even failure")
print("probability is the annual chance of a site outage above which the more")
print("expensive network is the cheaper choice in expectation.\n")

for strategy in ["fixed_distributed", "mobile"]:
    premium = table.loc[strategy, "Total"] - c_normal
    own_loss = (stress.loc[LABELS[strategy], "Worst case $M"] * 1e6
                - table.loc[strategy, "Total"])
    avoided = (c_worst - c_normal) - own_loss
    print(f"{LABELS[strategy]}")
    print(f"  extra cost every year      ${premium:>14,.0f}")
    print(f"  loss avoided when hit      ${avoided:>14,.0f}")
    if avoided > 0:
        print(f"  break-even probability     {premium / avoided:>14.1%} per year")
        print(f"  -> worth it if a site outage is more likely than "
              f"{premium / avoided:.0%} in any given year")
    else:
        print("  never worth it under these parameters")
    print()

print("Whether that break-even probability is high or low is the judgement your")
print("report has to make, and it is a question about the world, not about the model.")
print("Go and find out how often pharmaceutical plants actually go offline. The FDA")
print("shortage database and warning letters are the place to start.")
''')

code(r'''
def plot_resilience_tradeoff(table, stress, n1_table, n1_sweep):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    colors = {"centralized": "#1f6f8b", "fixed_distributed": "#c1440e",
              "mobile": "#4c8c2b"}

    # Left: normal cost versus worst-case cost. Down and left is better.
    for strategy in STRATEGIES:
        x0 = table.loc[strategy, "Total"] / 1e6
        y0 = stress.loc[LABELS[strategy], "Worst case $M"]
        x1 = n1_table.loc[strategy, "Total"] / 1e6
        y1 = x1 * (1 + n1_sweep[strategy]["delta_pct"].max() / 100)
        ax1.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="->", color=colors[strategy],
                                     lw=1.5, alpha=0.65))
        ax1.scatter([x0], [y0], s=110, color=colors[strategy], edgecolor="white",
                    linewidth=1.0, zorder=4, label=LABELS[strategy])
        ax1.scatter([x1], [y1], s=110, color=colors[strategy], edgecolor="white",
                    linewidth=1.0, marker="D", zorder=4)
    lim = max(ax1.get_xlim()[1], ax1.get_ylim()[1])
    ax1.plot([0, lim], [0, lim], ls=":", color="#999999", lw=1.0,
             label="failure costs nothing")
    ax1.scatter([], [], s=90, color="#666666", marker="o", label="cost-optimal design")
    ax1.scatter([], [], s=90, color="#666666", marker="D", label="built for N-1")
    ax1.set_xlabel("Cost in normal operation ($ millions)")
    ax1.set_ylabel("Cost in the worst single failure ($ millions)")
    ax1.set_title("The whole trade-off in one picture\n"
                  "arrows show what the N-1 requirement does", fontsize=10)
    ax1.legend(fontsize=8, loc="upper left")

    # Right: what the N-1 requirement costs, and what it buys.
    x = np.arange(len(STRATEGIES))
    w = 0.38
    prem = [(n1_table.loc[s, "Total"] - table.loc[s, "Total"])
            / table.loc[s, "Total"] * 100 for s in STRATEGIES]
    before = [stress.loc[LABELS[s], "Damage %"] for s in STRATEGIES]
    after = [n1_sweep[s]["delta_pct"].max() for s in STRATEGIES]
    ax2.bar(x - w / 2, before, w, label="Damage, cost-optimal design",
            color="#8b1a1a", edgecolor="white")
    ax2.bar(x + w / 2, after, w, label="Damage, N-1 design",
            color="#4c8c2b", edgecolor="white")
    for xi, (b, a, p) in enumerate(zip(before, after, prem)):
        ax2.annotate(f"+{p:.0f}% to build", (xi, max(b, a)),
                     textcoords="offset points", xytext=(0, 8), ha="center",
                     fontsize=8, fontweight="bold")
    ax2.set_xticks(x, ["Centralized", "Fixed dist.", "Mobile"], fontsize=9)
    ax2.set_ylabel("Cost increase in the worst failure (%)")
    ax2.set_xlabel("Network strategy")
    ax2.set_title("What the N-1 requirement removes,\nand what it costs to impose",
                  fontsize=10)
    ax2.set_yscale("symlog", linthresh=1.0)
    ax2.set_ylim(0, max(before) * 3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    return fig


_ = plot_resilience_tradeoff(table, stress, n1_table, n1_sweep)
plt.show()

cheapest_n1 = n1_table["Total"].idxmin()
print(f"Cheapest way to satisfy the N-1 requirement: {LABELS[cheapest_n1]} "
      f"at ${n1_table.loc[cheapest_n1, 'Total'] / 1e6:.2f}M")
print(f"Most expensive: {LABELS[n1_table['Total'].idxmax()]} at "
      f"${n1_table['Total'].max() / 1e6:.2f}M")
spread = (n1_table["Total"].max() - n1_table["Total"].min()) / n1_table["Total"].min()
print(f"Spread between them: {spread:.1%}")
print("\nIf that spread is small, the honest conclusion is that the three strategies")
print("are close once resilience is required, and the choice turns on factors this")
print("model does not contain: how fast a module can really be re-qualified, whether")
print("failures come one at a time, and whether demand stays where you left it.")
''')

md(r"""
## 9. Verification — do not trust a model you have not tried to break

An optimization model will always return *a* number. Before you believe it, check that
it behaves correctly in cases where you already know the answer. The cell below runs
five such checks and will raise an error if any fails.

These are the kinds of checks your midterm report should show evidence of. "The solver
said optimal" is not verification.
""")

code(r'''
def verify(tol=1e-6):
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    total_demand = demand.sum()

    # 1. Conservation: everything demanded is either shipped or recorded as unmet.
    for strategy, m in base_models.items():
        shipped = sum(pyo.value(m.ship[s, r, t]) for s in m.S for r in m.R for t in m.T)
        unmet = sum(pyo.value(m.short[r, t]) for r in m.R for t in m.T)
        err = abs(shipped + unmet - total_demand)
        check(f"{strategy}: shipped + unmet = demand", err < 1e-4 * total_demand,
              f"error {err:.2e} units")

    # 2. Nothing is produced at a site that was never qualified.
    for strategy, m in base_models.items():
        leaks = [(s, t) for s in m.S for t in m.T
                 if pyo.value(m.prod[s, t]) > tol and pyo.value(m.use[s]) < 0.5]
        check(f"{strategy}: no output at unqualified sites", not leaks, str(leaks))

    # 3. Capacity is never exceeded. Cheap to check and catches unit errors.
    for strategy, m in base_models.items():
        cap = CAPACITY[TIER[strategy]]
        if strategy == "mobile":
            over = [(s, t) for s in m.S for t in m.T
                    if pyo.value(m.prod[s, t]) > cap * pyo.value(m.n[s, t]) + 1e-4]
        else:
            over = [(s, t) for s in m.S for t in m.T
                    if pyo.value(m.prod[s, t]) > cap * pyo.value(m.use[s]) + 1e-4]
        check(f"{strategy}: capacity respected", not over, str(over[:3]))

    # 4. The mobile fleet is conserved: modules move, they are not created.
    m = base_models["mobile"]
    per_period = [sum(round(pyo.value(m.n[s, t])) for s in m.S) for t in m.T]
    check("mobile: fleet size constant over time",
          len(set(per_period)) == 1, f"counts {per_period}")

    # 5. The outage really is enforced: nothing produced at the dark site.
    violations = [(s, t) for s in mobile_hit.S for t in mobile_hit.T
                  if s == worst_site["mobile"] and OUT_START <= t < OUT_END
                  and pyo.value(mobile_hit.prod[s, t]) > tol]
    check("outage enforced: no output at the offline site", not violations,
          str(violations))

    # 6. A failure can never make a network cheaper. If it does, the design was
    #    not actually frozen and the whole comparison is meaningless.
    bad = [(s, v) for s in STRATEGIES
           for v in [sweep[s]["delta_pct"].min()] if v < -1e-4]
    check("failure never reduces cost", not bad,
          ", ".join(f"{s} min {sweep[s]['delta_pct'].min():+.3f}%" for s in STRATEGIES))

    # 7. The N-1 requirement cannot be free, and must reduce worst-case damage.
    check("N-1 design costs more than cost-optimal",
          bool((n1_table["Total"] >= table["Total"] - 1.0).all()),
          ", ".join(f"{s} {(n1_table.loc[s,'Total']-table.loc[s,'Total'])/1e6:+.2f}M"
                    for s in STRATEGIES))
    check("N-1 design eliminates unmet demand in every contingency",
          all(n1_sweep[s]["unmet_pct"].max() < 1e-6 for s in STRATEGIES),
          ", ".join(f"{s} {n1_sweep[s]['unmet_pct'].max():.3f}%" for s in STRATEGIES))

    # 8. Limit case: make distribution free and geography stops mattering, so the
    #    strategy with the best economies of scale must win.
    free = {**CONFIG, "freight_per_unit_km": 0.0}
    totals = {}
    for strategy in STRATEGIES:
        mm = solve(free, dist, demand, strategy, CAPACITY, CAPEX, ONCEOFF,
                   verbose=False)
        totals[strategy] = pyo.value(mm.cost)
    check("limit case: free distribution, centralized wins",
          min(totals, key=totals.get) == "centralized",
          ", ".join(f"{k} ${v/1e6:.2f}M" for k, v in totals.items()))

    # 9. Limit case: make distribution expensive enough and the ranking must
    #    invert, because now only proximity to demand matters.
    dear = {**CONFIG, "freight_per_unit_km": CONFIG["freight_per_unit_km"] * 20}
    totals = {}
    for strategy in STRATEGIES:
        mm = solve(dear, dist, demand, strategy, CAPACITY, CAPEX, ONCEOFF,
                   verbose=False)
        totals[strategy] = pyo.value(mm.cost)
    check("limit case: 20x distribution cost, centralized loses",
          min(totals, key=totals.get) != "centralized",
          ", ".join(f"{k} ${v/1e6:.2f}M" for k, v in totals.items()))

    # 10. With no disruption, capacity is ample and demand should be fully met.
    check("base case: demand fully met by every strategy",
          bool((table["unmet_units"] < 1e-4).all()),
          table["unmet_units"].to_dict())

    width = max(len(n) for n, _, _ in checks)
    failed = 0
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
        failed += not ok
    print()
    if failed:
        raise AssertionError(f"{failed} verification check(s) failed")
    print(f"All {len(checks)} verification checks passed.")


verify()
''')

# ============================================================== 8
md(r"""
## 10. Experiments

Each of these is an edit in Section 2 followed by a re-run. Record the numbers, not just
the direction, and explain the mechanism in your own words. A report that presents three
of these properly is worth far more than one that lists all eight superficially.

### The ones that decide your conclusion

**A. How long does the outage have to last?** Sweep `outage_length` from 1 to the full
horizon and plot worst-case damage against duration for all three strategies. A short
outage can be absorbed by shipping further; a long one cannot. Find the crossover, and
explain why the mobile curve has a different *shape*, not just a different level.

**B. What is a plant outage actually worth avoiding?** The break-even probabilities in
Section 8 are only meaningful next to a real failure rate. Go and estimate one: FDA
warning letters, import alerts, recall records and the FDA drug-shortage database all
document real plant-level interruptions. Then state plainly whether the premium is
justified. This is the single most valuable paragraph you can write.

**C. Attack the number your answer rests on.** Sweep `freight_per_unit_km` from a tenth of
the default to ten times it, and find where centralized stops winning in normal
operation. Then find, in the literature, what distribution actually costs for your drug.
If the break-even is far from reality, say so — a negative result that is honestly
established is a good result.

### The ones that test whether you understand the model

**D. Price the regulator in.** Raise `qualification_module_months` and
`relocation_module_months` toward realistic GMP figures. Two things should happen: the
mobile fleet qualifies fewer sites, and at some point it stops relocating even when a
site goes dark, because moving costs more than the shortage penalty. Find that threshold.
It is the strongest quantitative argument *against* mobile manufacturing available to
you, and finding it is worth more than advocacy.

**E. Break the economies of scale.** Set all three `var_cost` entries equal and all three
`capex_per_unit_capacity` entries equal. Distributed manufacturing should now win on
distribution cost alone. Explain why this confirms the default result was driven by scale
economies rather than by an artefact of the formulation.

**F. Separate mobility from granularity.** This one matters, because Section 7 conflates
them. Mobile has 6 small units; fixed-distributed has 3 larger ones, so some of mobile's
resilience is just finer granularity. Isolate it: set
`capacity_fraction["small"] = capacity_fraction["module"]` and
`max_fixed_sites = max_modules` so the fixed network is a fleet of the same many small
plants that simply cannot move. Re-run the stress test. Whatever advantage mobile retains
is the value of *mobility alone*. Report both numbers.

**G. Make failures correlated.** Real disruptions are not always isolated — a hurricane,
a regional power failure or a single contaminated raw-material supplier can take out
several sites at once. Knock out the two nearest sites simultaneously by editing the
availability array directly. Mobile should do relatively better as failures multiply,
because dispersed capacity is harder to hit. Confirm or refute that.

**H. Put demand back in motion.** Add seasonality or a regional demand surge (an epidemic,
say) on top of the static profile. Mobility now has two justifications rather than one.
Design an experiment that separates the value of chasing demand from the value of
surviving failure, and report them separately.
""")

md(r"""
## 11. What this notebook is not

Be honest about these in your report. Every one of them is a legitimate extension, and
naming a limitation is worth more marks than pretending it does not exist.

- **No inventory.** This is the most important omission. Production must meet demand in
  the same period, so a fixed network has no way to build a buffer before an outage. Real
  manufacturers hold safety stock precisely because it is cheaper than flexible capacity.
  Adding inventory would genuinely weaken the case for mobile manufacturing, and a report
  that acknowledges this is far stronger than one that does not.
- **One product, one stage.** Real networks have raw material suppliers, API synthesis,
  drug product manufacture, warehouses and distribution. This collapses all of it into a
  single production stage, so it cannot say anything about where in the chain the
  bottleneck really is.
- **One failure, known duration.** The outage happens once, at a scheduled time, and
  everyone knows when it will end. Real disruptions have uncertain duration, which is
  what makes them hard to plan around.
- **Recourse is instantaneous.** A module relocates and produces within the same month.
  Real mobilisation, installation, commissioning and re-qualification takes many months,
  and adding that delay would cut the measured resilience benefit substantially. This is
  probably the single biggest reason to treat the mobile advantage here as an upper bound.
- **Demand is static and deterministic.** No seasonality, no growth, no uncertainty.
- **Great-circle distances** understate real road distance by roughly 15–25%.
- **State centroids** put California's demand in the middle of the state rather than in
  Los Angeles and the Bay Area.
- **Cost is the only objective.** Nothing here values equitable access, lead time,
  patient outcomes, or the political reality that a drug shortage is not simply a
  financial penalty.

### The honest summary of what this model can tell you

It can tell you whether, under a stated set of cost assumptions, a relocatable fleet
recovers from a site failure more cheaply than a fixed network of comparable capacity, and
how large the disruption has to be before that matters. It cannot tell you whether mobile
pharmaceutical manufacturing is a good idea, because that depends on re-qualification
timelines, regulatory acceptance and inventory policy that are outside its scope. Say both
things in your conclusion.
""")

nb["cells"] = C
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})

with open("02_network_design_core.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"wrote 02_network_design_core.ipynb  ({len(C)} cells)")
