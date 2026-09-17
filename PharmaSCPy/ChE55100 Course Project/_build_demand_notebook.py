"""Generates 01_demand_from_data.ipynb. Kept so the notebook is reproducible."""

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(text):
    C.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    C.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Where is the demand? Building a geographic demand model from real data

**ChE 55100 — Semester Research Project 2, step 1 of 2**

Before you can decide *where* to put manufacturing capacity, you need to know where the
patients are. This notebook turns a public CMS dataset into the demand model that
`02_network_design_core.ipynb` optimizes against.

It does four things:

1. **Screens your drug** against the data, and tells you honestly whether the data can
   support the study you want to do. Do this *before* you commit to a drug.
2. **Extracts state-level demand** for that drug and reconciles the state total against
   the published national total, so you can prove your extraction is correct.
3. **Converts prescriptions into kilograms of API per month**, which is what a
   manufacturing model actually needs.
4. **Aggregates states into demand regions** and writes a small CSV for the model.

### The data

`Medicare Part D Prescribers by Geography and Drug`, published annually by CMS. Each row
is one drug in one state, with claim counts, standardized 30-day fill counts, total drug
cost, and beneficiary counts. The files live in `../data/`.

### Read this before choosing a drug

Part D covers **outpatient retail prescriptions for Medicare beneficiaries**, who are
mostly aged 65 and over. It therefore:

- **undercounts national demand**, because it excludes commercial insurance, Medicaid and
  cash payers;
- **skews old**, so paediatric and maternal drugs are badly represented;
- **barely sees hospital-administered injectables**, because those are billed under
  Part B, not Part D.

That last point sinks more projects than any other. The screen in Section 3 exists to
catch it in week 4 rather than week 10.
""")

md(r"""
## 1. Setup
""")

code(r"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path("../data")

print(f"numpy      {np.__version__}")
print(f"pandas     {pd.__version__}")
print(f"matplotlib {matplotlib.__version__}")

available = sorted(DATA_DIR.glob("Medicare_Part_D_Prescribers_by_Geography_and_Drug_*.csv"))
if not available:
    raise FileNotFoundError(
        f"No Part D files found in {DATA_DIR.resolve()}.\n"
        "Download 'Medicare Part D Prescribers - by Geography and Drug' from "
        "https://data.cms.gov and place the yearly CSVs there."
    )
print(f"\nFound {len(available)} yearly file(s): "
      f"{available[0].stem[-4:]} to {available[-1].stem[-4:]}")

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})
""")

md(r"""
## 2. Configuration — the only cell you need to edit

The defaults describe **amoxicillin**, a high-volume oral antibiotic with a documented
2022–23 shortage. It is the easiest drug to get right, which makes it a good reference
even if your team studies something else.
""")

code(r'''
CONFIG = {
    # ---- which drug and which year -----------------------------------------
    # Matching is on the Gnrc_Name column. Use "exact" unless you have checked
    # what "contains" pulls in: searching for "Amoxicillin" with "contains" also
    # matches "Amoxicillin/Potassium Clav", which is a different product
    # (Augmentin). Section 3 shows you exactly what your setting matches.
    "generic_name": "Amoxicillin",
    "match_mode": "exact",          # "exact" or "contains"
    "year": 2022,

    # ---- turning prescriptions into kilograms of API ------------------------
    # A "30-day fill" is 30 days of therapy. So:
    #   API mass = fills x 30 days x mg per day, converted to kg.
    # Look your value up in the label or DailyMed and cite it in your report.
    # 1500 mg/day is a common adult amoxicillin regimen (500 mg three times daily).
    "mg_per_day": 1500.0,
    "days_per_fill": 30.0,

    # ---- scaling beyond Medicare -------------------------------------------
    # 1.0 models Medicare Part D demand only, which is defensible and honest.
    # If you scale to the whole US population, justify the factor in your report
    # and state it as an assumption. Do not quietly multiply by 6.
    "demand_scale_factor": 1.0,

    # ---- geography ---------------------------------------------------------
    # Alaska and Hawaii are served by air and sea freight, not trucks, so a
    # great-circle road-freight model handles them badly. Excluded by default;
    # their demand is still reported so you can discuss the omission.
    "exclude_non_contiguous": True,
    "n_demand_regions": 20,         # states are clustered down to this many regions

    # ---- output ------------------------------------------------------------
    "output_csv": "demand_regions.csv",
}
''')

md(r"""
## 3. Does the data support your drug?

This is the most important cell in the notebook. It checks your chosen drug against
four reference drugs and reports, for each: how many states report it, how the state
total compares with the published national total, and the overall volume.

**Cisplatin is included deliberately.** It was one of the most serious drug shortages of
2023, it is an obvious and appealing case study, and Part D can tell you almost nothing
about it, because it is administered in hospitals and billed under Part B. Watch what
the screen says about it.
""")

code(r'''
NUMERIC_COLUMNS = ["Tot_Clms", "Tot_30day_Fills", "Tot_Drug_Cst", "Tot_Benes",
                   "Tot_Prscrbrs"]
TEXT_COLUMNS = ["Prscrbr_Geo_Lvl", "Prscrbr_Geo_Desc", "Brnd_Name", "Gnrc_Name"]


def load_year(year, data_dir=DATA_DIR):
    """Read one yearly Part D file and clean the columns we use."""
    path = data_dir / f"Medicare_Part_D_Prescribers_by_Geography_and_Drug_{year}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Available years: "
                                f"{[p.stem[-4:] for p in available]}")
    df = pd.read_csv(path, dtype=str, low_memory=False)
    df.columns = df.columns.str.strip()
    for col in TEXT_COLUMNS:
        df[col] = df[col].str.strip()
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            # Values arrive as text with thousands separators and dollar signs.
            df[col] = pd.to_numeric(
                df[col].str.replace(",", "", regex=False).str.replace("$", "", regex=False),
                errors="coerce")
    return df


def select_drug(df, generic_name, match_mode):
    upper = df["Gnrc_Name"].str.upper()
    target = generic_name.upper()
    if match_mode == "exact":
        return df[upper == target]
    if match_mode == "contains":
        return df[upper.str.contains(target, na=False, regex=False)]
    raise ValueError("match_mode must be 'exact' or 'contains'")


def screen_drug(df, generic_name, match_mode="exact"):
    """How well can Part D see this drug?"""
    sub = select_drug(df, generic_name, match_mode)
    states = sub[sub["Prscrbr_Geo_Lvl"] == "State"]
    national = sub[sub["Prscrbr_Geo_Lvl"] == "National"]

    state_fills = states["Tot_30day_Fills"].sum()
    national_fills = national["Tot_30day_Fills"].sum()
    n_states = states["Prscrbr_Geo_Desc"].nunique()

    if national_fills == 0:
        verdict = "NOT IN DATA"
    elif n_states < 25 or national_fills < 50_000:
        verdict = "TOO SPARSE"
    elif n_states < 45:
        verdict = "MARGINAL"
    else:
        verdict = "USABLE"

    return {
        "drug": generic_name,
        "states reporting": n_states,
        "national 30-day fills": national_fills,
        "state total fills": state_fills,
        "state/national": state_fills / national_fills if national_fills else np.nan,
        "generic variants": sub["Gnrc_Name"].nunique(),
        "verdict": verdict,
    }


raw = load_year(CONFIG["year"])
print(f"Loaded {CONFIG['year']}: {len(raw):,} rows, "
      f"{raw['Gnrc_Name'].nunique():,} distinct generic names\n")

REFERENCE_DRUGS = [("Amoxicillin", "exact"), ("Albuterol Sulfate", "contains"),
                   ("Methotrexate", "contains"), ("Metformin Hcl", "exact"),
                   ("Cisplatin", "exact")]

rows = [screen_drug(raw, CONFIG["generic_name"], CONFIG["match_mode"])]
rows[0]["drug"] = f"{CONFIG['generic_name']}  <-- yours"
for name, mode in REFERENCE_DRUGS:
    if name.upper() != CONFIG["generic_name"].upper():
        rows.append(screen_drug(raw, name, mode))

screen = pd.DataFrame(rows).set_index("drug")
fmt = screen.copy()
fmt["national 30-day fills"] = fmt["national 30-day fills"].map("{:,.0f}".format)
fmt["state total fills"] = fmt["state total fills"].map("{:,.0f}".format)
fmt["state/national"] = fmt["state/national"].map("{:.1%}".format)
print("Data suitability screen")
print(fmt.to_string())
''')

code(r'''
verdict = screen.iloc[0]["verdict"]
print(f"Verdict for {CONFIG['generic_name']}: {verdict}\n")

if verdict == "NOT IN DATA":
    raise ValueError(
        f"'{CONFIG['generic_name']}' does not appear in the {CONFIG['year']} file at all. "
        "Check the spelling against the Gnrc_Name column, or try match_mode='contains'.")
if verdict == "TOO SPARSE":
    print("WARNING: too few states or too little volume for a credible geographic model.\n"
          "This is almost always a Part B drug: administered in hospitals and clinics,\n"
          "so Part D barely sees it. You have three honest options:\n"
          "  1. Pick a retail-dispensed drug instead.\n"
          "  2. Build demand from disease incidence and population instead of claims.\n"
          "  3. Keep the drug, and use population share as the demand proxy, stating\n"
          "     clearly in your report that claims data was unavailable.\n"
          "Do NOT proceed with a 10-state extract and present it as national demand.")
elif verdict == "MARGINAL":
    print("CAUTION: some states are missing, most likely CMS suppression of small counts.\n"
          "Report how much of the national total your states actually cover.")

matched = select_drug(raw, CONFIG["generic_name"], CONFIG["match_mode"])
print(f"\nYour settings match {matched['Gnrc_Name'].nunique()} generic name(s):")
for name, count in matched["Gnrc_Name"].value_counts().items():
    print(f"  {name}   ({count} rows)")
print(f"\nand {matched['Brnd_Name'].nunique()} brand name(s), e.g. "
      f"{', '.join(sorted(matched['Brnd_Name'].dropna().unique())[:6])}")
''')

md(r"""
## 4. Extract state-level demand and prove the extraction is right

CMS publishes a `National` row alongside the `State` rows. Summing the states and
comparing against that national row is a free correctness check, and it is the kind of
evidence your midterm report should contain. If the two do not agree to within a percent
or so, something is wrong with your filter.

Small differences are expected: CMS suppresses counts below a threshold to protect
patient privacy, so a little volume goes missing at state level.

The `Prscrbr_Geo_Desc` column contains 61 values, not 50. It includes DC, Puerto Rico,
territories, `Armed Forces Europe`, `Foreign Country` and `Unknown`. We keep the 50
states plus DC and report what we dropped.
""")

code(r'''
STATE_CENTROIDS = {
    "Alabama": (32.79, -86.83), "Alaska": (63.59, -152.49), "Arizona": (34.29, -111.66),
    "Arkansas": (34.90, -92.44), "California": (37.18, -119.47), "Colorado": (39.00, -105.55),
    "Connecticut": (41.62, -72.73), "Delaware": (38.99, -75.51),
    "District of Columbia": (38.90, -77.02), "Florida": (28.63, -82.45),
    "Georgia": (32.65, -83.44), "Hawaii": (20.29, -156.37), "Idaho": (44.35, -114.61),
    "Illinois": (40.04, -89.20), "Indiana": (39.89, -86.28), "Iowa": (42.07, -93.50),
    "Kansas": (38.49, -98.38), "Kentucky": (37.53, -85.29), "Louisiana": (31.07, -91.96),
    "Maine": (45.37, -69.24), "Maryland": (39.06, -76.80), "Massachusetts": (42.26, -71.81),
    "Michigan": (44.35, -85.41), "Minnesota": (46.28, -94.31), "Mississippi": (32.74, -89.66),
    "Missouri": (38.36, -92.48), "Montana": (47.05, -109.63), "Nebraska": (41.53, -99.81),
    "Nevada": (39.36, -116.63), "New Hampshire": (43.68, -71.58),
    "New Jersey": (40.19, -74.67), "New Mexico": (34.41, -106.11), "New York": (42.95, -75.53),
    "North Carolina": (35.54, -79.36), "North Dakota": (47.45, -100.47),
    "Ohio": (40.29, -82.79), "Oklahoma": (35.59, -97.49), "Oregon": (43.94, -120.56),
    "Pennsylvania": (40.88, -77.80), "Rhode Island": (41.68, -71.56),
    "South Carolina": (33.92, -80.90), "South Dakota": (44.44, -100.23),
    "Tennessee": (35.86, -86.35), "Texas": (31.49, -99.37), "Utah": (39.31, -111.67),
    "Vermont": (44.07, -72.67), "Virginia": (37.52, -78.85), "Washington": (47.38, -120.45),
    "West Virginia": (38.64, -80.62), "Wisconsin": (44.64, -89.99), "Wyoming": (43.00, -107.55),
}
NON_CONTIGUOUS = {"Alaska", "Hawaii"}


def state_demand(df, cfg):
    """State-level 30-day fills for the configured drug, aggregated over brands."""
    sub = select_drug(df, cfg["generic_name"], cfg["match_mode"])
    states = sub[sub["Prscrbr_Geo_Lvl"] == "State"]
    national_total = sub[sub["Prscrbr_Geo_Lvl"] == "National"]["Tot_30day_Fills"].sum()

    grouped = (states.groupby("Prscrbr_Geo_Desc", as_index=False)
                     .agg(fills=("Tot_30day_Fills", "sum"),
                          claims=("Tot_Clms", "sum"),
                          drug_cost=("Tot_Drug_Cst", "sum")))

    known = grouped[grouped["Prscrbr_Geo_Desc"].isin(STATE_CENTROIDS)].copy()
    dropped = grouped[~grouped["Prscrbr_Geo_Desc"].isin(STATE_CENTROIDS)]

    known["lat"] = known["Prscrbr_Geo_Desc"].map(lambda s: STATE_CENTROIDS[s][0])
    known["lon"] = known["Prscrbr_Geo_Desc"].map(lambda s: STATE_CENTROIDS[s][1])

    excluded = pd.DataFrame()
    if cfg["exclude_non_contiguous"]:
        excluded = known[known["Prscrbr_Geo_Desc"].isin(NON_CONTIGUOUS)]
        known = known[~known["Prscrbr_Geo_Desc"].isin(NON_CONTIGUOUS)]

    return (known.sort_values("fills", ascending=False).reset_index(drop=True),
            national_total, dropped, excluded)


states_df, national_fills, dropped, excluded = state_demand(raw, CONFIG)

print(f"{CONFIG['generic_name']}, {CONFIG['year']}\n")
print(f"National row, 30-day fills          : {national_fills:>14,.0f}")
print(f"Sum over all reported states         : "
      f"{states_df['fills'].sum() + excluded['fills'].sum() + dropped['fills'].sum():>14,.0f}")
print(f"Reconciliation                       : "
      f"{(states_df['fills'].sum() + excluded['fills'].sum() + dropped['fills'].sum()) / national_fills:>14.2%}"
      "   <- should be close to 100%")
print()
print(f"Kept {len(states_df)} contiguous states + DC : {states_df['fills'].sum():>14,.0f} fills "
      f"({states_df['fills'].sum() / national_fills:.1%} of national)")
if len(excluded):
    print(f"Excluded as non-contiguous           : {excluded['fills'].sum():>14,.0f} fills "
          f"({excluded['fills'].sum() / national_fills:.1%})  "
          f"[{', '.join(excluded['Prscrbr_Geo_Desc'])}]")
if len(dropped):
    print(f"Dropped, not a state or DC           : {dropped['fills'].sum():>14,.0f} fills "
          f"({dropped['fills'].sum() / national_fills:.1%})")
    print(f"  {', '.join(sorted(dropped['Prscrbr_Geo_Desc']))}")
''')

md(r"""
## 5. From prescriptions to kilograms of API

A manufacturing model cannot use "fills". Convert with

$$\text{API mass (kg/yr)} = \frac{\text{fills} \times \text{days per fill}
\times \text{mg per day}}{10^6}$$

The `mg_per_day` figure is a real assumption about the dosing regimen and it scales your
entire answer linearly. Cite its source, and if the drug has several common regimens,
say which you chose and test the other in your sensitivity analysis.
""")

code(r'''
def add_api_mass(df, cfg):
    out = df.copy()
    kg_per_year = (out["fills"] * cfg["days_per_fill"] * cfg["mg_per_day"] / 1e6
                   * cfg["demand_scale_factor"])
    out["api_kg_year"] = kg_per_year
    out["api_kg_month"] = kg_per_year / 12.0
    out["share"] = out["fills"] / out["fills"].sum()
    return out


states_df = add_api_mass(states_df, CONFIG)

total_kg = states_df["api_kg_year"].sum()
print(f"Assumptions: {CONFIG['mg_per_day']:.0f} mg/day, "
      f"{CONFIG['days_per_fill']:.0f} days per fill, "
      f"scale factor {CONFIG['demand_scale_factor']:.2f}\n")
print(f"Total API required : {total_kg:,.0f} kg/year  ({total_kg / 12:,.0f} kg/month)")
print(f"Metric tonnes      : {total_kg / 1000:,.1f} t/year")
print(f"Mean per state     : {states_df['api_kg_year'].mean():,.0f} kg/year")
print()
top = states_df.head(10)[["Prscrbr_Geo_Desc", "fills", "api_kg_year", "share"]].copy()
top.columns = ["State", "30-day fills", "API kg/year", "Share of demand"]
top["30-day fills"] = top["30-day fills"].map("{:,.0f}".format)
top["API kg/year"] = top["API kg/year"].map("{:,.0f}".format)
top["Share of demand"] = top["Share of demand"].map("{:.1%}".format)
print("Ten largest demand states")
print(top.to_string(index=False))
print()
print(f"The top 10 states account for {states_df.head(10)['share'].sum():.1%} of demand, "
      f"the top 20 for {states_df.head(20)['share'].sum():.1%}.")
print("Concentration matters: the more concentrated demand is, the fewer plants you need.")
''')

md(r"""
## 6. Aggregating states into demand regions

Fifty-one demand points make the optimization slower without making the answer better.
Standard practice in supply-chain design is to aggregate demand into a smaller number of
regions placed at demand-weighted centroids.

We use **demand-weighted k-means on latitude and longitude**: states are grouped with
their nearest region centre, and each centre moves to the demand-weighted average
position of its members, repeated until nothing changes. Seeding from the highest-demand
states makes it deterministic, so you get the same regions every run.

Aggregation is a real modelling choice with a real cost. It moves demand away from where
it actually is, which slightly understates true delivery distances. Try
`n_demand_regions = 51` (no aggregation) once and see how much your answer moves.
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


def cluster_states(df, k, max_iter=100):
    """Demand-weighted k-means on state centroids. Deterministic."""
    lat = df["lat"].to_numpy(float)
    lon = df["lon"].to_numpy(float)
    w = df["api_kg_month"].to_numpy(float)
    k = min(k, len(df))

    # Seed at the k highest-demand states, which makes the result reproducible.
    seed_idx = np.argsort(-w)[:k]
    clat, clon = lat[seed_idx].copy(), lon[seed_idx].copy()

    labels = np.zeros(len(df), dtype=int)
    for _ in range(max_iter):
        labels = np.argmin(haversine_matrix(lat, lon, clat, clon), axis=1)
        moved = False
        for j in range(k):
            members = labels == j
            if not members.any():
                continue
            wj = w[members]
            new_lat = float(np.average(lat[members], weights=wj))
            new_lon = float(np.average(lon[members], weights=wj))
            if abs(new_lat - clat[j]) > 1e-9 or abs(new_lon - clon[j]) > 1e-9:
                moved = True
            clat[j], clon[j] = new_lat, new_lon
        if not moved:
            break

    out = df.copy()
    out["region_id"] = labels
    regions = (out.groupby("region_id")
                  .apply(lambda g: pd.Series({
                      "lat": np.average(g["lat"], weights=g["api_kg_month"]),
                      "lon": np.average(g["lon"], weights=g["api_kg_month"]),
                      "api_kg_month": g["api_kg_month"].sum(),
                      "fills": g["fills"].sum(),
                      "n_states": len(g),
                      "states": ", ".join(g.sort_values("api_kg_month", ascending=False)
                                           ["Prscrbr_Geo_Desc"]),
                  }), include_groups=False)
                  .reset_index())
    regions = regions.sort_values("api_kg_month", ascending=False).reset_index(drop=True)
    regions["region_id"] = regions.index
    regions["share"] = regions["api_kg_month"] / regions["api_kg_month"].sum()
    return regions, out


regions, states_labelled = cluster_states(states_df, CONFIG["n_demand_regions"])

print(f"Aggregated {len(states_df)} states into {len(regions)} demand regions\n")
show = regions[["region_id", "lat", "lon", "api_kg_month", "n_states", "share"]].copy()
show["lat"] = show["lat"].round(2)
show["lon"] = show["lon"].round(2)
show["api_kg_month"] = show["api_kg_month"].map("{:,.0f}".format)
show["share"] = show["share"].map("{:.1%}".format)
print(show.to_string(index=False))

# How much distance error did aggregation introduce? Every state's demand is now
# modelled as if it sat at its region centre instead of its own centroid.
state_to_region = haversine_matrix(states_labelled["lat"], states_labelled["lon"],
                                   regions["lat"], regions["lon"])
displacement = state_to_region.min(axis=1)
weights = states_labelled["api_kg_month"].to_numpy(float)
print(f"\nDemand-weighted mean displacement from aggregation: "
      f"{np.average(displacement, weights=weights):.0f} km "
      f"(worst state {displacement.max():.0f} km)")
print("That is the distance error you accepted by aggregating. Report it.")
''')

code(r'''
USPS = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI",
    "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
    "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY",
}


def plot_demand_geography(states_df, regions, cfg):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4), sharex=True, sharey=True)

    s = states_df["api_kg_month"].to_numpy()
    ax1.scatter(states_df["lon"], states_df["lat"], s=25 + 1400 * s / s.max(),
                alpha=0.55, color="#1f6f8b", edgecolor="white", linewidth=0.6)
    for _, row in states_df.head(8).iterrows():
        ax1.annotate(USPS.get(row["Prscrbr_Geo_Desc"], ""), (row["lon"], row["lat"]),
                     fontsize=8, ha="center", va="center", color="white",
                     fontweight="bold")
    ax1.set_title(f"{len(states_df)} states — marker area is API demand")
    ax1.set_xlabel("Longitude (deg)")
    ax1.set_ylabel("Latitude (deg)")

    r = regions["api_kg_month"].to_numpy()
    ax2.scatter(states_df["lon"], states_df["lat"], s=12, color="#b0c4cc",
                alpha=0.7, zorder=2, label="state centroid")
    ax2.scatter(regions["lon"], regions["lat"], s=40 + 1400 * r / r.max(),
                alpha=0.6, color="#c1440e", edgecolor="white", linewidth=0.7,
                zorder=3, label="demand region")
    ax2.set_title(f"Aggregated to {len(regions)} demand regions")
    ax2.set_xlabel("Longitude (deg)")
    ax2.legend(loc="lower left", fontsize=8, framealpha=0.9)

    fig.suptitle(f"{cfg['generic_name']} demand geography, {cfg['year']} "
                 f"(Medicare Part D, 30-day fills converted to kg API/month)",
                 y=1.02, fontsize=10.5)
    fig.tight_layout()
    return fig


_ = plot_demand_geography(states_df, regions, CONFIG)
plt.show()


def plot_top_states(states_df, cfg, n=15):
    top = states_df.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.barh(top["Prscrbr_Geo_Desc"], top["api_kg_year"] / 1000.0,
                   color="#1f6f8b", edgecolor="white")
    ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xlabel("API required (metric tonnes per year)")
    ax.set_ylabel("State")
    ax.set_title(f"{cfg['generic_name']}: {n} largest states by API demand, {cfg['year']}\n"
                 f"assuming {cfg['mg_per_day']:.0f} mg/day over "
                 f"{cfg['days_per_fill']:.0f}-day fills",
                 fontsize=10)
    ax.set_xlim(0, top["api_kg_year"].max() / 1000.0 * 1.15)
    fig.tight_layout()
    return fig


_ = plot_top_states(states_df, CONFIG)
plt.show()
''')

md(r"""
## 7. Multi-year trend — is demand growing, shrinking, or shocked?

Eleven years of files are available. The national trend tells you whether your single-year
snapshot is representative, and shortage years often show up as visible dips. This is
also where you would get the year-to-year variability if you later add uncertainty to the
model.
""")

code(r'''
def national_trend(cfg, years=None):
    years = years or [int(p.stem[-4:]) for p in available]
    rows = []
    for year in sorted(years):
        try:
            df = load_year(year)
        except FileNotFoundError:
            continue
        sub = select_drug(df, cfg["generic_name"], cfg["match_mode"])
        nat = sub[sub["Prscrbr_Geo_Lvl"] == "National"]
        if not len(nat):
            continue
        rows.append({"year": year,
                     "fills": nat["Tot_30day_Fills"].sum(),
                     "claims": nat["Tot_Clms"].sum(),
                     "cost": nat["Tot_Drug_Cst"].sum()})
    return pd.DataFrame(rows)


trend = national_trend(CONFIG)
trend["api_t_year"] = (trend["fills"] * CONFIG["days_per_fill"]
                       * CONFIG["mg_per_day"] / 1e6 / 1000.0)
trend["yoy"] = trend["fills"].pct_change()

print(f"National {CONFIG['generic_name']} demand by year\n")
show = trend[["year", "fills", "api_t_year", "yoy"]].copy()
show["fills"] = show["fills"].map("{:,.0f}".format)
show["api_t_year"] = show["api_t_year"].map("{:,.1f}".format)
show["yoy"] = show["yoy"].map(lambda v: "" if pd.isna(v) else f"{v:+.1%}")
show.columns = ["Year", "30-day fills", "API t/yr", "Change"]
print(show.to_string(index=False))
print(f"\nYear-on-year volatility (std dev of change): {trend['yoy'].std():.1%}")
print("Use this if you later add demand uncertainty to the model.")
print(f"\nNote: this table is the NATIONAL row, so it is slightly larger than the "
      f"{total_kg / 1000:,.1f} t/yr in Section 5,\nwhich covers only the contiguous "
      f"states plus DC that the model actually serves.")

fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.plot(trend["year"], trend["api_t_year"], marker="o", color="#1f6f8b", lw=1.8)
ax.set_xlabel("Year")
ax.set_ylabel("API required (metric tonnes per year)")
ax.set_title(f"{CONFIG['generic_name']}: national Medicare Part D demand, "
             f"{trend['year'].min()}\u2013{trend['year'].max()}\n"
             f"converted at {CONFIG['mg_per_day']:.0f} mg/day", fontsize=10)
ax.set_ylim(0, trend["api_t_year"].max() * 1.15)
fig.tight_layout()
plt.show()
''')

md(r"""
## 8. Write the demand file for the optimization model

The next notebook reads this CSV. Keeping the interface a small, human-readable file
means you can inspect it, edit it by hand, or replace it entirely with demand from a
different source without touching the model.
""")

code(r'''
out = regions[["region_id", "lat", "lon", "api_kg_month", "fills", "n_states",
               "share", "states"]].copy()
out = out.rename(columns={"api_kg_month": "demand_per_period"})
out.insert(1, "region_name", ["R" + str(i).zfill(2) for i in out["region_id"]])

meta = {
    "drug": CONFIG["generic_name"],
    "year": CONFIG["year"],
    "match_mode": CONFIG["match_mode"],
    "mg_per_day": CONFIG["mg_per_day"],
    "days_per_fill": CONFIG["days_per_fill"],
    "demand_scale_factor": CONFIG["demand_scale_factor"],
    "units": "kg API per month",
    "source": f"CMS Medicare Part D Prescribers by Geography and Drug, {CONFIG['year']}",
}
header = "# " + " | ".join(f"{k}={v}" for k, v in meta.items()) + "\n"

with open(CONFIG["output_csv"], "w", encoding="utf-8", newline="") as f:
    f.write(header)
    out.to_csv(f, index=False)

print(f"Wrote {CONFIG['output_csv']}\n")
print(header.strip())
print()
print(out[["region_name", "lat", "lon", "demand_per_period", "n_states", "share"]]
      .round(2).to_string(index=False))
print()
print(f"Total demand: {out['demand_per_period'].sum():,.0f} kg API per month")
print(f"\nNext: open 02_network_design_core.ipynb. It will pick this file up "
      f"automatically.")
''')

md(r"""
## 9. What to write in your report

Your midterm needs to show that you understand what this data can and cannot tell you.
Address all of these explicitly.

**Coverage.** What fraction of the national total did your state extract recover, and
where did the rest go? Name CMS suppression as the reason if that is the reason.

**Population.** Part D beneficiaries are mostly over 65. Is your drug's real patient
population older, younger, or similar? Amoxicillin is heavily paediatric, so Medicare
data systematically misrepresents its geography. What direction does that bias push your
answer, and by roughly how much?

**Scaling.** If you set `demand_scale_factor` above 1.0, justify it. Medicare Part D
enrolment is roughly 50 million against a US population near 340 million, but the
per-person prescribing rate is far higher in the over-65 group, so the correct factor is
not simply 6.8. State your reasoning and treat it as a sensitivity parameter.

**Dose.** `mg_per_day` scales your entire result linearly. Where did the number come
from, and what happens to your conclusion under the other common regimen?

**Geography.** State centroids are a coarse approximation: California's demand is not at
its geographic centre, it is in Los Angeles and the Bay Area. How much does that matter
for a facility-location answer? Aggregation added a measured displacement, reported in
Section 6 — quote it.

**Time.** Demand is treated as constant month to month here. Real antibiotic demand is
strongly seasonal. If seasonality matters for your drug, say so and consider adding it.

**What you would need instead.** If you had a free choice of data, what would you ask
for? Naming the right dataset you could not get is a legitimate and valuable finding.
""")

nb["cells"] = C
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})

with open("01_demand_from_data.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"wrote 01_demand_from_data.ipynb  ({len(C)} cells)")
