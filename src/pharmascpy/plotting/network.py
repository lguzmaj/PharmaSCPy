"""Geographic view of a case and, optionally, of a solved design."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from pharmascpy.case import DISTRIBUTION, SUPPLIER, SYNTHESIS, TABLETING, WAREHOUSE, CaseStudy
from pharmascpy.results import SolveResult

ECHELON_STYLE = {
    SUPPLIER: ("#1f77b4", "s", "supplier"),
    SYNTHESIS: ("#d62728", "^", "synthesis module"),
    TABLETING: ("#2ca02c", "D", "tableting"),
    WAREHOUSE: ("#9467bd", "h", "warehouse"),
    DISTRIBUTION: ("#ff7f0e", "o", "distribution center"),
}


def plot_network(
    case: CaseStudy,
    result: SolveResult | None = None,
    scenario: str | None = None,
    period: int | None = None,
    show_candidates: bool = True,
    ax: plt.Axes | None = None,
) -> Figure:
    """Nodes on a lon/lat plane with the allowed edges, or the used flows of a solution.

    With ``result`` the mobile modules are drawn at their solved location for
    the given scenario and period (defaults: first scenario, first period),
    inactive nodes are greyed out and edge width scales with the shipped
    quantity.  Uses cartopy for a basemap when it is installed.
    """
    net = case.network
    coords = net.coordinates
    ech = net.echelon
    if ax is None:
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature

            fig = plt.figure(figsize=(10, 7))
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.4, edgecolor="0.6")
            ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.5)
            lons = [c[1] for c in coords.values()]
            lats = [c[0] for c in coords.values()]
            ax.set_extent([min(lons) - 1.5, max(lons) + 1.5, min(lats) - 1.0, max(lats) + 1.0])
        except Exception:  # cartopy missing or no map data
            fig, ax = plt.subplots(figsize=(9, 7))
            ax.set_xlabel("longitude")
            ax.set_ylabel("latitude")
            ax.grid(alpha=0.3)
    else:
        fig = ax.figure

    scenario = scenario or (result.scenarios.labels[0] if result else None)
    period = period or 1
    active = set(result.active_nodes) if result else set(net.nodes)

    # Where is every node right now?
    position = {n: coords[n] for n in net.nodes}
    for m in net.synthesis_sites:
        loc = net.initial_module_location[m]
        if result is not None:
            row = result.module_locations.query(
                "scenario == @scenario and module == @m and period == @period"
            )
            if len(row):
                loc = row["location"].iloc[0]
        position[m] = coords[loc]

    # Edges
    if result is None:
        for a, b in net.edges:
            ax.plot(
                [position[a][1], position[b][1]],
                [position[a][0], position[b][0]],
                color="0.75",
                lw=0.6,
                zorder=1,
            )
    else:
        fl = result.flows.query("scenario == @scenario and period == @period")
        qmax = float(fl["quantity_kg"].max()) if len(fl) else 1.0
        for _, r in fl.iterrows():
            a, b = r["source"], r["target"]
            ax.plot(
                [position[a][1], position[b][1]],
                [position[a][0], position[b][0]],
                color="0.3",
                lw=0.5 + 3.0 * r["quantity_kg"] / qmax,
                alpha=0.8,
                zorder=1,
            )

    if show_candidates:
        for loc in net.candidate_locations:
            lat, lon = coords[loc]
            ax.scatter(lon, lat, marker="x", color="0.5", s=40, zorder=2)
            ax.annotate(
                loc, (lon, lat), fontsize=7, color="0.4", xytext=(3, 3), textcoords="offset points"
            )

    for code, (color, marker, label) in ECHELON_STYLE.items():
        nodes = [n for n in net.nodes if ech[n] == code]
        if not nodes:
            continue
        for n in nodes:
            lat, lon = position[n]
            on = n in active
            ax.scatter(
                lon,
                lat,
                marker=marker,
                s=90,
                color=color if on else "white",
                edgecolor=color,
                linewidth=1.5,
                alpha=1.0 if on else 0.6,
                zorder=3,
            )
            ax.annotate(n, (lon, lat), fontsize=8, xytext=(4, 4), textcoords="offset points")
        ax.scatter([], [], marker=marker, color=color, label=label)
    ax.legend(loc="lower left", fontsize=8)
    title = (
        case.name
        if result is None
        else f"{case.name} / {result.strategy}  ({scenario}, period {period})"
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig
