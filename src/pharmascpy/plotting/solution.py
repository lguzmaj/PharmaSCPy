"""Figures describing a solved design: module locations and demand service."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from pharmascpy.results import SolveResult


def plot_module_locations(result: SolveResult, scenarios: list[str] | None = None) -> Figure:
    """Where each synthesis module is in every period, one panel per scenario.

    Cell text is the location; cell colour is the API produced there in that
    period (kg), so idle modules show up as light cells.
    """
    loc = result.module_locations
    prod = result.production[result.production["echelon"] == "synthesis"]
    scenarios = scenarios or result.scenarios.labels
    modules = sorted(loc["module"].unique())
    periods = sorted(loc["period"].unique())
    n = len(scenarios)
    fig, axes = plt.subplots(
        1, n, figsize=(2.2 + 1.1 * len(periods) * n, 1.0 + 0.7 * len(modules)), squeeze=False
    )
    vmax = float(prod["quantity_kg"].max()) if len(prod) else 1.0
    for ax, sc in zip(axes[0], scenarios, strict=True):
        grid = np.zeros((len(modules), len(periods)))
        for i, mod in enumerate(modules):
            for j, t in enumerate(periods):
                q = prod[(prod.scenario == sc) & (prod.node == mod) & (prod.period == t)][
                    "quantity_kg"
                ].sum()
                grid[i, j] = q
                where = loc[(loc.scenario == sc) & (loc.module == mod) & (loc.period == t)][
                    "location"
                ]
                ax.text(
                    j,
                    i,
                    where.iloc[0] if len(where) else "-",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color="black" if q < 0.6 * vmax else "white",
                )
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(periods)))
        ax.set_xticklabels(periods)
        ax.set_yticks(range(len(modules)))
        ax.set_yticklabels(modules)
        ax.set_xlabel("period")
        name = result.scenarios[sc].name
        ax.set_title(
            f"{sc}" + (f" ({name}, p={result.scenarios[sc].probability:.2f})" if name else ""),
            fontsize=10,
        )
    fig.suptitle(
        f"{result.case_name} / {result.strategy}: module location and API production", fontsize=11
    )
    fig.tight_layout()
    return fig


def plot_service(result: SolveResult, scenario: str | None = None) -> Figure:
    """Demand versus delivery per period, aggregated over distribution centers."""
    sv = result.service
    scenarios = [scenario] if scenario else result.scenarios.labels
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(scenarios)))
    for c, sc in zip(colors, scenarios, strict=True):
        sub = (
            sv[sv.scenario == sc]
            .groupby("period")[["demand_kg", "delivered_kg", "shortage_kg"]]
            .sum()
        )
        ax.plot(
            sub.index, sub["demand_kg"], color=c, linestyle="--", marker="o", label=f"{sc} demand"
        )
        ax.plot(
            sub.index,
            sub["delivered_kg"],
            color=c,
            linestyle="-",
            marker="s",
            label=f"{sc} delivered",
        )
    ax.set_xlabel("period")
    ax.set_ylabel("kg")
    ax.set_title(f"{result.case_name} / {result.strategy}: demand vs delivery")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig
