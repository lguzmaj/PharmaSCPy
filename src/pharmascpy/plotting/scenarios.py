"""Figures for the Monte Carlo demand sampling and scenario discretisation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from pharmascpy.scenarios import (
    MonteCarloDemand,
    ScenarioCountRecommendation,
    ScenarioSet,
    discretize_uniform,
)

PASTEL_BLUE = "#A7C7E7"
PASTEL_PINK = "#FFB3BA"
PASTEL_GREEN = "#A8D5BA"
EDGE_GRAY = "#7F7F7F"


def plot_variance_error(
    rec: ScenarioCountRecommendation, mc: MonteCarloDemand | None = None, scale: float = 1e6
) -> Figure:
    """Variance-approximation error versus scenario count, plus the chosen discretisation."""
    ncols = 2 if mc is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5))
    axes = np.atleast_1d(axes)
    t = rec.table
    ax = axes[0]
    ax.plot(
        t["k"],
        t["variance_error_pct"],
        marker="o",
        color=PASTEL_BLUE,
        markerfacecolor=PASTEL_BLUE,
        markeredgecolor=EDGE_GRAY,
        linewidth=2.5,
        markersize=8,
        label="Variance error (%)",
    )
    ax.axhline(
        rec.threshold_pct,
        color=PASTEL_PINK,
        linestyle="--",
        linewidth=2,
        label=f"Threshold ({rec.threshold_pct:g}%)",
    )
    ax.axvline(rec.k, color=PASTEL_GREEN, linewidth=2.5, alpha=0.9, label=f"Selected K={rec.k}")
    sel = t.loc[t["selected"]].iloc[0]
    ax.plot(
        sel["k"],
        sel["variance_error_pct"],
        marker="*",
        color="green",
        markeredgecolor="black",
        markersize=15,
        zorder=5,
    )
    ax.set_xlabel("Number of scenarios", fontsize=13)
    ax.set_ylabel("Variance error (%)", fontsize=13)
    ax.set_title(
        "Variance approximation error vs number of scenarios", fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    if mc is not None:
        ax2 = axes[1]
        ax2.hist(
            mc.samples / scale,
            bins=60,
            density=True,
            alpha=0.5,
            color=PASTEL_BLUE,
            edgecolor=EDGE_GRAY,
            linewidth=0.3,
            label="MC distribution",
        )
        for b in discretize_uniform(mc.samples, rec.k):
            ax2.axvline(b["value"] / scale, color=PASTEL_PINK, linewidth=2, alpha=0.9)
        ax2.set_title(
            f"MC distribution vs K={rec.k} equal-probability bins", fontsize=13, fontweight="bold"
        )
        ax2.set_xlabel(f"Demand (x{scale:g})", fontsize=13)
        ax2.set_ylabel("Density", fontsize=13)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_scenario_summary(scen: ScenarioSet) -> Figure:
    """Probabilities and demand multipliers of each scenario."""
    labels = [f"{s.label}\n{s.name}" if s.name else s.label for s in scen]
    probs = [s.probability for s in scen]
    mults = [s.demand_multiplier for s in scen]
    colors = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(scen)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bars = axes[0].bar(labels, probs, color=colors, edgecolor="black", linewidth=0.8)
    for bar, p in zip(bars, probs, strict=True):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{p:.1%}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )
    axes[0].set_ylabel("Probability", fontsize=13)
    axes[0].set_title("Scenario probabilities", fontsize=13, fontweight="bold")
    axes[0].set_ylim(0, max(probs) * 1.25)
    axes[0].grid(axis="y", alpha=0.3)
    bars = axes[1].bar(labels, mults, color=colors, edgecolor="black", linewidth=0.8)
    for bar, mlt in zip(bars, mults, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{mlt:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )
    axes[1].axhline(
        1.0, color="black", linestyle="--", linewidth=1, alpha=0.5, label="Baseline (1.0)"
    )
    axes[1].set_ylabel("Demand multiplier", fontsize=13)
    axes[1].set_title("Demand multipliers by scenario", fontsize=13, fontweight="bold")
    axes[1].set_ylim(0, max(mults) * 1.2)
    axes[1].legend(fontsize=11)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_scenario_distribution(
    mc: MonteCarloDemand, scen: ScenarioSet, scale: float = 1e6
) -> Figure:
    """Monte Carlo histogram with each scenario's region and representative demand."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(scen)))
    ax.hist(
        mc.samples / scale,
        bins=80,
        color="lightgray",
        edgecolor="gray",
        linewidth=0.3,
        alpha=0.5,
        density=True,
        label="MC samples",
    )
    for idx, s in enumerate(scen):
        if s.demand_range is not None:
            lo, hi = s.demand_range
            vals = mc.samples[(mc.samples >= lo) & (mc.samples <= hi)]
            if vals.size:
                ax.hist(
                    vals / scale,
                    bins=40,
                    color=colors[idx],
                    edgecolor="none",
                    alpha=0.6,
                    density=True,
                )
        rep = (
            s.representative_demand
            if s.representative_demand is not None
            else s.demand_multiplier * mc.baseline
        ) / scale
        ax.axvline(rep, color=colors[idx], linewidth=2.0)
        ax.text(
            rep,
            ax.get_ylim()[1] * (0.92 - idx * 0.08),
            s.label,
            color=colors[idx],
            fontweight="bold",
            fontsize=9,
            ha="center",
            bbox=dict(
                boxstyle="round,pad=0.2", facecolor="white", edgecolor=colors[idx], alpha=0.8
            ),
        )
    ax.set_xlabel(f"Demand (x{scale:g})", fontsize=13)
    ax.set_ylabel("Density", fontsize=13)
    ax.set_title("MC demand distribution with scenario regions", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig
