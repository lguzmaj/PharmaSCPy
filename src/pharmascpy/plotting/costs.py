"""Cost comparison figures (port of the ``psc_cost_comparison`` notebook)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from pharmascpy.results import LEGACY_JSON_CATEGORIES, SolveResult

DEFAULT_COLORS = ("#5B4FC4", "#1B7A5A", "#E0622E", "#8C8C8C", "#C49A00")
_MONEY_M = FuncFormatter(lambda v, p: f"${v:.0f}M")


def cost_table(
    results: Mapping[str, SolveResult | Mapping[str, Any]],
    categories: Sequence[str] = LEGACY_JSON_CATEGORIES,
) -> pd.DataFrame:
    """Expected cost per category (rows) for each labelled result (columns), in dollars.

    Accepts :class:`SolveResult` objects or the dictionaries read from the
    legacy ``cost_breakdown_*.json`` files.
    """
    data: dict[str, list[float]] = {}
    for label, r in results.items():
        costs = r.expected_costs if isinstance(r, SolveResult) else r["costs"]
        data[label] = [float(costs.get(c, 0.0)) for c in categories]
    df = pd.DataFrame(data, index=list(categories))
    df.index.name = "category"
    return df


def plot_total_cost(
    results: Mapping[str, SolveResult | Mapping[str, Any]],
    colors: Sequence[str] = DEFAULT_COLORS,
    ylabel: str = "Total operational cost ($ millions)",
    ax: plt.Axes | None = None,
) -> Figure:
    """Bars of total expected operational cost with step-wise percentage reductions.

    The reduction bracket between consecutive bars reads left to right, so
    order the mapping from the reference design to the alternative designs.
    """
    table = cost_table(results)
    labels = list(table.columns)
    totals = table.sum(axis=0).to_numpy() / 1e6
    if ax is None:
        fig, ax = plt.subplots(figsize=(1.6 + 1.9 * len(labels), 5.4))
    else:
        fig = ax.figure
    x = np.arange(len(labels))
    cols = [colors[i % len(colors)] for i in range(len(labels))]
    ax.bar(x, totals, width=0.62, color=cols, zorder=3)
    top = float(totals.max())
    for xi, t in zip(x, totals, strict=True):
        ax.text(
            xi,
            t + top * 0.015,
            f"${t:.1f}M",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )
    ax.set_ylim(0, top * 1.34)

    def bracket(i: int, j: int, y: float) -> None:
        pct = (totals[i] - totals[j]) / totals[i] * 100 if totals[i] else 0.0
        off = 0.12
        xi, xj = i + off, j - off
        color = cols[j]
        ax.plot([xi, xj], [y, y], color=color, lw=1.5, zorder=4, solid_capstyle="round")
        for k, xk in ((i, xi), (j, xj)):
            ax.annotate(
                "",
                xy=(xk, totals[k] + top * 0.085),
                xytext=(xk, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, shrinkA=0, shrinkB=0),
            )
        sign = "−" if pct >= 0 else "+"
        ax.text(
            (xi + xj) / 2,
            y + top * 0.018,
            f"{sign}{abs(pct):.1f}%",
            ha="center",
            va="bottom",
            color=color,
            fontsize=12,
            fontweight="bold",
        )

    for i in range(len(labels) - 1):
        bracket(i, i + 1, max(totals[i], totals[i + 1]) + top * (0.14 if i % 2 == 0 else 0.11))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.yaxis.set_major_formatter(_MONEY_M)
    ax.grid(axis="y", color="0.85", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_cost_breakdown(
    results: Mapping[str, SolveResult | Mapping[str, Any]],
    categories: Sequence[str] = LEGACY_JSON_CATEGORIES,
    colors: Sequence[str] = DEFAULT_COLORS,
    ax: plt.Axes | None = None,
) -> Figure:
    """Grouped horizontal bars of expected cost by category for each result."""
    table = cost_table(results, categories) / 1e6
    labels = list(table.columns)
    n = len(labels)
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, 0.55 * len(categories) + 1.5))
    else:
        fig = ax.figure
    y = np.arange(len(categories))
    h = 0.8 / n
    for k, label in enumerate(labels):
        offset = (n - 1) / 2 - k
        ax.barh(
            y + offset * h,
            table[label].to_numpy(),
            height=h,
            color=colors[k % len(colors)],
            label=label,
            zorder=3,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(list(categories), fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Cost ($M)", fontsize=11)
    ax.xaxis.set_major_formatter(_MONEY_M)
    ax.grid(axis="x", color="0.88", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    fig.tight_layout()
    return fig
