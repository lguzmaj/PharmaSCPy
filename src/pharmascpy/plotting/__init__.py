"""Figures built from result tables and scenario objects (matplotlib only).

Every function returns the ``Figure`` it drew so callers decide whether to
show, save or embed it.  Nothing here touches a Pyomo model.
"""

from pharmascpy.plotting.costs import cost_table, plot_cost_breakdown, plot_total_cost
from pharmascpy.plotting.network import plot_network
from pharmascpy.plotting.scenarios import (
    plot_scenario_distribution,
    plot_scenario_summary,
    plot_variance_error,
)
from pharmascpy.plotting.solution import plot_module_locations, plot_service

__all__ = [
    "cost_table",
    "plot_cost_breakdown",
    "plot_module_locations",
    "plot_network",
    "plot_scenario_distribution",
    "plot_scenario_summary",
    "plot_service",
    "plot_total_cost",
    "plot_variance_error",
]
