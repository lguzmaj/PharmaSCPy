"""Solver front-end: one call, any supported MIP solver, a normalised outcome."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import pyomo.environ as pyo

from pharmascpy.case import CaseStudy, Strategy
from pharmascpy.model import Formulation, build_model
from pharmascpy.results import SolveResult, extract_results
from pharmascpy.scenarios import ScenarioSet

#: Aliases accepted for ``SolverSettings.solver``.
_ALIASES = {
    "highs": "highs",
    "appsi_highs": "highs",
    "gurobi": "gurobi",
    "gurobi_direct": "gurobi",
    "gurobi_persistent": "gurobi",
}


@dataclass
class SolverSettings:
    """Solver choice and the three options every MIP solver understands."""

    solver: str = "highs"
    time_limit: float | None = None  # seconds
    mip_gap: float | None = None  # relative, e.g. 0.03 for 3 %
    threads: int | None = None
    tee: bool = False
    #: Extra solver-native options passed through untouched.
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def backend(self) -> str:
        return _ALIASES.get(self.solver.lower(), self.solver)


@dataclass
class SolverOutcome:
    """What the solver reported, independent of the Pyomo interface used."""

    solver: str
    termination: str
    has_solution: bool
    objective: float | None
    bound: float | None
    wall_time: float

    @property
    def gap(self) -> float | None:
        if self.objective is None or self.bound is None or not math.isfinite(self.bound):
            return None
        if self.objective == 0:
            return None
        return abs(self.objective - self.bound) / abs(self.objective)

    @property
    def ok(self) -> bool:
        return self.has_solution


class NoSolutionError(RuntimeError):
    """The solver finished without a feasible solution."""


def solve_model(model: pyo.ConcreteModel, settings: SolverSettings | None = None) -> SolverOutcome:
    """Solve ``model`` in place and return a :class:`SolverOutcome`.

    The solution is loaded into the model whenever the solver found one, even
    if it stopped on the time limit.
    """
    settings = settings or SolverSettings()
    backend = settings.backend
    formulation = getattr(model, "formulation", Formulation.LINEAR)
    if backend == "highs" and formulation is Formulation.BILINEAR:
        raise ValueError(
            "HiGHS cannot solve the bilinear formulation; use formulation='linear' or solver='gurobi'"
        )

    t0 = time.perf_counter()
    if backend == "highs":
        outcome = _solve_highs(model, settings)
    elif backend == "gurobi":
        outcome = _solve_gurobi(model, settings)
    else:
        outcome = _solve_generic(model, settings)
    outcome.wall_time = time.perf_counter() - t0
    return outcome


def solve(
    case: CaseStudy,
    scenarios: ScenarioSet | None = None,
    strategy: Strategy | str = Strategy.FIXED,
    formulation: Formulation | str = Formulation.LINEAR,
    settings: SolverSettings | None = None,
) -> SolveResult:
    """Build, solve and extract results in one call.

    Raises :class:`NoSolutionError` if the solver returns without a feasible
    point, so callers never read an unsolved model by mistake.
    """
    scenarios = scenarios or ScenarioSet.deterministic()
    model = build_model(case, scenarios, strategy, formulation)
    outcome = solve_model(model, settings)
    if not outcome.has_solution:
        raise NoSolutionError(
            f"{outcome.solver} ended with '{outcome.termination}' and no feasible solution"
        )
    return extract_results(model, outcome)


# ----------------------------------------------------------------------------
# backends
# ----------------------------------------------------------------------------
def _solve_highs(model: pyo.ConcreteModel, s: SolverSettings) -> SolverOutcome:
    from pyomo.contrib.appsi.solvers.highs import Highs

    opt = Highs()
    if not opt.available():
        raise RuntimeError("HiGHS is not available; install 'highspy'")
    opt.config.stream_solver = s.tee
    opt.config.load_solution = False
    if s.time_limit is not None:
        opt.config.time_limit = float(s.time_limit)
        opt.highs_options["time_limit"] = float(s.time_limit)
    if s.mip_gap is not None:
        opt.config.mip_gap = float(s.mip_gap)
        opt.highs_options["mip_rel_gap"] = float(s.mip_gap)
    if s.threads is not None:
        opt.highs_options["threads"] = int(s.threads)
    opt.highs_options.update(s.options)

    res = opt.solve(model)
    obj = res.best_feasible_objective
    has_solution = obj is not None and math.isfinite(obj)
    if has_solution:
        res.solution_loader.load_vars()
        obj = float(pyo.value(model.total_cost))
    bound = res.best_objective_bound
    return SolverOutcome(
        solver="highs",
        termination=str(getattr(res.termination_condition, "name", res.termination_condition)),
        has_solution=has_solution,
        objective=obj if has_solution else None,
        bound=float(bound) if bound is not None else None,
        wall_time=0.0,
    )


def _solve_gurobi(model: pyo.ConcreteModel, s: SolverSettings) -> SolverOutcome:
    opt = pyo.SolverFactory("gurobi")
    if not opt.available(exception_flag=False):
        raise RuntimeError("Gurobi is not available; install 'gurobipy' and a licence")
    if s.time_limit is not None:
        opt.options["TimeLimit"] = float(s.time_limit)
    if s.mip_gap is not None:
        opt.options["MIPGap"] = float(s.mip_gap)
    if s.threads is not None:
        opt.options["Threads"] = int(s.threads)
    if getattr(model, "formulation", None) is Formulation.BILINEAR:
        opt.options.setdefault("NonConvex", 2)
    opt.options.update(s.options)
    return _classic_solve(opt, model, s, "gurobi")


def _solve_generic(model: pyo.ConcreteModel, s: SolverSettings) -> SolverOutcome:
    opt = pyo.SolverFactory(s.solver)
    if not opt.available(exception_flag=False):
        raise RuntimeError(f"solver {s.solver!r} is not available")
    # Best-effort mapping for the common open-source solvers; anything else via ``options``.
    name = s.solver.lower()
    if name == "cbc":
        if s.time_limit is not None:
            opt.options["seconds"] = float(s.time_limit)
        if s.mip_gap is not None:
            opt.options["ratioGap"] = float(s.mip_gap)
        if s.threads is not None:
            opt.options["threads"] = int(s.threads)
    elif name == "glpk":
        if s.time_limit is not None:
            opt.options["tmlim"] = int(s.time_limit)
        if s.mip_gap is not None:
            opt.options["mipgap"] = float(s.mip_gap)
    elif name.startswith("cplex"):
        if s.time_limit is not None:
            opt.options["timelimit"] = float(s.time_limit)
        if s.mip_gap is not None:
            opt.options["mip_tolerances_mipgap"] = float(s.mip_gap)
        if s.threads is not None:
            opt.options["threads"] = int(s.threads)
    opt.options.update(s.options)
    return _classic_solve(opt, model, s, name)


def _classic_solve(
    opt: Any, model: pyo.ConcreteModel, s: SolverSettings, name: str
) -> SolverOutcome:
    res = opt.solve(model, tee=s.tee, load_solutions=False)
    tc = res.solver.termination_condition
    has_solution = len(res.solution) > 0
    if has_solution:
        try:
            model.solutions.load_from(res)
        except Exception:  # pragma: no cover - defensive: solver claimed a solution it cannot load
            has_solution = False
    obj = float(pyo.value(model.total_cost)) if has_solution else None
    bound = None
    try:
        lb = res.problem.lower_bound
        if lb is not None and math.isfinite(float(lb)):
            bound = float(lb)
    except Exception:  # pragma: no cover
        bound = None
    return SolverOutcome(
        solver=name,
        termination=str(tc),
        has_solution=has_solution,
        objective=obj,
        bound=bound,
        wall_time=0.0,
    )
