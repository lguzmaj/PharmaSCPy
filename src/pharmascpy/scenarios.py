"""Demand scenarios: the data object the model consumes, and the generators
that produce it from a historical demand series.

The pipeline used by the reference case studies is

1. :func:`monte_carlo_demand` - fit a normal distribution to historical
   year-over-year changes and sample next-year demand;
2. :func:`recommend_scenario_count` - pick the number of discrete scenarios
   whose variance-approximation error is closest to a target;
3. :func:`discretize_sigma_bounds` - split the samples at fixed
   standard-deviation cut points so central scenarios carry more probability;
4. :meth:`ScenarioSet.with_legacy_operational_factors` - derive the
   capacity, yield and cost multipliers that accompany each demand level.

:func:`scenarios_from_history` chains the four steps.

Every step is a pure function, so any of them can be swapped for a different
method while the model stays untouched.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

PROBABILITY_TOLERANCE = 1e-3

#: Standard-deviation cut points used by the reference notebooks for a given
#: number of scenarios.  Other counts fall back to equal-probability quantiles.
SIGMA_BOUNDS: dict[int, list[float]] = {
    1: [-3, 3],
    2: [-3, 0, 3],
    3: [-3, -0.675, 0.675, 3],
    4: [-3, -1.0, 0, 1.0, 3],
    5: [-3, -1.28, -0.44, 0.44, 1.28, 3],
    7: [-3, -1.5, -0.75, -0.25, 0.25, 0.75, 1.5, 3],
}

SCENARIO_NAMES: dict[int, list[str]] = {
    1: ["Nominal"],
    2: ["Low", "High"],
    3: ["Low", "Normal", "High"],
    4: ["Low", "Below_Normal", "Above_Normal", "High"],
    5: ["Very_Low", "Low", "Normal", "High", "Very_High"],
    7: ["Very_Low", "Low", "Below_Normal", "Normal", "Above_Normal", "High", "Very_High"],
}

DEFAULT_CANDIDATE_COUNTS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 30, 50)


# ============================================================================
# Data objects
# ============================================================================
@dataclass(frozen=True)
class Scenario:
    """One realisation of the uncertain parameters.

    Only the fields that the model reads are stored: demand multiplier,
    synthesis-capacity factors, API yield factors and the three cost
    multipliers.  Everything defaults to "no effect" so a scenario can be
    described by its demand multiplier alone.
    """

    label: str
    probability: float
    demand_multiplier: float
    name: str = ""
    representative_demand: float | None = None
    demand_range: tuple[float, float] | None = None
    demand_volatility: float | None = None
    #: fraction of nominal synthesis capacity available (<= 1) unless overridden per site
    synthesis_capacity_factor: float = 1.0
    #: synthesis site -> per-site override of ``synthesis_capacity_factor``
    synthesis_capacity_overrides: dict[str, float] = field(default_factory=dict)
    #: multiplier on the nominal synthesis yield unless overridden per API
    api_yield_factor: float = 1.0
    #: API -> per-API override of ``api_yield_factor``
    api_yield_overrides: dict[str, float] = field(default_factory=dict)
    raw_material_cost_multiplier: float = 1.0
    transport_cost_multiplier: float = 1.0
    energy_cost_multiplier: float = 1.0

    def capacity_factor(self, site: str) -> float:
        return self.synthesis_capacity_overrides.get(site, self.synthesis_capacity_factor)

    def yield_factor(self, api: str) -> float:
        return self.api_yield_overrides.get(api, self.api_yield_factor)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "name": self.name,
            "probability": self.probability,
            "demand_multiplier": self.demand_multiplier,
            "representative_demand": self.representative_demand,
            "demand_range": list(self.demand_range) if self.demand_range else None,
            "demand_volatility": self.demand_volatility,
            "synthesis_capacity_factor": self.synthesis_capacity_factor,
            "synthesis_capacity_overrides": dict(self.synthesis_capacity_overrides),
            "api_yield_factor": self.api_yield_factor,
            "api_yield_overrides": dict(self.api_yield_overrides),
            "raw_material_cost_multiplier": self.raw_material_cost_multiplier,
            "transport_cost_multiplier": self.transport_cost_multiplier,
            "energy_cost_multiplier": self.energy_cost_multiplier,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Scenario:
        rng = d.get("demand_range")
        return cls(
            label=str(d["label"]),
            name=str(d.get("name", "")),
            probability=float(d["probability"]),
            demand_multiplier=float(d["demand_multiplier"]),
            representative_demand=_opt_float(d.get("representative_demand")),
            demand_range=(float(rng[0]), float(rng[1])) if rng else None,
            demand_volatility=_opt_float(d.get("demand_volatility")),
            synthesis_capacity_factor=float(d.get("synthesis_capacity_factor", 1.0)),
            synthesis_capacity_overrides={
                str(k): float(v) for k, v in d.get("synthesis_capacity_overrides", {}).items()
            },
            api_yield_factor=float(d.get("api_yield_factor", 1.0)),
            api_yield_overrides={
                str(k): float(v) for k, v in d.get("api_yield_overrides", {}).items()
            },
            raw_material_cost_multiplier=float(d.get("raw_material_cost_multiplier", 1.0)),
            transport_cost_multiplier=float(d.get("transport_cost_multiplier", 1.0)),
            energy_cost_multiplier=float(d.get("energy_cost_multiplier", 1.0)),
        )


@dataclass
class ScenarioSet:
    """An ordered, probability-weighted collection of :class:`Scenario`."""

    scenarios: list[Scenario]
    #: Free-form provenance (seed, sample count, baseline, method ...).
    source: dict[str, Any] = field(default_factory=dict)

    # ---------------------------------------------------------------- basics
    def __len__(self) -> int:
        return len(self.scenarios)

    def __iter__(self) -> Iterator[Scenario]:
        return iter(self.scenarios)

    def __getitem__(self, label: str) -> Scenario:
        for s in self.scenarios:
            if s.label == label:
                return s
        raise KeyError(label)

    @property
    def labels(self) -> list[str]:
        return [s.label for s in self.scenarios]

    @property
    def probabilities(self) -> dict[str, float]:
        return {s.label: s.probability for s in self.scenarios}

    @property
    def demand_multipliers(self) -> dict[str, float]:
        return {s.label: s.demand_multiplier for s in self.scenarios}

    def validate(self) -> None:
        if not self.scenarios:
            raise ValueError("scenario set is empty")
        labels = self.labels
        if len(set(labels)) != len(labels):
            raise ValueError(f"scenario labels are not unique: {labels}")
        if any(s.probability < 0 for s in self.scenarios):
            raise ValueError("scenario probabilities must be non-negative")
        total = sum(s.probability for s in self.scenarios)
        if abs(total - 1.0) > PROBABILITY_TOLERANCE:
            raise ValueError(f"scenario probabilities sum to {total:.6f}, expected 1")
        for s in self.scenarios:
            if s.demand_multiplier < 0:
                raise ValueError(f"{s.label}: demand multiplier must be non-negative")
            factors = {"default": s.synthesis_capacity_factor, **s.synthesis_capacity_overrides}
            for site, f in factors.items():
                if not 0 <= f <= 1:
                    raise ValueError(
                        f"{s.label}: capacity factor ({site}) must be in [0, 1], got {f}"
                    )

    # ------------------------------------------------------------ constructors
    @classmethod
    def deterministic(cls, label: str = "SC1", demand_multiplier: float = 1.0) -> ScenarioSet:
        """A single scenario with probability one (a deterministic model)."""
        return cls(
            [
                Scenario(
                    label=label,
                    name="Nominal",
                    probability=1.0,
                    demand_multiplier=demand_multiplier,
                )
            ],
            source={"method": "deterministic"},
        )

    @classmethod
    def from_multipliers(
        cls,
        demand_multipliers: Mapping[str, float],
        probabilities: Mapping[str, float] | None = None,
    ) -> ScenarioSet:
        """Build a set from ``{label: multiplier}`` and optional probabilities.

        Without probabilities every scenario is equally likely.
        """
        labels = list(demand_multipliers)
        if probabilities is None:
            probabilities = dict.fromkeys(labels, 1.0 / len(labels))
        scen = [
            Scenario(
                label=lab,
                probability=float(probabilities[lab]),
                demand_multiplier=float(demand_multipliers[lab]),
            )
            for lab in labels
        ]
        return cls(scen, source={"method": "manual"})

    # ----------------------------------------------------------- derivations
    def with_legacy_operational_factors(self) -> ScenarioSet:
        """Attach the capacity/yield/cost multipliers used by the reference notebooks.

        The rules are functions of the demand multiplier ``m``:

        * synthesis capacity factor: 0.90 if ``m >= 1.3``, 0.85 if ``m <= 0.8``, else 1.0
        * API yield factor: 1.0
        * raw-material cost: ``1 + 0.30 * max(0, m - 1)``
        * transport cost: ``1 + 0.20 * max(0, m - 1)``
        * energy cost: ``1 + 0.15 * max(0, m - 1)``

        The factors apply to every synthesis site and API, so the resulting
        set can be saved once and reused with any case.
        """
        new = [
            _with_factors(s, legacy_operational_factors(s.demand_multiplier))
            for s in self.scenarios
        ]
        return ScenarioSet(new, source={**self.source, "operational_factors": "legacy"})

    # ------------------------------------------------------------ conversion
    def to_frame(self) -> pd.DataFrame:
        rows = []
        for s in self.scenarios:
            rows.append(
                {
                    "label": s.label,
                    "name": s.name,
                    "probability": s.probability,
                    "demand_multiplier": s.demand_multiplier,
                    "representative_demand": s.representative_demand,
                    "raw_material_cost_multiplier": s.raw_material_cost_multiplier,
                    "transport_cost_multiplier": s.transport_cost_multiplier,
                    "energy_cost_multiplier": s.energy_cost_multiplier,
                }
            )
        return pd.DataFrame(rows).set_index("label")

    def to_dict(self) -> dict[str, Any]:
        return {"source": dict(self.source), "scenarios": [s.to_dict() for s in self.scenarios]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ScenarioSet:
        return cls(
            [Scenario.from_dict(s) for s in d["scenarios"]], source=dict(d.get("source", {}))
        )


def legacy_operational_factors(demand_multiplier: float) -> dict[str, Any]:
    """Capacity, yield and cost multipliers as a function of the demand level."""
    m = demand_multiplier
    if m >= 1.3:
        cf = 0.90
    elif m <= 0.8:
        cf = 0.85
    else:
        cf = 1.0
    excess = max(0.0, m - 1.0)
    return {
        "synthesis_capacity_factor": cf,
        "api_yield_factor": 1.0,
        "raw_material_cost_multiplier": round(1.0 + excess * 0.3, 3),
        "transport_cost_multiplier": round(1.0 + excess * 0.2, 3),
        "energy_cost_multiplier": round(1.0 + excess * 0.15, 3),
    }


# ============================================================================
# Monte Carlo demand sampling
# ============================================================================
@dataclass
class MonteCarloDemand:
    """Sampled next-period demand and the statistics that produced it."""

    samples: np.ndarray
    baseline: float
    yoy_mean_pct: float
    yoy_std_pct: float
    seed: int | None

    @property
    def n_samples(self) -> int:
        return int(self.samples.size)

    def summary(self) -> dict[str, float]:
        s = self.samples
        return {
            "baseline": self.baseline,
            "mean": float(s.mean()),
            "std": float(s.std()),
            "p05": float(np.percentile(s, 5)),
            "p25": float(np.percentile(s, 25)),
            "median": float(np.percentile(s, 50)),
            "p75": float(np.percentile(s, 75)),
            "p95": float(np.percentile(s, 95)),
        }


def monte_carlo_demand(
    annual_values: Sequence[float],
    n_samples: int = 10_000,
    seed: int | None = 42,
    baseline: float | None = None,
) -> MonteCarloDemand:
    """Sample next-year demand from a normal fit to historical year-over-year changes.

    ``annual_values`` is the ordered historical series (oldest first).  The
    last value is the baseline unless ``baseline`` is given.  Year-over-year
    changes are expressed in percent and fitted with a population standard
    deviation (``ddof=0``), matching the reference notebooks.  Negative
    samples are clipped to zero.
    """
    values = np.asarray(annual_values, dtype=float)
    if values.size < 3:
        raise ValueError("need at least three annual values to fit year-over-year changes")
    yoy = np.diff(values) / values[:-1] * 100.0
    yoy_mean = float(yoy.mean())
    yoy_std = float(yoy.std())
    base = float(values[-1]) if baseline is None else float(baseline)
    rng = np.random.RandomState(seed)
    draws = rng.normal(yoy_mean, yoy_std, int(n_samples))
    samples = np.maximum(base * (1.0 + draws / 100.0), 0.0)
    return MonteCarloDemand(
        samples=samples, baseline=base, yoy_mean_pct=yoy_mean, yoy_std_pct=yoy_std, seed=seed
    )


# ============================================================================
# Choosing the number of scenarios
# ============================================================================
def discretize_uniform(samples: np.ndarray, k: int) -> list[dict[str, float]]:
    """Split samples into ``k`` equal-percentile bins; return value/probability/std per bin.

    Bin edges are inclusive on both sides, as in the reference implementation,
    so probabilities can sum to slightly more than one.  Use it only for the
    variance-error diagnostic; :func:`discretize_sigma_bounds` produces the
    scenario set used by the model.
    """
    edges = np.linspace(0, 100, k + 1)
    out = []
    for i in range(k):
        lo, hi = np.percentile(samples, edges[i]), np.percentile(samples, edges[i + 1])
        mask = (samples >= lo) & (samples <= hi)
        vals = samples[mask]
        if vals.size == 0:
            continue
        out.append(
            {
                "value": float(vals.mean()),
                "probability": float(mask.sum() / samples.size),
                "std": float(vals.std()) if vals.size > 1 else 0.0,
            }
        )
    return out


def variance_error_pct(samples: np.ndarray, k: int) -> float:
    """Relative error (%) between the sample variance and the variance of ``k`` bins."""
    bins = discretize_uniform(samples, k)
    values = np.array([b["value"] for b in bins])
    probs = np.array([b["probability"] for b in bins])
    mean = float(np.sum(probs * values))
    var_disc = float(np.sum(probs * (values - mean) ** 2))
    var_mc = float(samples.var())
    return abs(var_disc - var_mc) / var_mc * 100.0 if var_mc > 0 else 0.0


@dataclass
class ScenarioCountRecommendation:
    k: int
    threshold_pct: float
    table: pd.DataFrame  # columns: k, variance_error_pct, distance_to_threshold, selected


def recommend_scenario_count(
    samples: np.ndarray,
    candidates: Sequence[int] = DEFAULT_CANDIDATE_COUNTS,
    threshold_pct: float = 10.0,
) -> ScenarioCountRecommendation:
    """Pick the candidate count whose variance error is closest to ``threshold_pct``.

    The selected error may fall slightly above or below the threshold; this is
    the rule the reference notebooks use.
    """
    errors = [variance_error_pct(samples, int(k)) for k in candidates]
    dist = [abs(e - threshold_pct) for e in errors]
    idx = int(np.argmin(dist))
    table = pd.DataFrame(
        {
            "k": list(candidates),
            "variance_error_pct": errors,
            "distance_to_threshold": dist,
            "selected": [i == idx for i in range(len(candidates))],
        }
    )
    return ScenarioCountRecommendation(
        k=int(candidates[idx]), threshold_pct=threshold_pct, table=table
    )


# ============================================================================
# Discretisation used by the model
# ============================================================================
def sigma_bounds(k: int) -> list[float]:
    if k in SIGMA_BOUNDS:
        return list(SIGMA_BOUNDS[k])
    probs = np.linspace(0, 1, k + 1)
    probs[0], probs[-1] = 0.001, 0.999
    return [float(x) for x in norm.ppf(probs)]


def discretize_sigma_bounds(
    samples: np.ndarray,
    baseline: float,
    k: int,
    labels: Sequence[str] | None = None,
    names: Sequence[str] | None = None,
) -> ScenarioSet:
    """Turn Monte Carlo samples into ``k`` demand scenarios at sigma cut points.

    Central bins get more probability mass than the tails.  Each scenario's
    demand multiplier is the bin mean divided by ``baseline``.  Probabilities
    and multipliers are rounded to four decimals, as in the notebooks.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    samples = np.asarray(samples, dtype=float)
    bounds = sigma_bounds(k)
    pct = [norm.cdf(s) * 100 for s in bounds]
    pct[0], pct[-1] = 0.0, 100.0
    labels = list(labels) if labels is not None else [f"SC{i + 1}" for i in range(k)]
    names = list(names) if names is not None else SCENARIO_NAMES.get(k, labels)

    scen: list[Scenario] = []
    for i in range(k):
        lo, hi = np.percentile(samples, pct[i]), np.percentile(samples, pct[i + 1])
        if i == 0:
            mask = samples <= hi
        elif i == k - 1:
            mask = samples > lo
        else:
            mask = (samples > lo) & (samples <= hi)
        vals = samples[mask]
        if vals.size == 0:
            vals = samples[(samples >= lo) & (samples <= hi)]
        rep = float(vals.mean())
        scen.append(
            Scenario(
                label=labels[i],
                name=names[i],
                probability=round(vals.size / samples.size, 4),
                demand_multiplier=round(rep / baseline, 4),
                representative_demand=round(rep, 0),
                demand_range=(round(float(lo), 0), round(float(hi), 0)),
                demand_volatility=round(float(vals.std() / vals.mean()), 4)
                if vals.size > 1
                else 0.0,
            )
        )
    return ScenarioSet(
        scen,
        source={
            "method": "sigma_bounds",
            "k": k,
            "baseline": float(baseline),
            "n_samples": int(samples.size),
        },
    )


def scenarios_from_history(
    annual_values: Sequence[float],
    *,
    k: int | None = None,
    candidates: Sequence[int] = DEFAULT_CANDIDATE_COUNTS,
    threshold_pct: float = 10.0,
    n_samples: int = 10_000,
    seed: int | None = 42,
    legacy_factors: bool = True,
) -> tuple[ScenarioSet, MonteCarloDemand, ScenarioCountRecommendation | None]:
    """Run the whole reference pipeline in one call.

    Returns the scenario set (with the legacy operational factors attached
    unless ``legacy_factors`` is false), the Monte Carlo samples, and the
    scenario-count recommendation (``None`` when ``k`` was given explicitly).
    """
    mc = monte_carlo_demand(annual_values, n_samples=n_samples, seed=seed)
    rec = None
    if k is None:
        rec = recommend_scenario_count(mc.samples, candidates, threshold_pct)
        k = rec.k
    scen = discretize_sigma_bounds(mc.samples, mc.baseline, k)
    scen.source.update(
        {"seed": seed, "yoy_mean_pct": mc.yoy_mean_pct, "yoy_std_pct": mc.yoy_std_pct}
    )
    if legacy_factors:
        scen = scen.with_legacy_operational_factors()
    return scen, mc, rec


# ============================================================================
# helpers
# ============================================================================
def _with_factors(s: Scenario, factors: Mapping[str, Any]) -> Scenario:
    return Scenario(
        label=s.label,
        name=s.name,
        probability=s.probability,
        demand_multiplier=s.demand_multiplier,
        representative_demand=s.representative_demand,
        demand_range=s.demand_range,
        demand_volatility=s.demand_volatility,
        synthesis_capacity_factor=float(factors["synthesis_capacity_factor"]),
        api_yield_factor=float(factors["api_yield_factor"]),
        raw_material_cost_multiplier=float(factors["raw_material_cost_multiplier"]),
        transport_cost_multiplier=float(factors["transport_cost_multiplier"]),
        energy_cost_multiplier=float(factors["energy_cost_multiplier"]),
    )


def _opt_float(x: Any) -> float | None:
    return None if x is None else float(x)
