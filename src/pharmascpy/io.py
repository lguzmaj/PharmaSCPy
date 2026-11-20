"""Reading and writing cases, scenario sets and connectivity matrices."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from pharmascpy.case import CaseStudy
from pharmascpy.scenarios import ScenarioSet


class _FlowListDumper(yaml.SafeDumper):
    """YAML dumper that keeps short scalar lists on one line."""


def _represent_list(dumper: yaml.SafeDumper, data: list) -> yaml.Node:
    scalars = all(isinstance(x, (int, float, str, bool)) or x is None for x in data)
    return dumper.represent_sequence(
        "tag:yaml.org,2002:seq", data, flow_style=scalars and len(data) <= 12
    )


_FlowListDumper.add_representer(list, _represent_list)


def _dump(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        path.write_text(
            yaml.dump(data, Dumper=_FlowListDumper, sort_keys=False, allow_unicode=True, width=100),
            encoding="utf-8",
        )


def _load(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def load_case(path: str | Path, validate: bool = True) -> CaseStudy:
    """Load a case study from ``.yaml``/``.yml`` or ``.json``."""
    case = CaseStudy.from_dict(_load(Path(path)))
    if validate:
        case.validate()
    return case


def save_case(case: CaseStudy, path: str | Path) -> Path:
    path = Path(path)
    _dump(case.to_dict(), path)
    return path


def load_scenarios(path: str | Path, validate: bool = True) -> ScenarioSet:
    scen = ScenarioSet.from_dict(_load(Path(path)))
    if validate:
        scen.validate()
    return scen


def save_scenarios(scenarios: ScenarioSet, path: str | Path) -> Path:
    path = Path(path)
    _dump(scenarios.to_dict(), path)
    return path


def edges_from_connectivity_matrix(
    path: str | Path, sheet: str | int | None = 0
) -> list[tuple[str, str]]:
    """Read a 0/1 adjacency table (rows = sources, columns = targets) from Excel or CSV."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        df = pd.read_excel(path, index_col=0, sheet_name=sheet)
    else:
        df = pd.read_csv(path, index_col=0)
    return [(str(i), str(j)) for i in df.index for j in df.columns if float(df.loc[i, j]) == 1.0]
