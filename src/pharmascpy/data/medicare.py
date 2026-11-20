"""CMS Medicare Part D "Prescribers by Geography and Drug" yearly files.

The raw CSVs are large and re-downloadable from CMS, so they are not versioned
(see ``.gitignore``).  :func:`national_series` extracts the small table a demand
study needs; :func:`save_series` keeps that table next to the case files so
the scenario pipeline can be rerun without the raw data.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

FILE_PATTERN = "Medicare_Part_D_Prescribers_by_Geography_and_Drug_{year}.csv"
NUMERIC_COLUMNS = ("Tot_30day_Fills", "Tot_Drug_Cst", "Tot_Clms", "Tot_Prscrbrs", "Tot_Benes")


def load_year(
    year: int, data_dir: str | Path, geo_level: str = "National", drug_contains: str | None = None
) -> pd.DataFrame:
    """Rows of one yearly file at ``geo_level``, optionally filtered by generic name.

    Values are read as text and cleaned (thousands separators and dollar signs
    removed) before conversion, which is what the raw files require.
    """
    path = Path(data_dir) / FILE_PATTERN.format(year=year)
    df = pd.read_csv(path, dtype=str, low_memory=False, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    mask = df["Prscrbr_Geo_Lvl"].str.strip().str.upper() == geo_level.upper()
    if drug_contains:
        mask &= df["Gnrc_Name"].str.upper().str.contains(drug_contains.upper(), na=False)
    out = df[mask].copy()
    for col in NUMERIC_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(
                out[col].str.replace(",", "", regex=False).str.replace("$", "", regex=False),
                errors="coerce",
            )
    out.insert(0, "Year", year)
    return out


def national_series(
    drug_contains: str, years: Sequence[int], data_dir: str | Path, geo_level: str = "National"
) -> pd.DataFrame:
    """One row per year with totals across all brand entries of a generic name.

    Columns: ``Year, Total_30day_Fills, Total_Drug_Cost, Total_Claims,
    Total_Prescribers, Total_Beneficiaries, Num_Brand_Entries, YoY_Fills_Pct,
    YoY_Cost_Pct``.  Years whose file is missing or has no matching row are
    skipped.
    """
    rows = []
    for year in years:
        try:
            df = load_year(year, data_dir, geo_level=geo_level, drug_contains=drug_contains)
        except FileNotFoundError:
            continue
        if df.empty:
            continue
        rows.append(
            {
                "Year": year,
                "Total_30day_Fills": df["Tot_30day_Fills"].sum(),
                "Total_Drug_Cost": df["Tot_Drug_Cst"].sum(),
                "Total_Claims": df["Tot_Clms"].sum() if "Tot_Clms" in df else None,
                "Total_Prescribers": df["Tot_Prscrbrs"].sum() if "Tot_Prscrbrs" in df else None,
                "Total_Beneficiaries": df["Tot_Benes"].sum() if "Tot_Benes" in df else None,
                "Num_Brand_Entries": len(df),
            }
        )
    ts = pd.DataFrame(rows).sort_values("Year").reset_index(drop=True)
    if len(ts):
        ts["YoY_Fills_Pct"] = ts["Total_30day_Fills"].pct_change() * 100
        ts["YoY_Cost_Pct"] = ts["Total_Drug_Cost"].pct_change() * 100
    return ts


def save_series(series: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(path, index=False)
    return path


def load_series(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)
