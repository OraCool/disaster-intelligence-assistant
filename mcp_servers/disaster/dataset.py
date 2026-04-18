"""Loader and schema definition for the natural-disasters CSV.

The Kaggle source (`brsdincer/all-natural-disasters-19002021-eosdis`) ships
columns whose names contain spaces and apostrophes (e.g. ``Total Damages ('000 US$)``).
This module normalizes them to snake_case so the rest of the MCP server can use
plain attribute-style access without quoting.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

# Map of Kaggle source column → normalized snake_case name.
# Columns NOT listed here are kept as-is (also lower-cased + underscored)
# so a slight schema drift never silently drops data.
COLUMN_MAP: dict[str, str] = {
    "Year": "year",
    "Disaster Group": "disaster_group",
    "Disaster Subgroup": "disaster_subgroup",
    "Disaster Type": "disaster_type",
    "Disaster Subtype": "disaster_subtype",
    "Country": "country",
    "ISO": "iso",
    "Region": "region",
    "Continent": "continent",
    "Total Deaths": "total_deaths",
    "No Injured": "no_injured",
    "No Affected": "no_affected",
    "No Homeless": "no_homeless",
    "Total Affected": "total_affected",
    "Total Damages ('000 US$)": "total_damages_usd_thousands",
    "Total Damages, Adjusted ('000 US$)": "total_damages_adjusted_usd_thousands",
    "Reconstruction Costs ('000 US$)": "reconstruction_costs_usd_thousands",
    "Insured Damages ('000 US$)": "insured_damages_usd_thousands",
    "Start Year": "start_year",
    "Start Month": "start_month",
    "Start Day": "start_day",
    "End Year": "end_year",
    "End Month": "end_month",
    "End Day": "end_day",
}

# Columns the MCP tools rely on. If any of these are missing after load+rename,
# we fail loudly so a dataset update can't silently break the tools.
REQUIRED_COLUMNS = {
    "year",
    "disaster_type",
    "country",
    "total_deaths",
    "total_affected",
    "total_damages_usd_thousands",
}

NUMERIC_COLUMNS = {
    "year",
    "total_deaths",
    "no_injured",
    "no_affected",
    "no_homeless",
    "total_affected",
    "total_damages_usd_thousands",
    "total_damages_adjusted_usd_thousands",
    "reconstruction_costs_usd_thousands",
    "insured_damages_usd_thousands",
    "start_year",
    "start_month",
    "start_day",
    "end_year",
    "end_month",
    "end_day",
}


def _fallback_normalize(col: str) -> str:
    """Snake-case any column not explicitly mapped."""
    out = []
    for ch in col.strip():
        if ch.isalnum():
            out.append(ch.lower())
        else:
            out.append("_")
    name = "".join(out).strip("_")
    while "__" in name:
        name = name.replace("__", "_")
    return name


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to snake_case using COLUMN_MAP plus a structural fallback."""
    new_names = {
        col: COLUMN_MAP.get(col, _fallback_normalize(col)) for col in df.columns
    }
    return df.rename(columns=new_names)


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce known numeric columns; missing values become 0 (sums stay sane)."""
    for col in NUMERIC_COLUMNS & set(df.columns):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    if "country" in df.columns:
        df["country"] = df["country"].astype(str).str.strip()
    if "disaster_type" in df.columns:
        df["disaster_type"] = df["disaster_type"].astype(str).str.strip()
    return df


def validate_schema(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Disaster CSV is missing required columns after normalization: {sorted(missing)}. "
            f"Got columns: {sorted(df.columns)}"
        )


def resolve_csv_path() -> Path:
    """Find the active CSV.

    Resolution order:
      1. ``DISASTER_CSV_PATH`` env var (absolute path to a CSV).
      2. The first ``*.csv`` listed in ``data/csv/active.txt`` written by
         ``scripts/download_data.py``.
      3. The first ``*.csv`` directly under ``data/csv/``.
    Raises ``FileNotFoundError`` with a helpful message when none of the above resolve.
    """
    env_path = os.getenv("DISASTER_CSV_PATH")
    if env_path:
        p = Path(env_path)
        if not p.exists():
            raise FileNotFoundError(f"DISASTER_CSV_PATH points to missing file: {p}")
        return p

    project_root = Path(__file__).resolve().parents[2]
    csv_dir = project_root / "data" / "csv"
    pointer = csv_dir / "active.txt"
    if pointer.exists():
        candidate = Path(pointer.read_text(encoding="utf-8").strip())
        if candidate.exists():
            return candidate

    if csv_dir.exists():
        csvs = sorted(csv_dir.glob("*.csv"))
        if csvs:
            return csvs[0]

    raise FileNotFoundError(
        "No disaster CSV found. Run `python scripts/download_data.py` "
        "or set DISASTER_CSV_PATH to an existing CSV file."
    )


def load_df(path: Path | str | None = None) -> pd.DataFrame:
    """Load + normalize + validate the disasters CSV.

    Pass ``path`` directly to bypass resolution (useful for tests).
    """
    csv_path = Path(path) if path else resolve_csv_path()
    df = pd.read_csv(csv_path, low_memory=False)
    df = normalize_columns(df)
    df = coerce_types(df)
    validate_schema(df)
    return df
