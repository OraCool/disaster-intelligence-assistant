"""Natural-disasters MCP server (FastMCP, stdio).

Loads the EOSDIS-style CSV once at startup into a pandas DataFrame, then
exposes a handful of focused query tools. Every tool returns JSON-serializable
summaries — never raw row dumps — so token usage stays bounded.

Tool catalogue:
  - query_disasters_by_country
  - disasters_in_year_range
  - top_disasters_by_deaths
  - get_disaster_stats
  - compare_countries
  - list_disaster_types
"""

from __future__ import annotations

import json
import os
from typing import Literal

import pandas as pd
from mcp.server.fastmcp import FastMCP

from mcp_servers.disaster.dataset import load_df

mcp = FastMCP("disaster")

# Hard caps so tool responses never blow up the LLM context.
MAX_SAMPLE_ROWS = 20
MAX_GROUPS = 25
SELECTED_ROW_COLUMNS = [
    "year",
    "disaster_type",
    "disaster_subtype",
    "country",
    "total_deaths",
    "total_affected",
    "total_damages_usd_thousands",
]


# ── DataFrame loading ────────────────────────────────────────────────────────
# Loaded lazily on first tool call so tests can monkeypatch load_df without
# triggering a full file read at import time.
_DF: pd.DataFrame | None = None


def _df() -> pd.DataFrame:
    global _DF
    if _DF is None:
        _DF = load_df()
    return _DF


def _reset_df_cache() -> None:
    """Test helper: clear cached DataFrame so the next call reloads from disk."""
    global _DF
    _DF = None


def _present_columns(cols: list[str]) -> list[str]:
    """Filter ``cols`` down to those actually present in the active DataFrame."""
    available = set(_df().columns)
    return [c for c in cols if c in available]


def _serialize_rows(df: pd.DataFrame, limit: int) -> list[dict]:
    """Pick the standard columns that exist, cap rows, JSON-clean numpy types."""
    cols = _present_columns(SELECTED_ROW_COLUMNS)
    subset = df[cols].head(limit)
    # round-trip through json to neutralize numpy scalar types (int64, etc.)
    return json.loads(subset.to_json(orient="records"))


# ── Tools ─────────────────────────────────────────────────────────────────────


@mcp.tool()
async def query_disasters_by_country(country: str, limit: int = 20) -> dict:
    """Return matching disasters for a country plus aggregate totals.

    Country match is case-insensitive and substring-based so users can pass
    'usa', 'United States', etc. Caller should pass the country name in plain
    English; ISO codes are not required. ``limit`` is clamped to MAX_SAMPLE_ROWS.

    Returns: {count, country, sample_rows[<=limit], aggregate}
    """
    df = _df()
    limit = max(1, min(int(limit), MAX_SAMPLE_ROWS))

    needle = country.strip().lower()
    if not needle:
        return {"error": "country must not be empty"}

    matches = df[df["country"].str.lower().str.contains(needle, na=False)]
    aggregate = {
        "total_deaths": int(matches["total_deaths"].sum())
        if "total_deaths" in matches
        else 0,
        "total_affected": int(matches["total_affected"].sum())
        if "total_affected" in matches
        else 0,
        "total_damages_usd_thousands": int(matches["total_damages_usd_thousands"].sum())
        if "total_damages_usd_thousands" in matches
        else 0,
    }
    return {
        "country": country,
        "count": int(len(matches)),
        "sample_rows": _serialize_rows(matches, limit),
        "aggregate": aggregate,
    }


@mcp.tool()
async def disasters_in_year_range(
    start_year: int,
    end_year: int,
    disaster_type: str | None = None,
) -> dict:
    """Yearly disaster counts (optionally filtered by type) within a year range.

    Returns: {start_year, end_year, disaster_type, total_count, by_year, by_type}
    by_year and by_type are dicts of name → count, capped to MAX_GROUPS each.
    """
    if start_year > end_year:
        return {"error": f"start_year ({start_year}) must be <= end_year ({end_year})"}

    df = _df()
    mask = (df["year"] >= int(start_year)) & (df["year"] <= int(end_year))
    if disaster_type:
        mask &= df["disaster_type"].str.lower() == disaster_type.strip().lower()
    subset = df[mask]

    by_year = (
        subset.groupby("year")
        .size()
        .sort_index()
        .head(MAX_GROUPS)
        .astype(int)
        .to_dict()
    )
    by_type = (
        subset["disaster_type"].value_counts().head(MAX_GROUPS).astype(int).to_dict()
    )

    return {
        "start_year": int(start_year),
        "end_year": int(end_year),
        "disaster_type": disaster_type,
        "total_count": int(len(subset)),
        "by_year": {int(k): int(v) for k, v in by_year.items()},
        "by_type": {str(k): int(v) for k, v in by_type.items()},
    }


@mcp.tool()
async def top_disasters_by_deaths(
    n: int = 10,
    disaster_type: str | None = None,
    country: str | None = None,
) -> list[dict]:
    """Top-N deadliest disasters, optionally filtered by type and/or country.

    Returns rows containing only the standard columns
    (year, disaster_type, disaster_subtype, country, total_deaths,
    total_affected, total_damages_usd_thousands). ``n`` is clamped to MAX_SAMPLE_ROWS.
    """
    df = _df()
    n = max(1, min(int(n), MAX_SAMPLE_ROWS))

    subset = df
    if disaster_type:
        subset = subset[
            subset["disaster_type"].str.lower() == disaster_type.strip().lower()
        ]
    if country:
        subset = subset[
            subset["country"]
            .str.lower()
            .str.contains(country.strip().lower(), na=False)
        ]

    ordered = subset.sort_values("total_deaths", ascending=False).head(n)
    return _serialize_rows(ordered, n)


@mcp.tool()
async def get_disaster_stats(
    group_by: Literal["country", "year", "type", "region"] = "type",
) -> dict:
    """Aggregate counts and impact totals grouped by the given dimension.

    Returns: {group_by, groups: [{name, count, total_deaths, total_affected, total_damages_usd_thousands}]}
    Groups are sorted by total_deaths desc and capped to MAX_GROUPS.
    """
    column_for = {
        "country": "country",
        "year": "year",
        "type": "disaster_type",
        "region": "region",
    }
    col = column_for[group_by]

    df = _df()
    if col not in df.columns:
        return {"error": f"column '{col}' is not present in the active dataset"}

    impact_cols = _present_columns(
        [
            "total_deaths",
            "total_affected",
            "total_damages_usd_thousands",
        ]
    )
    grouped = df.groupby(col).agg(
        count=(col, "size"),
        **{c: (c, "sum") for c in impact_cols},
    )
    grouped = grouped.sort_values("total_deaths", ascending=False).head(MAX_GROUPS)

    groups = []
    for name, row in grouped.iterrows():
        entry: dict = {
            "name": str(name) if not isinstance(name, (int, float)) else int(name),
            "count": int(row["count"]),
        }
        for c in impact_cols:
            entry[c] = int(row[c])
        groups.append(entry)
    return {"group_by": group_by, "groups": groups}


@mcp.tool()
async def compare_countries(
    countries: list[str],
    metric: Literal["deaths", "affected", "damages", "count"] = "deaths",
) -> dict:
    """Side-by-side totals for 2-5 countries on the chosen metric.

    Returns: {metric, comparison: {country: total}}
    Country names that match no rows return 0 (not an error) so the LLM can
    still present a complete table.
    """
    if not 2 <= len(countries) <= 5:
        return {"error": "pass between 2 and 5 country names"}

    metric_col = {
        "deaths": "total_deaths",
        "affected": "total_affected",
        "damages": "total_damages_usd_thousands",
        "count": None,
    }[metric]

    df = _df()
    comparison: dict[str, int] = {}
    for c in countries:
        rows = df[df["country"].str.lower().str.contains(c.strip().lower(), na=False)]
        if metric == "count":
            comparison[c] = int(len(rows))
        else:
            comparison[c] = int(rows[metric_col].sum()) if metric_col in rows else 0
    return {"metric": metric, "comparison": comparison}


@mcp.tool()
async def list_disaster_types() -> list[str]:
    """Distinct disaster types present in the dataset.

    Useful as a discovery call so the LLM picks valid filter values for the
    other tools instead of guessing at type names.
    """
    df = _df()
    return sorted(t for t in df["disaster_type"].dropna().unique() if str(t).strip())


if __name__ == "__main__":
    # Allow override of CSV path via env var when launched as an MCP subprocess.
    if os.getenv("DISASTER_CSV_PATH"):
        _reset_df_cache()
    mcp.run(transport="stdio")
