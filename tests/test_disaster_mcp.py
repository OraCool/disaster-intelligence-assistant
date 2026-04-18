"""Tests for the disaster MCP server.

Tools are plain async functions registered via @mcp.tool(), so we can call them
directly without spawning a subprocess. The CSV cache is monkeypatched to load
the 20-row fixture instead of the real Kaggle file.
"""

from __future__ import annotations

import pytest

from mcp_servers.disaster import dataset, server
from mcp_servers.disaster.server import (
    _reset_df_cache,
    compare_countries,
    disasters_in_year_range,
    get_disaster_stats,
    list_disaster_types,
    query_disasters_by_country,
    top_disasters_by_deaths,
)


@pytest.fixture(autouse=True)
def _patch_csv(monkeypatch, mini_csv_path):
    """Force every tool to use the fixture CSV instead of resolving the real one."""
    monkeypatch.setattr(dataset, "resolve_csv_path", lambda: mini_csv_path)
    _reset_df_cache()
    yield
    _reset_df_cache()


# ── dataset.py ────────────────────────────────────────────────────────────────


def test_normalize_renames_kaggle_columns(mini_csv_path):
    df = dataset.load_df(mini_csv_path)
    # Kaggle column "Total Damages ('000 US$)" must become snake_case.
    assert "total_damages_usd_thousands" in df.columns
    assert "disaster_type" in df.columns
    assert "country" in df.columns


def test_load_validates_required_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("Year,Country\n2001,India\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        dataset.load_df(bad)


def test_load_coerces_numeric_columns(mini_csv_path):
    df = dataset.load_df(mini_csv_path)
    # Sum requires numeric type — string columns would raise TypeError.
    assert int(df["total_deaths"].sum()) > 0


# ── query_disasters_by_country ────────────────────────────────────────────────


async def test_query_by_country_case_insensitive():
    result = await query_disasters_by_country(country="india")
    assert result["count"] >= 3  # India appears in earthquake, flood, flood (2013)
    assert result["aggregate"]["total_deaths"] > 0
    assert all(row["country"] == "India" for row in result["sample_rows"])


async def test_query_by_country_unknown():
    result = await query_disasters_by_country(country="Atlantis")
    assert result["count"] == 0
    assert result["sample_rows"] == []
    assert result["aggregate"]["total_deaths"] == 0


async def test_query_by_country_respects_limit():
    result = await query_disasters_by_country(country="India", limit=2)
    assert len(result["sample_rows"]) <= 2


async def test_query_by_country_clamps_limit_to_cap():
    """limit > MAX_SAMPLE_ROWS should be silently clamped."""
    result = await query_disasters_by_country(country="India", limit=10_000)
    assert len(result["sample_rows"]) <= server.MAX_SAMPLE_ROWS


async def test_query_by_country_rejects_empty():
    result = await query_disasters_by_country(country="   ")
    assert "error" in result


# ── disasters_in_year_range ───────────────────────────────────────────────────


async def test_year_range_aggregates_by_year_and_type():
    result = await disasters_in_year_range(start_year=2000, end_year=2010)
    assert result["total_count"] > 0
    assert isinstance(result["by_year"], dict)
    assert all(2000 <= y <= 2010 for y in result["by_year"])
    assert "Earthquake" in result["by_type"] or "Flood" in result["by_type"]


async def test_year_range_filter_by_type():
    result = await disasters_in_year_range(
        start_year=2000, end_year=2020, disaster_type="Flood"
    )
    # Fixture has 5 floods between 2000 and 2020.
    assert result["total_count"] == 5
    assert set(result["by_type"]) == {"Flood"}


async def test_year_range_invalid_range():
    result = await disasters_in_year_range(start_year=2020, end_year=2010)
    assert "error" in result


# ── top_disasters_by_deaths ───────────────────────────────────────────────────


async def test_top_disasters_sorted_desc():
    result = await top_disasters_by_deaths(n=5)
    deaths = [row["total_deaths"] for row in result]
    assert deaths == sorted(deaths, reverse=True)


async def test_top_disasters_filter_by_type():
    result = await top_disasters_by_deaths(n=5, disaster_type="Earthquake")
    assert all(row["disaster_type"] == "Earthquake" for row in result)


async def test_top_disasters_filter_combines():
    result = await top_disasters_by_deaths(
        n=5, disaster_type="Storm", country="united states"
    )
    assert all(
        row["country"] == "United States" and row["disaster_type"] == "Storm"
        for row in result
    )


async def test_top_disasters_clamps_n():
    result = await top_disasters_by_deaths(n=10_000)
    assert len(result) <= server.MAX_SAMPLE_ROWS


async def test_top_disasters_returns_only_selected_columns():
    """Ensures we never accidentally dump extra (potentially huge) columns."""
    result = await top_disasters_by_deaths(n=3)
    for row in result:
        assert set(row).issubset(set(server.SELECTED_ROW_COLUMNS))


# ── get_disaster_stats ────────────────────────────────────────────────────────


async def test_stats_group_by_type():
    result = await get_disaster_stats(group_by="type")
    assert result["group_by"] == "type"
    assert len(result["groups"]) > 0
    # Sorted by total_deaths desc.
    deaths = [g["total_deaths"] for g in result["groups"]]
    assert deaths == sorted(deaths, reverse=True)


async def test_stats_group_by_country():
    result = await get_disaster_stats(group_by="country")
    names = {g["name"] for g in result["groups"]}
    assert "India" in names or "China" in names


async def test_stats_caps_groups():
    """Even on huge datasets, tool must return at most MAX_GROUPS."""
    result = await get_disaster_stats(group_by="country")
    assert len(result["groups"]) <= server.MAX_GROUPS


# ── compare_countries ─────────────────────────────────────────────────────────


async def test_compare_two_countries():
    result = await compare_countries(countries=["India", "Pakistan"], metric="deaths")
    assert set(result["comparison"]) == {"India", "Pakistan"}
    assert result["comparison"]["India"] > 0


async def test_compare_unknown_country_returns_zero():
    result = await compare_countries(countries=["India", "Atlantis"], metric="count")
    assert result["comparison"]["Atlantis"] == 0


async def test_compare_rejects_too_few_countries():
    result = await compare_countries(countries=["India"], metric="deaths")
    assert "error" in result


async def test_compare_rejects_too_many_countries():
    result = await compare_countries(
        countries=["India", "Pakistan", "China", "Japan", "Nepal", "Iran"],
        metric="deaths",
    )
    assert "error" in result


# ── list_disaster_types ───────────────────────────────────────────────────────


async def test_list_disaster_types():
    types = await list_disaster_types()
    # Fixture covers 5 distinct types.
    assert set(types) >= {"Earthquake", "Flood", "Storm", "Drought", "Wildfire"}
