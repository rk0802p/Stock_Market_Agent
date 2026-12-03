"""Smoke tests for Phase 1 package structure and sample data pipeline."""

from __future__ import annotations

import pandas as pd

from stock_agent.analysis import analyze_stock
from stock_agent.config import SAMPLE_DATA_PATH
from stock_agent.processing import load_raw_json, load_stock_data, parse_nifty_payload


def test_sample_fixture_exists() -> None:
    """Bundled sample fixture should exist for out-of-the-box runs."""
    assert SAMPLE_DATA_PATH.exists()


def test_load_stock_data_from_sample() -> None:
    """Loading the sample fixture returns a non-empty DataFrame with expected columns."""
    df = load_stock_data(SAMPLE_DATA_PATH)
    assert not df.empty
    assert "symbol" in df.columns
    assert "lastPrice" in df.columns
    assert "RELIANCE" in df["symbol"].values


def test_parse_empty_payload() -> None:
    """Parsing an empty payload returns an empty DataFrame without crashing."""
    df = parse_nifty_payload({"data": []})
    assert df.empty


def test_analyze_stock_from_sample() -> None:
    """Analyzing a valid symbol returns structured metrics and insights."""
    payload = load_raw_json(SAMPLE_DATA_PATH)
    df = parse_nifty_payload(payload)
    result = analyze_stock(df, "SBILIFE")
    assert "error" not in result
    assert result["basic_info"]["symbol"] == "SBILIFE"
    assert "insights" in result
    assert "strategy" in result["insights"]


def test_analyze_stock_missing_symbol() -> None:
    """Analyzing an unknown symbol returns an error dictionary."""
    df = load_stock_data(SAMPLE_DATA_PATH)
    result = analyze_stock(df, "NONEXISTENT")
    assert "error" in result


def test_analyze_stock_empty_dataframe() -> None:
    """Analyzing an empty DataFrame returns an error dictionary."""
    result = analyze_stock(pd.DataFrame(), "SBILIFE")
    assert result == {"error": "No data loaded"}
