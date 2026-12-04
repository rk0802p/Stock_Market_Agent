"""Offline unit tests for stock_agent.processing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from stock_agent.config import SAMPLE_DATA_PATH
from stock_agent.processing import (
    SchemaValidationError,
    cache_snapshot,
    load_nifty_snapshot,
    parse_nifty_payload,
)
from stock_agent.scraper import NSEAuthError


def test_parse_separates_index_and_preserves_timestamp() -> None:
    """NIFTY 50 index row is separated into attrs and excluded from stocks DataFrame."""
    payload = {
        "timestamp": "21-Mar-2025 16:00:00",
        "data": [
            {
                "symbol": "NIFTY 50",
                "open": 23168.25,
                "dayHigh": 23402.7,
                "dayLow": 23132.8,
                "lastPrice": 23350.4,
                "previousClose": 23190.65,
                "change": 159.75,
                "pChange": 0.69,
                "yearHigh": 26277.35,
                "yearLow": 21281.45,
                "totalTradedVolume": 540966316,
                "totalTradedValue": 510053717555.47,
                "perChange365d": 6.08,
                "perChange30d": 1.82,
            },
            {
                "symbol": "TCS",
                "lastPrice": 3600.0,
                "pChange": 1.2,
                "meta": {"companyName": "Tata Consultancy Services", "industry": "IT"},
            },
        ],
    }

    df = parse_nifty_payload(payload)

    assert list(df["symbol"]) == ["TCS"]
    assert df.attrs["timestamp"] == "21-Mar-2025 16:00:00"
    assert df.attrs["index_summary"] is not None
    assert df.attrs["index_summary"]["symbol"] == "NIFTY 50"
    assert df.attrs["index_summary"]["lastPrice"] == 23350.4
    assert df["lastPrice"].dtype == "float64"


def test_parse_handles_missing_meta_and_invalid_rows() -> None:
    """Rows without meta are kept; rows missing symbol or numeric lastPrice are dropped."""
    payload = {
        "timestamp": "21-Mar-2025 16:00:00",
        "data": [
            {"symbol": "INFY", "lastPrice": "1500.5"},  # no meta key
            {"symbol": "WIPRO", "lastPrice": 500.0, "meta": None},  # meta is None
            {"symbol": None, "lastPrice": 100.0},  # invalid: no symbol
            {"symbol": "BAD", "lastPrice": "not-a-number"},  # invalid: bad price
        ],
    }

    df = parse_nifty_payload(payload)

    assert list(df["symbol"]) == ["INFY", "WIPRO"]
    assert df["companyName"].isna().all()
    assert df["lastPrice"].tolist() == [1500.5, 500.0]


def test_parse_missing_data_key_raises() -> None:
    """Payload without a 'data' list raises SchemaValidationError."""
    with pytest.raises(SchemaValidationError):
        parse_nifty_payload({"timestamp": "21-Mar-2025 16:00:00"})


def test_load_nifty_snapshot_falls_back_to_cache_then_sample(tmp_path: Path) -> None:
    """Live fetch failure falls back to latest cached file, or sample if cache is empty."""
    cached_payload = {
        "timestamp": "20-Mar-2025 15:30:00",
        "data": [
            {
                "symbol": "RELIANCE",
                "lastPrice": 1250.0,
                "meta": {"companyName": "Reliance Industries", "industry": "Oil & Gas"},
            }
        ],
    }
    cache_file = cache_snapshot(cached_payload, cache_dir=tmp_path)
    assert cache_file.exists()
    assert "20-Mar-2025_15_30_00" in cache_file.name

    with patch("stock_agent.processing.fetch_nifty50", side_effect=NSEAuthError("403 Forbidden")):
        snap_cache = load_nifty_snapshot(
            prefer_live=True, cache_dir=tmp_path, sample_path=SAMPLE_DATA_PATH
        )
        assert snap_cache.source == "cache"
        assert snap_cache.timestamp == "20-Mar-2025 15:30:00"
        assert snap_cache.fallback_reason == "403 Forbidden"
        assert list(snap_cache.stocks["symbol"]) == ["RELIANCE"]

        empty_dir = tmp_path / "empty_cache"
        snap_sample = load_nifty_snapshot(
            prefer_live=True, cache_dir=empty_dir, sample_path=SAMPLE_DATA_PATH
        )
        assert snap_sample.source == "sample"
        assert snap_sample.fallback_reason == "403 Forbidden"
        assert not snap_sample.stocks.empty


def test_load_nifty_snapshot_live_success_and_corrupt_cache_fallback(tmp_path: Path) -> None:
    """Live fetch success caches payload; corrupt cache file falls back to sample."""
    live_payload = {
        "timestamp": "22-Mar-2025 16:00:00",
        "data": [{"symbol": "TCS", "lastPrice": 3500.0}],
    }
    with patch("stock_agent.processing.fetch_nifty50", return_value=live_payload):
        snap = load_nifty_snapshot(prefer_live=True, cache_dir=tmp_path, sample_path=SAMPLE_DATA_PATH)
    assert snap.source == "live"
    assert snap.timestamp == "22-Mar-2025 16:00:00"
    assert list(snap.stocks["symbol"]) == ["TCS"]

    # Corrupt cache file in an isolated dir should fall back to sample
    bad_cache_dir = tmp_path / "bad_cache"
    bad_cache_dir.mkdir()
    (bad_cache_dir / "nifty50_2025.json").write_text("{broken json", encoding="utf-8")
    snap_bad = load_nifty_snapshot(prefer_live=False, cache_dir=bad_cache_dir, sample_path=SAMPLE_DATA_PATH)
    assert snap_bad.source == "sample"


def test_parse_empty_or_non_dict_records_and_load_default() -> None:
    """Empty/non-dict records return empty DataFrame; load_stock_data(None) falls back cleanly."""
    from stock_agent.processing import load_stock_data

    empty_df = parse_nifty_payload({"timestamp": "21-Mar-2025 16:00:00", "data": ["bad-row"]})
    assert empty_df.empty
    assert empty_df.attrs["timestamp"] == "21-Mar-2025 16:00:00"

    default_df = load_stock_data()
    assert not default_df.empty
    assert "symbol" in default_df.columns
