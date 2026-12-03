"""Unit tests for stock_agent.history technical indicators and graceful yfinance fallback."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from stock_agent.analysis import analyze_stock
from stock_agent.config import SAMPLE_DATA_PATH
from stock_agent.history import (
    add_indicators,
    compute_adjusted_1y_return,
    compute_macd,
    compute_rsi,
    compute_sma,
    fetch_price_history,
    summarize_indicators,
)
from stock_agent.processing import load_stock_data


def test_compute_sma_known_series() -> None:
    """SMA(3) matches exact arithmetic mean on a small known series."""
    series = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    sma = compute_sma(series, window=3)
    assert pd.isna(sma.iloc[0])
    assert pd.isna(sma.iloc[1])
    assert sma.iloc[2] == pytest.approx(20.0)
    assert sma.iloc[3] == pytest.approx(30.0)
    assert sma.iloc[4] == pytest.approx(40.0)


def test_compute_rsi_monotonic_and_flat() -> None:
    """RSI is 100 on strictly rising prices, 0 on strictly falling, 50 on flat."""
    up = pd.Series([float(i) for i in range(1, 25)])
    assert compute_rsi(up, period=14).iloc[-1] == pytest.approx(100.0)

    down = pd.Series([float(25 - i) for i in range(25)])
    assert compute_rsi(down, period=14).iloc[-1] == pytest.approx(0.0)

    flat = pd.Series([100.0] * 20)
    assert compute_rsi(flat, period=14).iloc[-1] == pytest.approx(50.0)


def test_compute_macd_relationship() -> None:
    """MACD histogram equals MACD line minus signal line."""
    series = pd.Series([100.0 + i * 1.5 for i in range(40)])
    macd_line, signal_line, hist = compute_macd(series)
    assert len(macd_line) == 40
    assert (macd_line - signal_line).iloc[-1] == pytest.approx(hist.iloc[-1])
    assert macd_line.iloc[-1] > 0


def test_compute_adjusted_1y_return() -> None:
    """Adjusted 1Y return computes exact percentage change over available window."""
    close = pd.Series([100.0, 110.0, 125.0])
    assert compute_adjusted_1y_return(close) == pytest.approx(25.0)
    assert compute_adjusted_1y_return(pd.Series([100.0])) is None


def test_fetch_price_history_unreachable_returns_none() -> None:
    """Unreachable yfinance returns None gracefully without raising."""
    with patch("yfinance.Ticker", side_effect=ConnectionError("Network unreachable")):
        result = fetch_price_history("RELIANCE")
    assert result is None


def test_fetch_price_history_success_adds_indicators() -> None:
    """Mocked yfinance history returns DataFrame enriched with indicator columns."""
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    sample_hist = pd.DataFrame(
        {
            "Open": [100.0 + i for i in range(60)],
            "High": [101.0 + i for i in range(60)],
            "Low": [99.0 + i for i in range(60)],
            "Close": [100.5 + i for i in range(60)],
            "Volume": [1_000_000] * 60,
        },
        index=dates,
    )
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = sample_hist

    with patch("yfinance.Ticker", return_value=mock_ticker) as ticker_cls:
        df = fetch_price_history("RELIANCE")

    ticker_cls.assert_called_once_with("RELIANCE.NS")
    assert df is not None
    for col in ("SMA50", "SMA200", "RSI14", "MACD", "MACD_Signal"):
        assert col in df.columns
    summary = summarize_indicators(add_indicators(sample_hist))
    assert summary is not None
    assert summary.sma50 is not None
    assert summary.adjusted_1y_return is not None


def test_adjusted_1y_return_clears_split_warning() -> None:
    """Providing adjusted 1Y return from history clears NSE split-distortion warning."""
    df = load_stock_data(SAMPLE_DATA_PATH)
    insights = analyze_stock(df, "RELIANCE", adjusted_1y_return=14.2)
    assert insights.yearly_change == pytest.approx(14.2)
    assert insights.data_quality_warning is None
