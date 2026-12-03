"""Unit tests for rule-based stock analysis, edge cases, and split-distortion guards."""

from __future__ import annotations

import math

import pytest

from stock_agent.analysis import StockInsights, analyze_stock, analyze_stock_row
from stock_agent.config import SAMPLE_DATA_PATH
from stock_agent.processing import load_stock_data


def _base_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "symbol": "TEST",
        "companyName": "Test Corp",
        "industry": "IT Services",
        "lastPrice": 150.0,
        "dayLow": 148.0,
        "dayHigh": 152.0,
        "yearLow": 100.0,
        "yearHigh": 200.0,
        "pChange": 0.5,
        "perChange30d": 2.0,
        "perChange365d": 10.0,
        "totalTradedVolume": 100_000,
        "totalTradedValue": 1_500_000_000.0,  # 150 Cr
    }
    row.update(overrides)
    return row


def test_rule_buckets_near_high_and_strong_growth() -> None:
    """High price position, strong yearly/monthly growth, high value, and volatility."""
    insights = analyze_stock_row(
        _base_row(
            lastPrice=195.0,
            pChange=4.2,
            perChange30d=12.5,
            perChange365d=35.0,
            totalTradedValue=15_000_000_000.0,  # 1500 Cr
        )
    )

    assert isinstance(insights, StockInsights)
    assert insights.data_quality_warning is None
    assert "Strong yearly growth of 35.0%" in insights.growth.details
    assert "Robust monthly performance: +12.5%" in insights.growth.details
    assert any("52-week high" in d for d in insights.valuation.details)
    assert "Near upper extreme of 52-week range" in insights.technical.details
    assert "High trading activity: ₹1500Cr" in insights.technical.details
    assert any("High volatility: +4.2%" in d for d in insights.market.details)
    assert insights.signals.title == "Signals & Observations"
    assert insights.signals.details == ["Trading near 52-week high"]


def test_rule_buckets_near_low_and_true_decline() -> None:
    """Consistent 1Y decline near 52-week low triggers decline label without split warning."""
    insights = analyze_stock_row(
        _base_row(
            lastPrice=105.0,  # 5% of 100-200 range
            perChange30d=-12.0,
            perChange365d=-35.0,
        )
    )

    assert insights.data_quality_warning is None
    assert "Significant yearly decline of -35.0%" in insights.growth.details
    assert "Notable monthly decline: -12.0%" in insights.growth.details
    assert any("52-week low" in d for d in insights.valuation.details)
    assert "Near lower extreme of 52-week range" in insights.technical.details
    assert insights.signals.details == ["Trading near 52-week low"]


def test_guard_year_high_equals_year_low() -> None:
    """Equal 52-week high and low must not raise ZeroDivisionError."""
    insights = analyze_stock_row(_base_row(lastPrice=100.0, yearLow=100.0, yearHigh=100.0))

    assert insights.price_position is None
    assert any("unavailable" in d for d in insights.valuation.details)
    assert any("unavailable" in d for d in insights.signals.details)


def test_guard_nan_and_none_inputs() -> None:
    """NaN and None inputs return None fields without crashing."""
    insights = analyze_stock_row(
        _base_row(
            companyName=None,
            industry=math.nan,
            lastPrice=math.nan,
            yearLow=None,
            yearHigh=None,
            pChange=math.nan,
            perChange30d=None,
            perChange365d=math.nan,
            totalTradedVolume=None,
            totalTradedValue=math.nan,
        )
    )

    assert insights.company == "TEST"
    assert insights.industry == "N/A"
    assert insights.current_price is None
    assert insights.price_position is None
    assert insights.volume is None
    assert insights.value_cr is None
    assert "Yearly growth data unavailable (N/A)" in insights.growth.details


def test_guard_zero_volume() -> None:
    """Zero volume is handled cleanly and noted in technical details."""
    insights = analyze_stock_row(_base_row(totalTradedVolume=0, totalTradedValue=0.0))

    assert insights.volume == 0
    assert insights.value_cr == 0.0
    assert "Zero traded volume reported" in insights.technical.details


@pytest.mark.parametrize("symbol", ["RELIANCE", "DRREDDY"])
def test_fixture_split_distortion_case(symbol: str) -> None:
    """RELIANCE and DRREDDY fixture rows flag split/bonus distortion and avoid decline label."""
    df = load_stock_data(SAMPLE_DATA_PATH)
    insights = analyze_stock(df, symbol)

    assert insights.data_quality_warning == "365d change may be distorted by a split/bonus"
    assert not any("decline" in d.lower() for d in insights.growth.details)
