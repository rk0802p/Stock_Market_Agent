"""Pure, defensive rule-based stock analysis returning typed dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from stock_agent.config import (
    CRORE_DIVISOR,
    DAILY_VOLATILITY_THRESHOLD,
    HIGH_VALUE_CR_THRESHOLD,
    MONTHLY_CHANGE_THRESHOLD,
    PRICE_POS_HIGH,
    PRICE_POS_LOW,
    PRICE_POS_OVERBOUGHT,
    PRICE_POS_OVERSOLD,
    SPLIT_DISTORTION_THRESHOLD,
    YEARLY_CHANGE_THRESHOLD,
)


@dataclass(frozen=True)
class InsightSection:
    """Single categorized bucket of rule-based observations."""

    icon: str
    title: str
    details: list[str]


@dataclass(frozen=True)
class StockInsights:
    """Structured analysis output for a single NIFTY 50 stock."""

    symbol: str
    company: str
    industry: str
    current_price: float | None
    day_low: float | None
    day_high: float | None
    year_low: float | None
    year_high: float | None
    price_position: float | None
    daily_change: float | None
    monthly_change: float | None
    yearly_change: float | None
    volume: int | None
    value_cr: float | None
    data_quality_warning: str | None
    growth: InsightSection
    valuation: InsightSection
    technical: InsightSection
    market: InsightSection
    signals: InsightSection


def _safe_float(value: Any) -> float | None:
    """Convert value to float, returning None for NaN, None, or non-numeric inputs."""
    if value is None or pd.isna(value):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(result) else result


def _safe_int(value: Any) -> int | None:
    """Convert value to int, returning None for NaN, None, or non-numeric inputs."""
    num = _safe_float(value)
    return None if num is None else int(num)


def _safe_text(value: Any, default: str) -> str:
    """Convert value to non-empty string, falling back to default."""
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    return text if text else default


def compute_price_position(
    current_price: float | None,
    year_low: float | None,
    year_high: float | None,
) -> float | None:
    """Return current price position as a percentage of the 52-week range."""
    if current_price is None or year_low is None or year_high is None:
        return None
    span = year_high - year_low
    if span <= 0:
        return None
    return (current_price - year_low) / span * 100.0


def check_corporate_action_distortion(
    yearly_change: float | None,
    monthly_change: float | None,
    price_position: float | None,
) -> str | None:
    """Detect likely split/bonus distortion in NSE's unadjusted 365d % change."""
    if yearly_change is None or abs(yearly_change) <= SPLIT_DISTORTION_THRESHOLD:
        return None

    inconsistent_drop = yearly_change < -SPLIT_DISTORTION_THRESHOLD and (
        (price_position is not None and price_position > PRICE_POS_LOW)
        or (monthly_change is not None and monthly_change > 0)
    )
    inconsistent_spike = yearly_change > SPLIT_DISTORTION_THRESHOLD and (
        price_position is not None and price_position < PRICE_POS_HIGH
    )
    if inconsistent_drop or inconsistent_spike:
        return "365d change may be distorted by a split/bonus"
    return None


def analyze_stock_row(
    stock: pd.Series | dict[str, Any],
    *,
    adjusted_1y_return: float | None = None,
) -> StockInsights:
    """Compute typed, rule-based insights for a single stock row.

    Args:
        stock: A pandas Series or dictionary representing one stock record.
        adjusted_1y_return: Optional split/bonus-adjusted 1Y return percentage
            from historical price data; overrides raw NSE ``perChange365d`` and
            clears the split-distortion warning when provided.

    Returns:
        ``StockInsights`` dataclass with guarded metrics and neutral observations.
    """
    symbol = _safe_text(stock.get("symbol"), "UNKNOWN")
    company = _safe_text(stock.get("companyName"), symbol)
    industry = _safe_text(stock.get("industry"), "N/A")

    current_price = _safe_float(stock.get("lastPrice"))
    day_low = _safe_float(stock.get("dayLow"))
    day_high = _safe_float(stock.get("dayHigh"))
    year_low = _safe_float(stock.get("yearLow"))
    year_high = _safe_float(stock.get("yearHigh"))
    daily_change = _safe_float(stock.get("pChange"))
    monthly_change = _safe_float(stock.get("perChange30d"))
    raw_yearly_change = _safe_float(stock.get("perChange365d"))
    volume = _safe_int(stock.get("totalTradedVolume"))
    raw_value = _safe_float(stock.get("totalTradedValue"))
    value_cr = raw_value / CRORE_DIVISOR if raw_value is not None else None

    price_position = compute_price_position(current_price, year_low, year_high)
    if adjusted_1y_return is not None:
        yearly_change: float | None = adjusted_1y_return
        data_quality_warning: str | None = None
    else:
        yearly_change = raw_yearly_change
        data_quality_warning = check_corporate_action_distortion(
            yearly_change, monthly_change, price_position
        )

    growth_details: list[str] = []
    if yearly_change is not None and data_quality_warning is None:
        if yearly_change > YEARLY_CHANGE_THRESHOLD:
            growth_details.append(f"Strong yearly growth of {yearly_change:.1f}%")
        elif yearly_change < -YEARLY_CHANGE_THRESHOLD:
            growth_details.append(f"Significant yearly decline of {yearly_change:.1f}%")
    if monthly_change is not None:
        if monthly_change > MONTHLY_CHANGE_THRESHOLD:
            growth_details.append(f"Robust monthly performance: +{monthly_change:.1f}%")
        elif monthly_change < -MONTHLY_CHANGE_THRESHOLD:
            growth_details.append(f"Notable monthly decline: {monthly_change:.1f}%")
    if not growth_details:
        if data_quality_warning is not None:
            growth_details.append(
                "365d change flagged for potential split/bonus distortion; relying on shorter-term metrics"
            )
        elif yearly_change is not None:
            growth_details.append(f"Moderate growth with {yearly_change:.1f}% yearly change")
        else:
            growth_details.append("Yearly growth data unavailable (N/A)")

    valuation_details: list[str] = []
    if price_position is None:
        valuation_details.append("52-week price position unavailable (N/A)")
    elif price_position > PRICE_POS_HIGH:
        valuation_details.append(
            "Trading near 52-week high; elevated valuation relative to annual range"
        )
    elif price_position < PRICE_POS_LOW:
        valuation_details.append(
            "Trading near 52-week low; depressed valuation relative to annual range"
        )
    else:
        valuation_details.append(f"Trading at {price_position:.1f}% of 52-week range")

    technical_details: list[str] = []
    if price_position is not None:
        if price_position > PRICE_POS_OVERBOUGHT:
            technical_details.append("Near upper extreme of 52-week range")
        elif price_position < PRICE_POS_OVERSOLD:
            technical_details.append("Near lower extreme of 52-week range")
    if volume == 0:
        technical_details.append("Zero traded volume reported")
    elif value_cr is not None and value_cr > HIGH_VALUE_CR_THRESHOLD:
        technical_details.append(f"High trading activity: ₹{value_cr:.0f}Cr")
    if not technical_details:
        technical_details.append("Neutral technical indicators")

    market_details: list[str] = [f"Monitor {industry} sector trends"]
    if daily_change is not None and abs(daily_change) > DAILY_VOLATILITY_THRESHOLD:
        market_details.append(f"High volatility: {daily_change:+.1f}% daily change")

    signals_details: list[str] = []
    if price_position is None:
        signals_details.append("52-week range position unavailable")
    elif price_position > PRICE_POS_HIGH:
        signals_details.append("Trading near 52-week high")
    elif price_position < PRICE_POS_LOW:
        signals_details.append("Trading near 52-week low")
    else:
        signals_details.append("Trading within mid-range of 52-week band")

    return StockInsights(
        symbol=symbol,
        company=company,
        industry=industry,
        current_price=current_price,
        day_low=day_low,
        day_high=day_high,
        year_low=year_low,
        year_high=year_high,
        price_position=price_position,
        daily_change=daily_change,
        monthly_change=monthly_change,
        yearly_change=yearly_change,
        volume=volume,
        value_cr=value_cr,
        data_quality_warning=data_quality_warning,
        growth=InsightSection(icon="✅", title="Growth Analysis", details=growth_details),
        valuation=InsightSection(icon="⚠️", title="Valuation Risk", details=valuation_details),
        technical=InsightSection(
            icon="📈", title="Technical Indicators", details=technical_details
        ),
        market=InsightSection(icon="🌍", title="Market Risks", details=market_details),
        signals=InsightSection(
            icon="💡", title="Signals & Observations", details=signals_details
        ),
    )


def analyze_stock(
    df: pd.DataFrame,
    symbol: str,
    *,
    adjusted_1y_return: float | None = None,
) -> StockInsights:
    """Analyze a symbol from a NIFTY 50 DataFrame.

    Args:
        df: DataFrame containing formatted NIFTY 50 stock rows.
        symbol: Stock ticker symbol to analyze.
        adjusted_1y_return: Optional adjusted 1Y return percentage override.

    Returns:
        ``StockInsights`` dataclass for the requested symbol.

    Raises:
        ValueError: If ``df`` is empty or ``symbol`` is not found.
    """
    if df.empty:
        raise ValueError("No data loaded")

    matches = df[df["symbol"] == symbol]
    if matches.empty:
        raise ValueError(f"Symbol '{symbol}' not found")

    return analyze_stock_row(matches.iloc[0], adjusted_1y_return=adjusted_1y_return)
