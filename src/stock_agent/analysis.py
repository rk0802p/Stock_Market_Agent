"""Rule-based stock analysis functions (pure, side-effect free)."""

from __future__ import annotations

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
    YEARLY_CHANGE_THRESHOLD,
)


def _compute_price_position(current_price: float, year_low: float, year_high: float) -> float | None:
    """Return current price position as a percentage of the 52-week range."""
    span = year_high - year_low
    if pd.isna(current_price) or pd.isna(year_low) or pd.isna(year_high) or span <= 0:
        return None
    return (current_price - year_low) / span * 100.0


def analyze_stock(df: pd.DataFrame, symbol: str) -> dict[str, Any]:
    """Compute structured metrics and rule-based insights for a given symbol.

    Args:
        df: DataFrame containing formatted NIFTY 50 stock rows.
        symbol: Stock ticker symbol to analyze.

    Returns:
        Dictionary containing ``basic_info``, ``price_data``, ``performance``,
        ``trading_info``, and ``insights`` — or ``{"error": ...}`` if unavailable.
    """
    if df.empty:
        return {"error": "No data loaded"}

    matches = df[df["symbol"] == symbol]
    if matches.empty:
        return {"error": f"Symbol '{symbol}' not found"}

    stock = matches.iloc[0]

    yearly_change = float(stock["perChange365d"])
    monthly_change = float(stock["perChange30d"])
    daily_change = float(stock["pChange"])
    current_price = float(stock["lastPrice"])
    year_high = float(stock["yearHigh"])
    year_low = float(stock["yearLow"])
    value_cr = float(stock["totalTradedValue"]) / CRORE_DIVISOR
    price_position = _compute_price_position(current_price, year_low, year_high)

    insights: dict[str, dict[str, Any]] = {
        "growth": {"icon": "✅", "title": "Growth Analysis", "details": []},
        "valuation": {"icon": "⚠️", "title": "Valuation Risk", "details": []},
        "technical": {"icon": "📈", "title": "Technical Indicators", "details": []},
        "market": {"icon": "🌍", "title": "Market Risks", "details": []},
        "strategy": {"icon": "💡", "title": "Signals & Observations", "details": []},
    }

    if yearly_change > YEARLY_CHANGE_THRESHOLD:
        insights["growth"]["details"].append(f"Strong yearly growth of {yearly_change:.1f}%")
    elif yearly_change < -YEARLY_CHANGE_THRESHOLD:
        insights["growth"]["details"].append(f"Significant yearly decline of {yearly_change:.1f}%")
    if monthly_change > MONTHLY_CHANGE_THRESHOLD:
        insights["growth"]["details"].append(f"Robust monthly performance: +{monthly_change:.1f}%")
    if not insights["growth"]["details"]:
        insights["growth"]["details"].append(
            f"Moderate growth with {yearly_change:.1f}% yearly change"
        )

    if price_position is None:
        insights["valuation"]["details"].append("52-week price position unavailable")
    elif price_position > PRICE_POS_HIGH:
        insights["valuation"]["details"].append(
            "Trading near 52-week high; elevated valuation relative to annual range"
        )
    elif price_position < PRICE_POS_LOW:
        insights["valuation"]["details"].append(
            "Trading near 52-week low; depressed valuation relative to annual range"
        )
    else:
        insights["valuation"]["details"].append(
            f"Trading at {price_position:.1f}% of 52-week range"
        )

    if price_position is not None:
        if price_position > PRICE_POS_OVERBOUGHT:
            insights["technical"]["details"].append("Near upper extreme of 52-week range")
        elif price_position < PRICE_POS_OVERSOLD:
            insights["technical"]["details"].append("Near lower extreme of 52-week range")
    if value_cr > HIGH_VALUE_CR_THRESHOLD:
        insights["technical"]["details"].append(f"High trading activity: ₹{value_cr:.0f}Cr")
    if not insights["technical"]["details"]:
        insights["technical"]["details"].append("Neutral technical indicators")

    industry = stock["industry"] if pd.notna(stock.get("industry")) else "N/A"
    insights["market"]["details"].append(f"Monitor {industry} sector trends")
    if abs(daily_change) > DAILY_VOLATILITY_THRESHOLD:
        insights["market"]["details"].append(
            f"High volatility: {daily_change:+.1f}% daily change"
        )

    if price_position is not None and price_position > PRICE_POS_HIGH:
        insights["strategy"]["details"].append("Trading near 52-week high")
    elif price_position is not None and price_position < PRICE_POS_LOW:
        insights["strategy"]["details"].append("Trading near 52-week low")
    else:
        insights["strategy"]["details"].append("Trading within mid-range of 52-week band")

    company_name = stock["companyName"] if pd.notna(stock.get("companyName")) else symbol

    return {
        "basic_info": {
            "symbol": symbol,
            "company": company_name,
            "industry": industry,
        },
        "price_data": {
            "current_price": current_price,
            "day_range": {"low": float(stock["dayLow"]), "high": float(stock["dayHigh"])},
            "year_range": {"low": year_low, "high": year_high},
        },
        "performance": {
            "daily_change": daily_change,
            "monthly_change": monthly_change,
            "yearly_change": yearly_change,
        },
        "trading_info": {
            "volume": int(stock["totalTradedVolume"]),
            "value_cr": value_cr,
        },
        "insights": insights,
    }
