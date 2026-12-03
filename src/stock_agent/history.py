"""Optional historical price fetching (yfinance) and technical indicators in plain pandas."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndicatorSummary:
    """Latest technical indicator values derived from historical OHLCV data."""

    sma50: float | None
    sma200: float | None
    rsi14: float | None
    macd: float | None
    macd_signal: float | None
    adjusted_1y_return: float | None


def compute_sma(series: pd.Series, window: int) -> pd.Series:
    """Compute Simple Moving Average over ``window`` periods."""
    return series.rolling(window=window, min_periods=window).mean()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Relative Strength Index (RSI) using Wilder's smoothing in plain pandas."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain > 0, RSI is 100.0; when both are 0, RSI is 50.0.
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    pure_gain = (avg_loss == 0.0) & (avg_gain > 0.0)
    rsi = rsi.where(~pure_gain, 100.0)
    rsi = rsi.where(~both_zero, 50.0)
    return rsi


def compute_macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute MACD line, signal line, and histogram in plain pandas."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_adjusted_1y_return(close: pd.Series, trading_days: int = 252) -> float | None:
    """Compute 1-year percentage return from adjusted close prices."""
    clean = close.dropna()
    if len(clean) < 2:
        return None
    lookback_idx = max(0, len(clean) - 1 - trading_days)
    start_price = float(clean.iloc[lookback_idx])
    end_price = float(clean.iloc[-1])
    if start_price <= 0:
        return None
    return (end_price - start_price) / start_price * 100.0


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of OHLCV DataFrame enriched with SMA50, SMA200, RSI14, and MACD."""
    if df.empty or "Close" not in df.columns:
        return df.copy()
    out = df.copy()
    close = pd.to_numeric(out["Close"], errors="coerce")
    out["SMA50"] = compute_sma(close, 50)
    out["SMA200"] = compute_sma(close, 200)
    out["RSI14"] = compute_rsi(close, 14)
    macd_line, signal_line, hist = compute_macd(close)
    out["MACD"] = macd_line
    out["MACD_Signal"] = signal_line
    out["MACD_Hist"] = hist
    return out


def summarize_indicators(df: pd.DataFrame) -> IndicatorSummary | None:
    """Extract the latest indicator values from an enriched OHLCV DataFrame."""
    if df.empty or "Close" not in df.columns:
        return None
    enriched = df if "SMA50" in df.columns else add_indicators(df)
    last = enriched.iloc[-1]

    def _opt(col: str) -> float | None:
        val = last.get(col)
        return None if val is None or pd.isna(val) else float(val)

    return IndicatorSummary(
        sma50=_opt("SMA50"),
        sma200=_opt("SMA200"),
        rsi14=_opt("RSI14"),
        macd=_opt("MACD"),
        macd_signal=_opt("MACD_Signal"),
        adjusted_1y_return=compute_adjusted_1y_return(
            pd.to_numeric(enriched["Close"], errors="coerce")
        ),
    )


def fetch_price_history(
    symbol: str,
    *,
    period: str = "1y",
    timeout: int = 10,
) -> pd.DataFrame | None:
    """Fetch adjusted daily OHLCV history for an NSE symbol via yfinance.

    Returns ``None`` on network errors, timeouts, or empty responses so the
    application continues working gracefully offline.
    """
    ticker_symbol = symbol if symbol.endswith(".NS") else f"{symbol}.NS"
    try:
        import yfinance as yf

        ticker = yf.Ticker(ticker_symbol)
        hist = ticker.history(period=period, auto_adjust=True, timeout=timeout)
        if hist is None or hist.empty:
            logger.warning("No price history returned for %s", ticker_symbol)
            return None
        return add_indicators(hist)
    except Exception as exc:
        logger.warning("Failed to fetch price history for %s: %s", ticker_symbol, exc)
        return None
