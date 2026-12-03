"""Thin Streamlit entry point for the NIFTY 50 Analyzer."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Ensure src/ is importable when running `streamlit run app.py` directly.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from stock_agent.analysis import analyze_stock  # noqa: E402
from stock_agent.history import fetch_price_history, summarize_indicators  # noqa: E402
from stock_agent.processing import NiftySnapshot, load_nifty_snapshot  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)


@st.cache_data
def get_snapshot(prefer_live: bool = False) -> NiftySnapshot:
    """Load and cache the NIFTY 50 snapshot."""
    return load_nifty_snapshot(prefer_live=prefer_live)


@st.cache_data(ttl=3600)
def get_price_history(symbol: str) -> pd.DataFrame | None:
    """Fetch and cache 1Y adjusted price history + indicators for 1 hour."""
    return fetch_price_history(symbol)


@st.cache_resource
def get_summary_model():
    """Lazily load and cache the optional T5 summary model."""
    from stock_agent.ai_summary import T5SummaryModel

    return T5SummaryModel()


def _format_stock_display(df: pd.DataFrame, symbol: str) -> str:
    """Format a stock symbol with its company name for the sidebar selector."""
    matches = df[df["symbol"] == symbol]
    if matches.empty:
        return symbol
    company_name = matches["companyName"].iloc[0]
    if pd.notna(company_name):
        return f"{symbol} - {company_name}"
    return symbol


def _fmt_value(value: float | None, fmt: str, prefix: str = "", suffix: str = "") -> str:
    """Format an optional numeric value, returning 'N/A' when missing."""
    if value is None:
        return "N/A"
    return f"{prefix}{format(value, fmt)}{suffix}"


def main() -> None:
    """Render the Streamlit NIFTY 50 Analyzer interface."""
    st.set_page_config(page_title="NIFTY 50 Analyzer", page_icon="📈", layout="wide")
    st.title("📈 NIFTY 50 Analyzer")
    st.caption("Educational purposes only – not financial advice.")

    try:
        snapshot = get_snapshot(prefer_live=False)
    except Exception as exc:
        logger.exception("Failed to load stock snapshot")
        st.error(f"Error loading data: {exc}")
        st.stop()

    if snapshot.fallback_reason:
        st.warning(
            f"Live NSE fetch failed ({snapshot.fallback_reason}). "
            f"Showing {snapshot.source} data instead."
        )
    elif snapshot.source == "sample":
        st.info("Showing bundled sample fixture data.")

    if snapshot.timestamp:
        st.caption(f"Data as of {snapshot.timestamp} IST (source: {snapshot.source})")

    if snapshot.index_summary:
        idx = snapshot.index_summary
        st.metric(
            "NIFTY 50 Index",
            f"₹{idx['lastPrice']:,.2f}",
            f"{idx['pChange']:+.2f}%",
        )

    df = snapshot.stocks
    if df.empty:
        st.warning("No constituent stock data available.")
        st.stop()

    st.sidebar.header("Stock Filters")
    industries = df["industry"].dropna().unique().tolist() if "industry" in df.columns else []
    selected_industry = st.sidebar.selectbox("Filter by Industry", options=["All", *sorted(industries)])

    filtered = df if selected_industry == "All" else df[df["industry"] == selected_industry]
    stock_options = filtered["symbol"].tolist()

    selected_stock = st.sidebar.selectbox(
        "Select Stock",
        options=stock_options,
        format_func=lambda sym: _format_stock_display(df, sym),
    )
    use_ai = st.sidebar.checkbox("Generate AI summary (loads T5 model)", value=False)

    if st.button("Analyze Stock"):
        history_df = get_price_history(selected_stock)
        indicator_summary = (
            summarize_indicators(history_df) if history_df is not None else None
        )
        adjusted_1y = (
            indicator_summary.adjusted_1y_return if indicator_summary is not None else None
        )

        try:
            insights = analyze_stock(df, selected_stock, adjusted_1y_return=adjusted_1y)
        except ValueError as exc:
            st.error(f"Error in analysis: {exc}")
            return

        st.subheader("📊 Market Overview")
        price_str = _fmt_value(insights.current_price, ",.2f", prefix="₹")
        daily_str = _fmt_value(insights.daily_change, "+.2f", suffix="%")
        st.write(
            f"**{insights.company}** ({insights.symbol}) | {insights.industry}  \n"
            f"Current Price: {price_str} ({daily_str})"
        )

        if insights.data_quality_warning:
            st.warning(f"Data quality notice: {insights.data_quality_warning}")

        if use_ai:
            with st.spinner("Generating AI summary..."):
                try:
                    model = get_summary_model()
                    st.info(model.summarize(insights))
                except Exception as exc:
                    logger.warning("AI summary failed: %s", exc)
                    st.warning(f"AI summary unavailable: {exc}")

        col1, col2, col3 = st.columns(3)
        col1.metric(
            "1 Year Change",
            _fmt_value(insights.yearly_change, "+.2f", suffix="%"),
            f"52W High: {_fmt_value(insights.year_high, ',.2f', prefix='₹')}",
        )
        col2.metric(
            "30 Day Change",
            _fmt_value(insights.monthly_change, "+.2f", suffix="%"),
            f"52W Low: {_fmt_value(insights.year_low, ',.2f', prefix='₹')}",
        )
        col3.metric(
            "Trading Value",
            _fmt_value(insights.value_cr, ",.0f", prefix="₹", suffix="Cr"),
            f"{daily_str} Today" if insights.daily_change is not None else "N/A",
        )

        st.subheader("📈 Key Stock Insights")
        for section in (
            insights.growth,
            insights.valuation,
            insights.technical,
            insights.market,
            insights.signals,
        ):
            if section.details:
                with st.expander(f"{section.icon} {section.title}"):
                    for detail in section.details:
                        st.markdown(f"- {detail}")

        periods = ["Daily", "30 Days", "1 Year"]
        changes = [
            insights.daily_change or 0.0,
            insights.monthly_change or 0.0,
            insights.yearly_change or 0.0,
        ]
        colors = ["#2ecc71" if val >= 0 else "#e74c3c" for val in changes]

        fig = go.Figure(data=[go.Bar(x=periods, y=changes, marker_color=colors)])
        fig.update_layout(title="Performance Comparison", yaxis_title="Change %")
        st.plotly_chart(fig, use_container_width=True)

        if history_df is not None and not history_df.empty:
            st.subheader("🕯️ Price History & Technical Indicators")
            candle_fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                row_heights=[0.7, 0.3],
            )
            candle_fig.add_trace(
                go.Candlestick(
                    x=history_df.index,
                    open=history_df["Open"],
                    high=history_df["High"],
                    low=history_df["Low"],
                    close=history_df["Close"],
                    name="Price",
                ),
                row=1,
                col=1,
            )
            for sma_col, color in (("SMA50", "#3498db"), ("SMA200", "#f39c12")):
                if sma_col in history_df.columns and history_df[sma_col].notna().any():
                    candle_fig.add_trace(
                        go.Scatter(
                            x=history_df.index,
                            y=history_df[sma_col],
                            mode="lines",
                            name=sma_col,
                            line={"color": color, "width": 1.5},
                        ),
                        row=1,
                        col=1,
                    )
            if "RSI14" in history_df.columns:
                candle_fig.add_trace(
                    go.Scatter(
                        x=history_df.index,
                        y=history_df["RSI14"],
                        mode="lines",
                        name="RSI(14)",
                        line={"color": "#9b59b6", "width": 1.5},
                    ),
                    row=2,
                    col=1,
                )
                candle_fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
                candle_fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

            candle_fig.update_layout(
                title=f"{selected_stock} 1Y Candlestick & RSI(14)",
                xaxis_rangeslider_visible=False,
                height=560,
            )
            st.plotly_chart(candle_fig, use_container_width=True)
        else:
            st.caption("Historical price chart unavailable (yfinance unreachable or no data).")


if __name__ == "__main__":
    main()
