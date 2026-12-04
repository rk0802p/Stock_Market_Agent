"""Thin Streamlit entry point for the NIFTY 50 Stock Market Agent."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Ensure src/ is importable when running `streamlit run app.py` directly.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from stock_agent.agent import StockAgent, StockToolbox, get_configured_llm  # noqa: E402
from stock_agent.ai_summary import TemplateSummarizer  # noqa: E402
from stock_agent.analysis import analyze_stock  # noqa: E402
from stock_agent.forecast import ForecastReport, walk_forward_evaluate  # noqa: E402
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


@st.cache_data(ttl=3600)
def run_forecast_benchmark(symbol: str, history_df: pd.DataFrame) -> ForecastReport | None:
    """Run and cache walk-forward LSTM vs. baseline evaluation for 1 hour."""
    return walk_forward_evaluate(history_df, symbol=symbol)


@st.cache_resource
def get_summary_model():
    """Lazily load and cache the optional T5 summary model."""
    from stock_agent.ai_summary import T5Summarizer

    return T5Summarizer()


def _format_stock_display(df: pd.DataFrame, symbol: str) -> str:
    """Format a stock symbol with its company name for selectors."""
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


def _render_candlestick_chart(symbol: str, history_df: pd.DataFrame) -> None:
    """Render a Plotly candlestick chart with SMA overlays and RSI(14) subplot."""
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
        title=f"{symbol} 1Y Candlestick & RSI(14)",
        xaxis_rangeslider_visible=False,
        height=560,
    )
    st.plotly_chart(candle_fig, use_container_width=True)


def _render_analysis_tab(df: pd.DataFrame, selected_stock: str, use_ai: bool) -> None:
    """Render single-stock analysis with session_state persistence across reruns."""
    with st.form("analyze_form"):
        submitted = st.form_submit_button("Analyze Stock")
        if submitted:
            st.session_state["analyzed_symbol"] = selected_stock

    active_symbol = st.session_state.get("analyzed_symbol")
    if not active_symbol or active_symbol not in df["symbol"].values:
        active_symbol = selected_stock

    history_df = get_price_history(active_symbol)
    indicator_summary = (
        summarize_indicators(history_df) if history_df is not None else None
    )
    adjusted_1y = (
        indicator_summary.adjusted_1y_return if indicator_summary is not None else None
    )

    try:
        insights = analyze_stock(df, active_symbol, adjusted_1y_return=adjusted_1y)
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

    st.subheader("📝 Summary")
    if use_ai:
        with st.spinner("Generating AI summary..."):
            model = get_summary_model()
            summary_text = model.summarize(insights)
            st.caption("AI-generated, may be inaccurate")
            st.info(summary_text)
    else:
        st.write(TemplateSummarizer().summarize(insights))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Price", price_str, f"{daily_str} Today" if insights.daily_change is not None else "N/A")
    col2.metric("52W High", _fmt_value(insights.year_high, ",.2f", prefix="₹"))
    col3.metric("52W Low", _fmt_value(insights.year_low, ",.2f", prefix="₹"))
    col4.metric(
        "Trading Value",
        _fmt_value(insights.value_cr, ",.0f", prefix="₹", suffix="Cr"),
    )

    perf_col1, perf_col2 = st.columns(2)
    perf_col1.metric("30 Day Change", _fmt_value(insights.monthly_change, "+.2f", suffix="%"))
    perf_col2.metric("1 Year Change", _fmt_value(insights.yearly_change, "+.2f", suffix="%"))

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
        _render_candlestick_chart(active_symbol, history_df)

        with st.expander("🧪 Walk-Forward Forecast Benchmark (LSTM vs. Naive Baseline)"):
            st.caption(
                "Evaluates next-day log-return prediction using expanding-window walk-forward "
                "validation (scalers fit strictly per training fold) against a Naive Persistence "
                "(tomorrow = today) baseline."
            )
            if st.button("Run Walk-Forward Benchmark", key=f"run_wf_{active_symbol}"):
                with st.spinner("Running walk-forward validation..."):
                    st.session_state[f"wf_report_{active_symbol}"] = run_forecast_benchmark(
                        active_symbol, history_df
                    )

            wf_report: ForecastReport | None = st.session_state.get(
                f"wf_report_{active_symbol}"
            )
            if wf_report is not None:
                if wf_report.lstm_beats_naive:
                    st.success(wf_report.summary_note)
                else:
                    st.info(wf_report.summary_note)
                metrics_df = pd.DataFrame(
                    [
                        {
                            "Model": m.name,
                            "RMSE (₹)": m.rmse,
                            "MAE (₹)": m.mae,
                            "MAPE (%)": m.mape,
                            "Directional Acc (%)": (
                                f"{m.directional_accuracy:.2f}%"
                                if m.directional_accuracy is not None
                                else "N/A"
                            ),
                        }
                        for m in wf_report.metrics
                    ]
                )
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)
                wf_fig = go.Figure()
                for col_name, line_style in (
                    ("Actual", {"color": "#2ecc71", "width": 2}),
                    ("Naive", {"color": "#95a5a6", "width": 1.5, "dash": "dot"}),
                    ("LSTM", {"color": "#3498db", "width": 1.8}),
                ):
                    wf_fig.add_trace(
                        go.Scatter(
                            x=wf_report.predictions.index,
                            y=wf_report.predictions[col_name],
                            mode="lines",
                            name=col_name,
                            line=line_style,
                        )
                    )
                wf_fig.update_layout(
                    title=f"{active_symbol} Out-of-Sample Walk-Forward Predictions",
                    yaxis_title="Price (₹)",
                )
                st.plotly_chart(wf_fig, use_container_width=True)
            elif f"wf_report_{active_symbol}" in st.session_state:
                st.warning("Not enough historical trading days for walk-forward evaluation.")
    else:
        st.caption("Historical price chart unavailable (yfinance unreachable or no data).")


def _render_overview_tab(df: pd.DataFrame) -> None:
    """Render sortable NIFTY 50 overview table and daily % change treemap."""
    st.subheader("📋 NIFTY 50 Overview")
    display_cols = [
        col
        for col in (
            "symbol",
            "companyName",
            "industry",
            "lastPrice",
            "pChange",
            "perChange30d",
            "perChange365d",
            "yearHigh",
            "yearLow",
            "totalTradedValue",
        )
        if col in df.columns
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    if not df.empty and "pChange" in df.columns:
        tree_df = df.copy()
        tree_df["industry"] = tree_df["industry"].fillna("Other")
        tree_df["weight"] = pd.to_numeric(
            tree_df.get("totalTradedValue", pd.Series(1.0, index=tree_df.index)),
            errors="coerce",
        ).fillna(1.0).clip(lower=1.0)
        tree_df["pChange"] = pd.to_numeric(tree_df["pChange"], errors="coerce").fillna(0.0)

        treemap = px.treemap(
            tree_df,
            path=["industry", "symbol"],
            values="weight",
            color="pChange",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0.0,
            title="NIFTY 50 Daily % Change Treemap (sized by traded value)",
        )
        st.plotly_chart(treemap, use_container_width=True)


def _render_comparison_tab(df: pd.DataFrame) -> None:
    """Render side-by-side comparison for two selected NIFTY 50 stocks."""
    st.subheader("⚖️ Stock vs. Stock Comparison")
    symbols = df["symbol"].tolist()
    if len(symbols) < 2:
        st.info("Need at least two stocks in the filtered dataset to compare.")
        return

    col_a, col_b = st.columns(2)
    with col_a:
        sym_a = st.selectbox(
            "First Stock",
            options=symbols,
            index=0,
            format_func=lambda s: _format_stock_display(df, s),
            key="compare_a",
        )
    with col_b:
        sym_b = st.selectbox(
            "Second Stock",
            options=symbols,
            index=1,
            format_func=lambda s: _format_stock_display(df, s),
            key="compare_b",
        )

    ins_a = analyze_stock(df, sym_a)
    ins_b = analyze_stock(df, sym_b)

    comp_rows = [
        ("Company", ins_a.company, ins_b.company),
        ("Industry", ins_a.industry, ins_b.industry),
        (
            "Current Price",
            _fmt_value(ins_a.current_price, ",.2f", prefix="₹"),
            _fmt_value(ins_b.current_price, ",.2f", prefix="₹"),
        ),
        (
            "Daily %",
            _fmt_value(ins_a.daily_change, "+.2f", suffix="%"),
            _fmt_value(ins_b.daily_change, "+.2f", suffix="%"),
        ),
        (
            "30D %",
            _fmt_value(ins_a.monthly_change, "+.2f", suffix="%"),
            _fmt_value(ins_b.monthly_change, "+.2f", suffix="%"),
        ),
        (
            "1Y % (raw NSE)",
            _fmt_value(ins_a.yearly_change, "+.2f", suffix="%"),
            _fmt_value(ins_b.yearly_change, "+.2f", suffix="%"),
        ),
        (
            "52W High",
            _fmt_value(ins_a.year_high, ",.2f", prefix="₹"),
            _fmt_value(ins_b.year_high, ",.2f", prefix="₹"),
        ),
        (
            "52W Low",
            _fmt_value(ins_a.year_low, ",.2f", prefix="₹"),
            _fmt_value(ins_b.year_low, ",.2f", prefix="₹"),
        ),
        (
            "Trading Value",
            _fmt_value(ins_a.value_cr, ",.0f", prefix="₹", suffix="Cr"),
            _fmt_value(ins_b.value_cr, ",.0f", prefix="₹", suffix="Cr"),
        ),
    ]
    comp_df = pd.DataFrame(comp_rows, columns=["Metric", sym_a, sym_b])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    periods = ["Daily", "30 Days", "1 Year"]
    fig = go.Figure(
        data=[
            go.Bar(
                name=sym_a,
                x=periods,
                y=[
                    ins_a.daily_change or 0.0,
                    ins_a.monthly_change or 0.0,
                    ins_a.yearly_change or 0.0,
                ],
            ),
            go.Bar(
                name=sym_b,
                x=periods,
                y=[
                    ins_b.daily_change or 0.0,
                    ins_b.monthly_change or 0.0,
                    ins_b.yearly_change or 0.0,
                ],
            ),
        ]
    )
    fig.update_layout(barmode="group", title=f"{sym_a} vs {sym_b} Performance (%)", yaxis_title="Change %")
    st.plotly_chart(fig, use_container_width=True)


def _render_ask_tab(df: pd.DataFrame, llm) -> None:
    """Render the tool-calling Ask Agent tab when an LLM provider is configured."""
    st.subheader("🤖 Ask the Stock Agent")
    with st.form("ask_agent_form"):
        question = st.text_input(
            "Ask about any NIFTY 50 stock, indicators, or comparisons",
            placeholder="e.g., Compare RELIANCE and TCS, or screen IT stocks",
        )
        submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        with st.spinner("Running agent..."):
            try:
                agent = StockAgent(llm, StockToolbox(df))
                result = agent.ask(question.strip())
                st.session_state["agent_result"] = result
            except Exception as exc:
                logger.warning("Agent execution failed: %s", exc)
                st.error(f"Agent error: {exc}")

    result = st.session_state.get("agent_result")
    if result is not None:
        st.markdown(result.answer)
        if result.tool_trace:
            with st.expander(f"Tool calls & results ({result.tool_calls_used} used)"):
                for step in result.tool_trace:
                    st.markdown(f"**`{step.name}`** `{step.arguments}`")
                    st.json(step.result)


def main() -> None:
    """Render the Streamlit NIFTY 50 Stock Market Agent interface."""
    st.set_page_config(page_title="NIFTY 50 Stock Market Agent", page_icon="📈", layout="wide")
    st.title("📈 NIFTY 50 Stock Market Agent")
    st.info("Educational purposes only – not financial advice.")

    st.sidebar.header("Data & Filters")
    if st.sidebar.button("Refresh live data"):
        get_snapshot.clear()
        st.session_state["snapshot"] = load_nifty_snapshot(prefer_live=True)

    if "snapshot" not in st.session_state:
        try:
            st.session_state["snapshot"] = get_snapshot(prefer_live=False)
        except Exception as exc:
            logger.exception("Failed to load stock snapshot")
            st.error(f"Error loading data: {exc}")
            st.stop()

    snapshot: NiftySnapshot = st.session_state["snapshot"]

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

    industries = df["industry"].dropna().unique().tolist() if "industry" in df.columns else []
    selected_industry = st.sidebar.selectbox("Filter by Industry", options=["All", *sorted(industries)])

    filtered = df if selected_industry == "All" else df[df["industry"] == selected_industry]
    stock_options = filtered["symbol"].tolist()

    selected_stock = st.sidebar.selectbox(
        "Select Stock",
        options=stock_options,
        format_func=lambda sym: _format_stock_display(df, sym),
    )
    use_ai = st.sidebar.checkbox("Use AI model (slower)", value=False)

    llm = get_configured_llm()
    tab_names = ["Stock Analysis", "NIFTY 50 Overview", "Compare Stocks"]
    if llm is not None:
        tab_names.append("Ask")

    tabs = st.tabs(tab_names)
    with tabs[0]:
        _render_analysis_tab(filtered, selected_stock, use_ai)
    with tabs[1]:
        _render_overview_tab(filtered)
    with tabs[2]:
        _render_comparison_tab(filtered)
    if llm is not None:
        with tabs[3]:
            _render_ask_tab(df, llm)


if __name__ == "__main__":
    main()
