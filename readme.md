# NIFTY 50 Stock Market Agent

[![CI](https://github.com/rk0802p/Stock_Market_Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/rk0802p/Stock_Market_Agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Resilient NIFTY 50 screener, technical analyzer, and bounded tool-calling stock agent with offline caching, split-distortion guards, and optional T5 summarization.

## Key Features

- **Resilient NSE Data Pipeline**: Cookie warm-up session, exponential-backoff retries, schema validation, index separation, and timestamped caching with automatic fallback to `data/sample/nifty50_sample.json`.
- **Technical Indicators & Split-Distortion Guard**: Plain-`pandas` `SMA50`, `SMA200`, `RSI(14)`, and `MACD` via `yfinance`, plus a corporate-action sanity check that flags distorted unadjusted 365D returns and reconciles them with adjusted history.
- **Walk-Forward Forecast Benchmark**: On-demand PyTorch LSTM next-day return benchmark using leakage-free expanding-window walk-forward validation, reporting RMSE, MAE, MAPE, and Directional Accuracy against Naive Persistence (`t+1 = t`) and Rolling Drift baselines.
- **Interactive Streamlit Views**: **Stock Analysis** (candlestick + SMA + RSI chart), **NIFTY 50 Overview** (industry filter, sortable table, daily % change treemap), and **Compare Stocks** (2-ticker side-by-side).
- **Summarization & Bounded LLM Agent**: Offline `TemplateSummarizer` (default) with optional lazy `T5Summarizer`, plus a provider-agnostic **Ask** tab (`OpenAI` / `Gemini` / `Ollama`, max 5 tool calls with transparent tool trace).

## Screenshots

### Stock Analysis & Technical Indicators
![Stock Analysis](docs/screenshots/stock_analysis.png)

### NIFTY 50 Overview & Daily % Change Treemap
![NIFTY 50 Overview](docs/screenshots/nifty50_overview.png)

### Stock vs. Stock Comparison
![Compare Stocks](docs/screenshots/compare_stocks.png)

## Architecture

```mermaid
flowchart LR
    NSE[NSE India API] -->|cookie warmup + retries| Scraper[scraper.py]
    Scraper -->|raw JSON| Cache[(data/ timestamped cache)]
    Sample[(data/sample/ fixture)] -->|fallback| Proc[processing.py]
    Cache --> Proc
    Proc -->|NiftySnapshot| Analysis[analysis.py]
    YF[yfinance .NS] -->|adjusted 1Y + OHLCV| Hist[history.py]
    Hist -->|SMA50/200, RSI14, MACD| Analysis
    Analysis -->|StockInsights| Summary[ai_summary.py]
    Analysis --> UI[app.py Streamlit UI]
    Hist --> UI
    Summary --> UI
    LLM[OpenAI / Gemini / Ollama] <-->|max 5 tool calls| Agent[agent.py]
    Agent --> UI
```

## Quick Start

```bash
git clone https://github.com/rk0802p/Stock_Market_Agent.git
cd Stock_Market_Agent

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

The app runs out of the box using the bundled sample fixture (`data/sample/nifty50_sample.json`, containing 10 representative NIFTY 50 stocks across major sectors for fast offline startup). Click **Refresh live data** in the sidebar to fetch all 50 constituents from NSE (cached to `data/`).

### Enable the "Ask" Agent Tab (Optional)

Set one of the supported provider environment variables before starting Streamlit (if none is set, the **Ask** tab is hidden):

- **OpenAI**: `OPENAI_API_KEY` (optional: `OPENAI_MODEL`, `OPENAI_BASE_URL`)
- **Gemini**: `GEMINI_API_KEY` (optional: `GEMINI_MODEL`)
- **Ollama**: `OLLAMA_MODEL` or `OLLAMA_BASE_URL`

### Docker

```bash
docker build -t nifty50-agent .
docker run --rm -p 8501:8501 nifty50-agent
```

To enable the **Ask** tab in Docker, pass your API key via `-e OPENAI_API_KEY=...` or `-e GEMINI_API_KEY=...`.

## Project Structure

```text
├── app.py                        # Thin Streamlit entry point
├── Dockerfile                    # Slim non-root container image
├── pyproject.toml                # Ruff & pytest configuration
├── requirements.txt              # Pinned runtime dependencies
├── requirements-dev.txt          # Pinned dev/test/lint dependencies
├── data/sample/                  # Bundled offline NIFTY 50 fixture
├── src/stock_agent/
│   ├── config.py                 # Paths, HTTP headers, thresholds
│   ├── scraper.py                # NSE session warm-up, retries, custom exceptions
│   ├── processing.py             # Schema validation, index split, timestamped cache
│   ├── analysis.py               # Pure dataclass rules & split-distortion guard
│   ├── history.py                # Optional yfinance fetch & pandas indicators
│   ├── forecast.py               # Walk-forward PyTorch LSTM vs. naive/drift baselines
│   ├── ai_summary.py             # SummaryGenerator protocol, Template & T5 wrappers
│   └── agent.py                  # Provider-agnostic tool-calling agent (max 5 calls)
└── tests/                        # Offline unit & Streamlit AppTest suites
```

## Design Decisions

- **Split/Bonus Distortion Guard**: NSE's `perChange365d` is unadjusted for corporate actions (e.g., splits/bonuses on `RELIANCE` and `DRREDDY` show `-56%` to `-80%` despite mid-range 52-week price positions). `analysis.py` flags `|perChange365d| > 50%` when inconsistent with price position/30D trend, suppresses misleading `"Significant decline"` labels, and clears the warning when split-adjusted `yfinance` history is available.
- **Offline-First & Graceful Degradation**: Live NSE fetches fall back to the latest timestamped file in `data/` or `data/sample/nifty50_sample.json`; `yfinance` timeouts/failures never block the UI; `T5Summarizer` lazily loads onto `cuda`/`mps`/`cpu` only when toggled and falls back to `TemplateSummarizer` on error.
- **Plain-Pandas Indicators**: `SMA50`, `SMA200`, `RSI(14)`, and `MACD` are implemented directly in `pandas` without heavy native TA dependencies.
- **Walk-Forward Benchmark vs. Naive Persistence**: Rather than plotting unvalidated price curves, `forecast.py` predicts stationary next-day log returns, fits scalers strictly inside each expanding training fold (preventing lookahead leakage), and evaluates `RMSE`, `MAE`, `MAPE`, and `Directional Accuracy` against a `t+1 = t` Naive Persistence baseline—explicitly reporting when the LSTM does not beat the baseline.

### Walk-Forward Benchmark Results (10 NIFTY 50 Stocks)

Observed out-of-sample results (`2026-06-03` to `2026-12-02`, **125 test days**, **7 expanding folds** per stock):

| Symbol | Naive RMSE (₹) | Naive MAPE | Drift RMSE (₹) | Drift MAPE | LSTM RMSE (₹) | LSTM MAPE | LSTM Dir. Acc | Beats Naive? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `RELIANCE` | 19.72 | 1.06% | 19.79 | 1.06% | 29.42 | 1.79% | 51.2% | No |
| `TCS` | 46.01 | 1.52% | 46.74 | 1.52% | 111.83 | 3.70% | 47.2% | No |
| `HDFCBANK` | 11.38 | 1.14% | 11.57 | 1.16% | 18.49 | 1.99% | 49.6% | No |
| `INFY` | 22.63 | 1.63% | 22.79 | 1.61% | 41.67 | 2.98% | 49.6% | No |
| `ICICIBANK` | 21.23 | 1.04% | 21.38 | 1.06% | 46.79 | 2.67% | 39.2% | No |
| `ITC` | 3.86 | 1.02% | 3.89 | 1.02% | 9.43 | 2.61% | 46.4% | No |
| `MARUTI` | 217.23 | 1.18% | 219.85 | 1.19% | 373.18 | 2.22% | 44.0% | No |
| `BHARTIARTL` | 27.98 | 1.13% | 28.11 | 1.14% | 56.80 | 2.32% | 41.6% | No |
| `SBILIFE` | 24.00 | 1.08% | 24.17 | 1.08% | 62.75 | 2.48% | 43.2% | No |
| `DRREDDY` | 17.60 | 1.00% | 17.68 | 1.01% | 33.94 | 2.21% | 49.6% | No |

**0 / 10 tickers** beat the Naive Persistence (`t+1 = t`) baseline (`1.00%–1.63%` MAPE for Naive vs. `1.79%–3.70%` MAPE and `39.2%–51.2%` directional accuracy for the LSTM)—illustrating why short-horizon daily returns behave close to a random walk and why baseline comparisons are essential.

## Deployment Notes (Streamlit Community Cloud / HF Spaces)

- **Streamlit Community Cloud**: Point main file to `app.py`, use `requirements.txt`, and add `OPENAI_API_KEY` or `GEMINI_API_KEY` in **App Settings → Secrets** if you want the **Ask** tab enabled. Note: `torch` and `transformers` are only imported lazily when **Use AI model (slower)** is toggled on; on constrained free tiers you can omit them and the app will automatically use `TemplateSummarizer`.
- **Hugging Face Spaces**: Use the provided `Dockerfile` (Space SDK: Docker, port `8501`) or Streamlit SDK with `app.py`, and configure provider API keys under **Space Settings → Variables and secrets**.

## Limitations & Terms of Use

- **NSE Terms & Delays**: Market snapshots are fetched from NSE India public web endpoints strictly for personal, educational use. Review and comply with [NSE India's Terms of Use](https://www.nseindia.com/terms-of-use). Quoted prices and index values may be delayed.
- **Disclaimer**: Educational purposes only – not financial advice.

## Development & Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest --cov=stock_agent --cov-fail-under=85 --cov-report=term-missing
```

All 51 unit and Streamlit `AppTest` checks run offline with mocked network/LLM boundaries (94%+ coverage across `src/stock_agent/`).
