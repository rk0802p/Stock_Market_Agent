"""Configuration, paths, constants, and analysis thresholds for stock_agent."""

from pathlib import Path

# Directory and file paths
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLE_DIR: Path = DATA_DIR / "sample"
SAMPLE_DATA_PATH: Path = SAMPLE_DIR / "nifty50_sample.json"
RAW_DATA_PATH: Path = DATA_DIR / "stock_data.json"
PROCESSED_DATA_PATH: Path = DATA_DIR / "stock_data.csv"

# NSE endpoints & HTTP defaults
NSE_BASE_URL: str = "https://www.nseindia.com"
NSE_NIFTY50_URL: str = "https://www.nseindia.com/api/equity-stockIndices?index=NIFTY%2050"
DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}
REQUEST_TIMEOUT: int = 10
MAX_RETRIES: int = 3
RETRY_BACKOFF_SECONDS: float = 1.0
INDEX_SYMBOL: str = "NIFTY 50"

# Schema constants
NUMERIC_COLUMNS: tuple[str, ...] = (
    "open",
    "dayHigh",
    "dayLow",
    "lastPrice",
    "previousClose",
    "change",
    "pChange",
    "yearHigh",
    "yearLow",
    "totalTradedVolume",
    "totalTradedValue",
    "perChange365d",
    "perChange30d",
)

# Model defaults
DEFAULT_MODEL_NAME: str = "AventIQ-AI/t5-stockmarket-qa-chatbot"

# Rule-based analysis thresholds
YEARLY_CHANGE_THRESHOLD: float = 20.0
MONTHLY_CHANGE_THRESHOLD: float = 10.0
DAILY_VOLATILITY_THRESHOLD: float = 3.0
HIGH_VALUE_CR_THRESHOLD: float = 1000.0
PRICE_POS_HIGH: float = 80.0
PRICE_POS_LOW: float = 20.0
PRICE_POS_OVERBOUGHT: float = 90.0
PRICE_POS_OVERSOLD: float = 10.0
CRORE_DIVISOR: float = 10_000_000.0
SPLIT_DISTORTION_THRESHOLD: float = 50.0
